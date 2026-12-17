"""
Deteksi penyakit strawberry secara real time dari kamera.

Secara default skrip memakai model terbaru: results/best.pt (diekstrak dari "results (2).zip",
YOLO26s, 7 kelas, mAP50 test 0.865). Kalau folder results/ tidak ada, skrip mencari best.pt di folder
yang sama dengan realtime.py atau di subfolder (mis. folder hasil 'Extract All'), lalu best.zip
(file .pt yang ekstensinya berubah, model lama). Lalu jalankan:

    # webcam laptop / USB (memakai results/best.pt)
    python realtime.py

    # dengan filter buah strawberry dari model kematangan (two-stage filter)
    python realtime.py --fruit-weights kematangan/results/best.pt

    # uji filter sambil melihat kotak yang dibuang (kuning) & kotak buah (hijau)
    python realtime.py --fruit-weights kematangan/results/best.pt --show-rejected --show-fruit

    # model lama (best.zip)
    python realtime.py --weights best.zip

    # file bobot di tempat lain
    python realtime.py --weights "C:/proyek/best.pt" --source 0

    # kamera IP / ESP32-CAM (stream MJPEG atau RTSP), tanpa jendela (perangkat headless)
    python realtime.py --source http://192.168.1.50:81/stream --fps 1 --no-show

    # uji dengan file video (semua frame diproses, berhenti saat video habis)
    python realtime.py --source contoh.mp4

    # kirim event ke broker MQTT (pip install paho-mqtt)
    python realtime.py --source 0 --mqtt-host 192.168.1.10

    # notifikasi Telegram (pip install requests); token & chat id lewat environment variable
    #   export TELEGRAM_TOKEN="123456:ABC..."   export TELEGRAM_CHAT_ID="123456789"
    python realtime.py --source 0 --fps 1 --no-show

    # model hasil export NCNN (folder best_ncnn_model) untuk Raspberry Pi
    python realtime.py --weights results/best_ncnn_model --source 0 --fps 1 --no-show

Agar tidak membunyikan alarm dari satu frame yang keliru, sebuah penyakit baru dianggap
"terdeteksi" jika muncul di >= --min-hits dari --window frame terakhir DAN confidence tertingginya
>= --alert-conf (default 0.75), dan dianggap "hilang" jika tidak muncul sama sekali dalam --window
frame terakhir. Event dikirim hanya saat status berubah. Jika penyakit yang sama masih terdeteksi
setelah --remind-after detik (default sehari), Telegram mengirim pengingat.
"""
import argparse
import json
import os
import queue
import shutil
import tempfile
import threading
import time
import zipfile
from collections import deque
from datetime import datetime
from pathlib import Path

# Model terbaru (best.pt dari "results (2).zip"), relatif ke folder realtime.py
DEFAULT_WEIGHTS = "results/best.pt"

# Penyakit yang wajib menempel pada buah strawberry saat --fruit-weights dipakai.
# (gray_mold kadang juga muncul di bunga/batang; hapus dari set ini jika terlalu sering tersaring.)
FRUIT_DISEASES = {
    "powdery_mildew_fruit",
    "anthracnose_fruit_rot",
    "gray_mold",
}

# Kelas non-penyakit (jika suatu saat model penyakit dilatih dengan tambahan kelas sehat)
NON_DISEASE_CLASSES = {
    "strawberry_leaf",
    "strawberry_fruit",
    "ripe",
    "unripe",
}


class Debouncer:
    """Mengubah deteksi per-frame menjadi event 'muncul' / 'hilang' yang stabil.

    Sebuah penyakit dianggap 'muncul' jika terlihat di >= min_hits dari `window` frame terakhir DAN
    confidence tertingginya dalam jendela itu >= alert_conf. Dianggap 'hilang' jika tidak terlihat
    sama sekali (pada confidence berapa pun >= --conf) dalam `window` frame terakhir.
    """

    def __init__(self, window=8, min_hits=3, alert_conf=0.75):
        self.min_hits, self.alert_conf = min_hits, alert_conf
        self.history = deque(maxlen=window)
        self.active = set()

    def update(self, found):
        """found: dict {nama_kelas: confidence tertinggi pada frame ini}. Mengembalikan (muncul, hilang)."""
        self.history.append(dict(found))
        hits, peak = {}, {}
        for frame in self.history:
            for name, conf in frame.items():
                hits[name] = hits.get(name, 0) + 1
                peak[name] = max(peak.get(name, 0.0), conf)
        appeared = {
            n for n, c in hits.items()
            if c >= self.min_hits and peak[n] >= self.alert_conf and n not in self.active
        }
        cleared = {n for n in self.active if hits.get(n, 0) == 0}
        self.active = (self.active | appeared) - cleared
        return appeared, cleared


def box_ios(inner, outer):
    """Fraksi luas kotak 'inner' (penyakit) yang berada di dalam 'outer' (buah)."""
    ix1 = max(inner[0], outer[0])
    iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2])
    iy2 = min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    inner_area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / inner_area


def center_inside(inner, outer):
    """True jika titik tengah kotak penyakit berada di dalam kotak buah."""
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def filter_fruit_diseases(disease_dets, fruit_boxes, min_ios=0.40):
    """Pisahkan deteksi penyakit menjadi (accepted, rejected) berdasarkan overlap dengan buah strawberry.

    Penyakit daun/bunga langsung masuk ke `accepted`.
    Penyakit dalam FRUIT_DISEASES wajib overlap (IoS >= min_ios atau titik tengah di dalam buah).
    """
    accepted, rejected = [], []
    for det in disease_dets:
        if det["label"] not in FRUIT_DISEASES:
            accepted.append(det)
            continue

        matched_fruit, best_ios = None, 0.0
        for fb in fruit_boxes:
            ios = box_ios(det["xyxy"], fb["xyxy"])
            if (ios >= min_ios or center_inside(det["xyxy"], fb["xyxy"])) and ios >= best_ios:
                best_ios = ios
                matched_fruit = fb

        if matched_fruit is not None:
            out = dict(det)
            out["fruit_state"] = matched_fruit["label"]
            out["ios"] = round(best_ios, 2)
            accepted.append(out)
        else:
            rejected.append(det)
    return accepted, rejected


def draw_detections(frame, accepted, rejected=(), fruit_boxes=(), show_rejected=False, show_fruit=False):
    """Gambar kotak hasil filter di atas salinan frame (tidak mengubah frame asli)."""
    import cv2

    canvas = frame.copy()

    if show_fruit:
        for fb in fruit_boxes:
            x1, y1, x2, y2 = map(int, fb["xyxy"])
            text = f"{fb['label']} {fb['conf']:.2f}"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(canvas, text, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

    if show_rejected:
        for d in rejected:
            x1, y1, x2, y2 = map(int, d["xyxy"])
            text = f"[filtered] {d['label']} {d['conf']:.2f}"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 215, 255), 1)
            cv2.putText(canvas, text, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 215, 255), 1)

    for d in accepted:
        x1, y1, x2, y2 = map(int, d["xyxy"])
        text = f"{d['label']} {d['conf']:.2f}"
        if "fruit_state" in d:
            text += f" ({d['fruit_state']})"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(canvas, text, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    return canvas


def make_publisher(mqtt_host=None, mqtt_port=1883, mqtt_topic="strawberry/disease"):
    """Mengembalikan fungsi publish(event: dict). Tanpa --mqtt-host, event hanya dicetak."""
    if not mqtt_host:
        return lambda event: print(json.dumps(event, ensure_ascii=False), flush=True)

    import paho.mqtt.client as mqtt

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)  # paho-mqtt 2.x
    except AttributeError:
        client = mqtt.Client()  # paho-mqtt 1.x
    client.connect(mqtt_host, mqtt_port, keepalive=60)
    client.loop_start()

    def publish(event):
        payload = json.dumps(event, ensure_ascii=False)
        print(payload, flush=True)
        client.publish(mqtt_topic, payload, qos=1)

    return publish


# Nama penyakit untuk pesan Telegram
NAMA_PENYAKIT = {
    "angular_leafspot": "Bercak daun bersudut (angular leaf spot)",
    "anthracnose_fruit_rot": "Busuk buah antraknosa",
    "blossom_blight": "Hawar bunga (blossom blight)",
    "gray_mold": "Kapang abu-abu (gray mold)",
    "leaf_spot": "Bercak daun (leaf spot)",
    "powdery_mildew_fruit": "Embun tepung pada buah",
    "powdery_mildew_leaf": "Embun tepung pada daun",
}


def make_telegram_notifier(token, chat_id, cooldown=300.0):
    """Mengembalikan (notify, send_text), atau (None, None) jika token/chat id kosong.

    Pengiriman dilakukan di thread terpisah supaya inferensi tidak tertahan koneksi internet yang lambat.
    notify(event, frame) mengirim foto hasil deteksi + keterangan; penyakit yang sama tidak dikirim ulang
    sebelum `cooldown` detik berlalu (mencegah spam kalau deteksi muncul-hilang berulang).
    """
    if not token or not chat_id:
        if token or chat_id:
            print("Telegram dinonaktifkan: TELEGRAM_TOKEN dan TELEGRAM_CHAT_ID harus diisi keduanya.", flush=True)
        return None, None

    import requests

    base = f"https://api.telegram.org/bot{token}"
    jobs = queue.Queue(maxsize=20)
    last_sent = {}

    def worker():
        while True:
            text, jpg = jobs.get()
            try:
                if jpg:
                    r = requests.post(
                        f"{base}/sendPhoto",
                        data={"chat_id": chat_id, "caption": text},
                        files={"photo": ("deteksi.jpg", jpg, "image/jpeg")},
                        timeout=30,
                    )
                else:
                    r = requests.post(f"{base}/sendMessage", data={"chat_id": chat_id, "text": text}, timeout=30)
                if not r.ok:
                    print(f"Telegram gagal ({r.status_code}): {r.text[:200]}", flush=True)
            except requests.RequestException as e:
                print(f"Telegram gagal: {type(e).__name__}", flush=True)  # tanpa detail agar token di URL tidak ikut tercetak

    threading.Thread(target=worker, daemon=True).start()

    def enqueue(text, jpg=None):
        try:
            jobs.put_nowait((text, jpg))
        except queue.Full:
            print("Antrean Telegram penuh, pesan dilewati.", flush=True)

    def send_text(text):
        enqueue(text)

    def notify(event, frame=None):
        name = event["disease"]
        now = time.time()
        if now - last_sent.get(name, -cooldown) < cooldown:
            return
        last_sent[name] = now
        fruit_info = ""
        if event.get("fruit_states"):
            fruit_info = f"\nKondisi buah: {', '.join(event['fruit_states'])}"
        text = (
            f"\u26a0\ufe0f Terdeteksi: {NAMA_PENYAKIT.get(name, name)}\n"
            f"Keyakinan tertinggi: {event.get('max_conf', 0):.0%} | Jumlah area: {event.get('count', 1)}"
            f"{fruit_info}\n"
            f"Waktu: {event['time']}"
        )
        jpg = None
        if frame is not None:
            import cv2

            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                jpg = buf.tobytes()
        enqueue(text, jpg)

    return notify, send_text


def zip_kind(path):
    """'torch' jika zip itu sebenarnya file bobot PyTorch, 'arsip' jika zip biasa, None jika bukan zip valid."""
    try:
        with zipfile.ZipFile(path) as z:
            return "torch" if any(n.endswith("data.pkl") for n in z.namelist()) else "arsip"
    except (zipfile.BadZipFile, OSError):
        return None


def find_weights(value):
    """Cari file bobot (harus berupa FILE, bukan folder).

    Urutan: path apa adanya -> relatif ke folder realtime.py -> jika path itu folder, file .pt di dalamnya
    -> subfolder dari folder realtime.py (mis. folder best/ hasil 'Extract All' yang berisi best.pt).
    """
    here = Path(__file__).resolve().parent
    p = Path(value).expanduser()

    def pick(cands):
        cands = sorted({c.resolve() for c in cands if c.is_file()})
        if len(cands) > 1:
            raise SystemExit(
                "Ditemukan beberapa file bobot:\n  " + "\n  ".join(map(str, cands))
                + '\nPilih salah satu lewat --weights, mis. --weights "C:/proyek/best.pt".'
            )
        return str(cands[0]) if cands else None

    for base in (p, here / p):
        if base.is_file():
            return str(base)
        if base.is_dir() and any(base.glob("*.param")):  # folder hasil export NCNN (best_ncnn_model): dipakai apa adanya
            return str(base)
        if base.is_dir():  # path menunjuk ke folder: pakai best.pt (atau satu-satunya .pt) di dalamnya
            found = pick(base.rglob("best.pt")) or pick(base.rglob("*.pt"))
            if found:
                return found

    if not p.is_absolute() and len(p.parts) == 1:  # hanya nama (mis. default best.pt): cari di subfolder
        found = pick(f for pattern in (f"*/{p.name}", f"*/*/{p.name}") for f in here.glob(pattern))
        if found:
            return found
        # zip yang sebenarnya file bobot PyTorch (mis. best.zip karena ekstensi berubah saat diunduh)
        zips = sorted({*here.glob("*.zip"), *Path.cwd().glob("*.zip")})[:20]
        found = pick(z for z in zips if z.stem.lower().startswith(p.stem.lower()) and zip_kind(z) == "torch")
        if found:
            return found

    hint = ""
    for z in sorted({*here.glob("*.zip"), *Path.cwd().glob("*.zip")})[:10]:
        kind = zip_kind(z)
        if kind == "torch":
            hint += (
                f'\n"{z.name}" sebenarnya sudah file bobot PyTorch (format .pt memang berupa zip), jadi JANGAN diekstrak. '
                f'Pakai langsung: --weights "{z}" (skrip menyalinnya ke folder temp sebagai .pt), '
                "atau ganti namanya menjadi best.pt."
            )
        elif kind == "arsip":
            hint += f'\n"{z.name}" adalah arsip zip biasa: ekstrak dulu, lalu pastikan best.pt hasil ekstraknya ada di folder ini.'
    raise SystemExit(
        f"File bobot tidak ditemukan: {value}\n"
        f"Folder yang dicari: {here}\n"
        "Taruh best.pt (hasil training di Kaggle) di folder yang sama dengan realtime.py, "
        'atau beri path lengkapnya, mis. --weights "C:/proyek/best.pt".' + hint
    )


def as_pt(path):
    """Ultralytics menentukan format model dari ekstensi file, jadi zip yang sebenarnya bobot PyTorch
    (mis. best.zip) disalin ke folder temp sebagai .pt. File asli tidak diubah dan tidak perlu di-rename."""
    path = Path(path)
    if path.suffix.lower() == ".pt":
        return str(path)
    kind = zip_kind(path) if path.suffix.lower() == ".zip" else None
    if kind == "arsip":
        raise SystemExit(
            f'"{path.name}" adalah arsip zip biasa, bukan file bobot. '
            "Ekstrak dulu, lalu arahkan --weights ke file .pt di dalamnya."
        )
    if kind != "torch":
        return str(path)  # format hasil export lain (onnx, dll.) dibiarkan apa adanya
    dest = Path(tempfile.gettempdir()) / "strawberry_disease_weights" / f"{path.stem}.pt"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    except OSError as e:
        raise SystemExit(f"Gagal menyalin {path} ke {dest}: {e}")
    print(f'Catatan: "{path.name}" sebenarnya file bobot PyTorch ber-ekstensi .zip; dipakai lewat salinan {dest}', flush=True)
    return str(dest)


def resolve_weights(value):
    """Cari file bobot, lalu pastikan berekstensi .pt agar bisa dimuat Ultralytics."""
    return as_pt(find_weights(value))


def is_live_source(source):
    """True untuk webcam (angka) atau stream jaringan; False untuk file video lokal."""
    return isinstance(source, int) or str(source).lower().startswith(
        ("http://", "https://", "rtsp://", "rtmp://", "udp://", "tcp://")
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None, help=f"file bobot hasil training (default: {DEFAULT_WEIGHTS}, atau best.pt di folder ini)")
    ap.add_argument("--fruit-weights", default=None, help="opsional: bobot model kematangan (ripe/unripe) untuk memfilter penyakit buah")
    ap.add_argument("--fruit-conf", type=float, default=0.30, help="confidence minimum model buah (default 0.30 agar buah mentah tidak mudah terlewat)")
    ap.add_argument("--min-ios", type=float, default=0.40, help="minimum fraksi area kotak penyakit yang berada di dalam kotak buah")
    ap.add_argument("--show-fruit", action="store_true", help="gambar kotak buah strawberry (hijau) di jendela video & Telegram")
    ap.add_argument("--show-rejected", action="store_true", help="gambar kotak penyakit buah yang dibuang filter (kuning) untuk evaluasi")
    ap.add_argument("--source", default="0", help="indeks webcam (0, 1, ...), URL stream (http/rtsp), atau file video")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35, help="naikkan jika terlalu banyak alarm palsu")
    ap.add_argument("--fps", type=float, default=5, help="batas inferensi per detik untuk webcam/stream (hemat CPU/daya)")
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--alert-conf", type=float, default=0.75, help="confidence minimum agar alarm dikirim (--conf tetap jadi ambang kandidat)")
    ap.add_argument("--remind-after", type=float, default=86400, help="detik; kirim pengingat jika penyakit yang sama masih terdeteksi")
    ap.add_argument("--show", action=argparse.BooleanOptionalAction, default=True, help="tampilkan jendela video (--no-show untuk headless)")
    ap.add_argument("--mqtt-host")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--mqtt-topic", default="strawberry/disease")
    ap.add_argument("--telegram-token", default=os.environ.get("TELEGRAM_TOKEN"), help="token bot dari @BotFather (disarankan lewat env TELEGRAM_TOKEN)")
    ap.add_argument("--telegram-chat-id", default=os.environ.get("TELEGRAM_CHAT_ID"), help="chat id penerima (env TELEGRAM_CHAT_ID)")
    ap.add_argument("--telegram-cooldown", type=float, default=300, help="jeda minimal (detik) antar notifikasi untuk penyakit yang sama")
    args = ap.parse_args()

    if args.weights is None:  # pakai model terbaru jika ada, kalau tidak cari best.pt seperti biasa
        newest = Path(__file__).resolve().parent / DEFAULT_WEIGHTS
        args.weights = str(newest) if newest.is_file() else "best.pt"
    weights = resolve_weights(args.weights)  # sebelum import berat, supaya pesan error langsung muncul
    fruit_weights = resolve_weights(args.fruit_weights) if args.fruit_weights else None

    import cv2
    from ultralytics import YOLO

    model = YOLO(weights)
    names = model.names
    fruit_model = YOLO(fruit_weights) if fruit_weights else None

    source = int(args.source) if args.source.isdigit() else args.source
    live = is_live_source(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Tidak bisa membuka sumber video: {args.source}")

    publish = make_publisher(args.mqtt_host, args.mqtt_port, args.mqtt_topic)
    notify, send_text = make_telegram_notifier(args.telegram_token, args.telegram_chat_id, args.telegram_cooldown)
    if send_text:
        send_text("\u2705 Detektor penyakit strawberry aktif.")
    debouncer = Debouncer(args.window, args.min_hits, args.alert_conf)
    since, reminded = {}, {}  # kapan penyakit mulai terdeteksi / kapan pengingat terakhir dikirim
    min_gap = 1.0 / args.fps if live else 0.0  # file video: semua frame diproses
    last = 0.0
    print(f"Model penyakit dimuat: {weights} | {len(names)} kelas: {list(names.values())}", flush=True)
    if fruit_model:
        print(f"Filter buah dimuat: {fruit_weights} | kelas: {list(fruit_model.names.values())}", flush=True)
    print("Berhenti: tekan q di jendela video, atau Ctrl+C di terminal.", flush=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if not live:  # file video sudah habis
                    print("Video selesai.", flush=True)
                    break
                print("Frame gagal dibaca, menyambungkan ulang...", flush=True)  # stream putus
                cap.release()
                time.sleep(2)
                cap = cv2.VideoCapture(source)
                continue

            now = time.time()
            if now - last < min_gap:
                # Frame tetap dibaca agar buffer kamera tidak menumpuk, tapi tidak diproses.
                # Jendela tetap dipantau supaya tidak "Not Responding" saat --fps kecil.
                if args.show and cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            last = now

            result = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            disease_dets = []
            for box in result.boxes:
                label = names[int(box.cls)]
                if label in NON_DISEASE_CLASSES:
                    continue
                disease_dets.append({
                    "xyxy": box.xyxy[0].tolist(),
                    "label": label,
                    "conf": float(box.conf),
                })

            fruit_boxes, rejected = [], []
            if fruit_model is not None:
                need_fruit = args.show_fruit or any(d["label"] in FRUIT_DISEASES for d in disease_dets)
                if need_fruit:
                    r_fruit = fruit_model.predict(frame, imgsz=args.imgsz, conf=args.fruit_conf, verbose=False)[0]
                    for box in r_fruit.boxes:
                        fruit_boxes.append({
                            "xyxy": box.xyxy[0].tolist(),
                            "label": r_fruit.names[int(box.cls)],
                            "conf": float(box.conf),
                        })
                accepted, rejected = filter_fruit_diseases(disease_dets, fruit_boxes, min_ios=args.min_ios)
            else:
                accepted = disease_dets

            stats = {}
            for d in accepted:
                name = d["label"]
                s = stats.setdefault(name, {"count": 0, "max_conf": 0.0, "fruit_states": set()})
                s["count"] += 1
                s["max_conf"] = round(max(s["max_conf"], d["conf"]), 3)
                if "fruit_state" in d:
                    s["fruit_states"].add(d["fruit_state"])

            appeared, cleared = debouncer.update({n: s["max_conf"] for n, s in stats.items()})
            stamp = datetime.now().isoformat(timespec="seconds")

            annotated = None
            if (notify and appeared) or args.show:
                annotated = draw_detections(
                    frame,
                    accepted,
                    rejected=rejected,
                    fruit_boxes=fruit_boxes,
                    show_rejected=args.show_rejected,
                    show_fruit=args.show_fruit,
                )

            for name in sorted(appeared):
                s = stats.get(name, {})
                event = {
                    "time": stamp,
                    "event": "detected",
                    "disease": name,
                    "count": s.get("count", 0),
                    "max_conf": s.get("max_conf", 0.0),
                }
                if s.get("fruit_states"):
                    event["fruit_states"] = sorted(s["fruit_states"])
                publish(event)
                if notify:
                    notify(event, annotated)
            for name in sorted(cleared):
                publish({"time": stamp, "event": "cleared", "disease": name})

            for name in appeared:
                since[name] = now
            for name in cleared:
                since.pop(name, None)
                reminded.pop(name, None)
            if send_text:
                for name, t0 in since.items():
                    if now - reminded.get(name, t0) >= args.remind_after:
                        reminded[name] = now
                        send_text(f"\U0001F501 {NAMA_PENYAKIT.get(name, name)} masih terdeteksi sejak {datetime.fromtimestamp(t0):%d/%m %H:%M}")

            if args.show:
                cv2.imshow("Strawberry disease (tekan q untuk keluar)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("Dihentikan.", flush=True)
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()