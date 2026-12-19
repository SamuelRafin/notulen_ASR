"""Server FastAPI + WebSocket untuk notulen real-time.

Jalankan dari folder app/:
  uvicorn server:app --port 8000                                  # model base bawaan
  MODEL_PATH=../runs/T2/ct2 uvicorn server:app --port 8000          # model hasil fine-tuning (Linux/Mac)
  set MODEL_PATH=..\\runs\\T2\\ct2  lalu  uvicorn server:app --port 8000   # Windows CMD

Pengaturan lewat environment variable (semua opsional):
  MODEL_PATH  path model CTranslate2 atau nama model (tiny/base/small). Bawaan: base
  DEVICE      auto / cpu / cuda. auto = pakai GPU NVIDIA kalau ada, kalau tidak CPU.
  BEAM        ukuran beam search. Bawaan: 3 di GPU, 1 di CPU (di CPU beam 1 lebih cepat dan hasilnya tidak lebih jelek).
  PROMPT      on / off. on = pakai prompt istilah rapat bawaan. Pakai off untuk evaluasi.
  CPU_THREADS jumlah thread CPU untuk model. 0 = bawaan faster-whisper (4). Coba sama dengan jumlah core.
  MAX_BUFFER  detik audio maksimal sebelum semua kata dipaksa jadi pasti. Bawaan: 15.
  SAVE_AUDIO  1 = simpan rekaman tiap sesi ke app/rekaman_sesi/ (untuk user testing, HANYA dengan consent).
"""
import asyncio
import csv
import json
import os
import time
import wave
from datetime import datetime
from pathlib import Path

import ctranslate2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel

from streaming import SAMPLE_RATE, StreamingTranscriber, build_prompt

BASE_DIR = Path(__file__).parent
LOG_PATH = BASE_DIR / "latency_log.csv"
LOG_HEADER = ["model", "device", "beam", "prompt", "session_s", "buffer_s", "infer_s", "rtf",
              "n_confirmed", "partial_words"]

MODEL_PATH = os.environ.get("MODEL_PATH", "base")
if ("/" in MODEL_PATH or "\\" in MODEL_PATH) and not (Path(MODEL_PATH) / "model.bin").exists():
    # path tidak ada -> faster-whisper akan salah mengira ini nama model, pesannya membingungkan
    raise SystemExit(f"[server] Folder model tidak ditemukan atau tidak berisi model.bin: {Path(MODEL_PATH).resolve()}\n"
                     f"         Cek path MODEL_PATH (harus folder hasil konversi CTranslate2 yang berisi model.bin).")
DEVICE = os.environ.get("DEVICE", "auto").lower()
if DEVICE == "auto":
    DEVICE = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
BEAM = int(os.environ.get("BEAM", "3" if DEVICE == "cuda" else "1"))
USE_PROMPT = os.environ.get("PROMPT", "on").lower() != "off"
CPU_THREADS = int(os.environ.get("CPU_THREADS", "0"))
MAX_BUFFER = float(os.environ.get("MAX_BUFFER", "15"))
SAVE_AUDIO = os.environ.get("SAVE_AUDIO", "0") == "1"
AUDIO_DIR = BASE_DIR / "rekaman_sesi"



def load_model(device, beam):
    compute = "int8_float16" if device == "cuda" else "int8"   # int8 paling cepat di CPU
    m = WhisperModel(MODEL_PATH, device=device, compute_type=compute, cpu_threads=CPU_THREADS)
    # Pemanasan: transkripsi pertama selalu lambat, jadi dilakukan sekali sebelum ada user.
    # Ini juga mengecek apakah library CUDA benar-benar bisa dipakai.
    t = time.perf_counter()
    segments, _ = m.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="id", beam_size=beam)
    list(segments)
    print(f"[server] model={MODEL_PATH} device={device} compute={compute} beam={beam} prompt={USE_PROMPT} "
          f"cpu_threads={CPU_THREADS} max_buffer={MAX_BUFFER} save_audio={SAVE_AUDIO}")
    print(f"[server] pemanasan selesai dalam {time.perf_counter() - t:.1f} dtk, siap dipakai")
    return m


try:
    model = load_model(DEVICE, BEAM)
except Exception as e:
    if DEVICE != "cuda":
        raise
    # GPU NVIDIA terdeteksi tapi library CUDA/cuDNN belum lengkap -> pakai CPU saja
    print(f"[server] GPU gagal dipakai ({e}). Pindah ke CPU.")
    DEVICE = "cpu"
    BEAM = int(os.environ.get("BEAM", "1"))
    model = load_model(DEVICE, BEAM)

app = FastAPI()


def prepare_log():
    """Log lama punya kolom berbeda. Kalau ketemu, simpan dengan nama lain supaya tidak tercampur."""
    if LOG_PATH.exists():
        with open(LOG_PATH, newline="") as f:
            first = next(csv.reader(f), [])
        if first != LOG_HEADER:
            LOG_PATH.rename(LOG_PATH.with_name("latency_log_lama.csv"))


def save_session_audio(chunks):
    """Simpan audio satu sesi sebagai wav 16 kHz mono (bisa langsung dipakai siapkan_e4.py)."""
    if not chunks:
        return
    AUDIO_DIR.mkdir(exist_ok=True)
    path = AUDIO_DIR / f"sesi_{datetime.now():%Y%m%d_%H%M%S}.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(b"".join(chunks))
    print(f"[server] rekaman disimpan: {path}")


def write_log(row):
    is_new = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(LOG_HEADER)
        writer.writerow(row)


prepare_log()


@app.get("/")
def index():
    # no-store: browser selalu mengambil versi halaman terbaru, bukan dari cache
    return FileResponse(BASE_DIR / "static" / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/info")
def info():
    return {"model": Path(MODEL_PATH).parent.name if "/" in MODEL_PATH or "\\" in MODEL_PATH else MODEL_PATH,
            "device": DEVICE, "beam": BEAM, "prompt": USE_PROMPT}


@app.websocket("/ws")
async def transcribe_socket(ws: WebSocket):
    await ws.accept()
    stream = StreamingTranscriber(model, beam_size=BEAM, prompt=build_prompt(USE_PROMPT, ""), max_buffer_s=MAX_BUFFER)
    loop = asyncio.get_running_loop()
    session_start = time.perf_counter()
    pending = []                 # potongan audio yang masuk selama model sedang bekerja
    raw_audio = []               # salinan audio mentah untuk disimpan (kalau SAVE_AUDIO=1)
    state = {"stop": False, "closed": False}

    async def receive_audio():
        """Terima pesan dari browser terus-menerus, terpisah dari proses transkripsi.
        Jadi audio tidak menumpuk di antrean walaupun model lebih lambat dari audio."""
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                state["closed"] = True
                return
            if message.get("bytes") is not None:
                if SAVE_AUDIO:
                    raw_audio.append(message["bytes"])
                pcm = np.frombuffer(message["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                pending.append(pcm)
            elif message.get("text") == "stop":
                state["stop"] = True
                return
            elif message.get("text"):
                data = json.loads(message["text"])   # pengaturan dari halaman web
                if data.get("type") == "config":
                    stream.prompt = build_prompt(USE_PROMPT, data.get("terms", ""))

    def take_pending():
        # pindahkan semua audio yang sudah masuk ke buffer (dijalankan saat model tidak bekerja)
        while pending:
            stream.add_audio(pending.pop(0))

    receiver = asyncio.create_task(receive_audio())
    try:
        while not state["stop"] and not state["closed"]:
            take_pending()
            if not stream.ready():
                await asyncio.sleep(0.05)
                continue

            buffer_s = stream.buffer_seconds()
            start = time.perf_counter()
            # inference berat dijalankan di thread lain supaya websocket tetap responsif
            confirmed, partial = await loop.run_in_executor(None, stream.step)
            infer_s = time.perf_counter() - start

            write_log([MODEL_PATH, DEVICE, BEAM, int(stream.prompt is not None),
                       round(start - session_start, 2), round(buffer_s, 2), round(infer_s, 3),
                       round(infer_s / max(buffer_s, 1e-6), 3), len(confirmed), len(partial.split())])
            await ws.send_json({"type": "update", "confirmed": confirmed, "partial": partial,
                                "infer_s": round(infer_s, 2)})

        if state["stop"]:
            take_pending()
            confirmed, partial = await loop.run_in_executor(None, stream.finish)
            await ws.send_json({"type": "final", "confirmed": confirmed, "partial": partial, "infer_s": 0})
    except (WebSocketDisconnect, RuntimeError):
        # browser ditutup atau di-refresh di tengah sesi: cukup hentikan sesi ini
        print("[server] koneksi browser terputus, sesi dihentikan")
    finally:
        receiver.cancel()
        if SAVE_AUDIO:
            save_session_audio(raw_audio)
