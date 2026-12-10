"""Server FastAPI + WebSocket untuk notulen real-time.

Jalankan dari folder app/:
  MODEL_PATH=base uvicorn server:app --port 8000
  MODEL_PATH=../runs/T1/ct2 uvicorn server:app --port 8000   # model hasil fine-tuning
"""
import asyncio
import csv
import os
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from faster_whisper import WhisperModel

from streaming import StreamingTranscriber

BASE_DIR = Path(__file__).parent
MODEL_PATH = os.environ.get("MODEL_PATH", "base")
LOG_PATH = BASE_DIR / "latency_log.csv"

app = FastAPI()
model = WhisperModel(MODEL_PATH, device="auto", compute_type="int8")


def write_log(row):
    is_new = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["model", "session_s", "buffer_s", "infer_s", "rtf", "n_confirmed", "partial_words"])
        writer.writerow(row)


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.websocket("/ws")
async def transcribe_socket(ws: WebSocket):
    await ws.accept()
    stream = StreamingTranscriber(model)
    loop = asyncio.get_running_loop()
    session_start = time.perf_counter()

    while True:
        message = await ws.receive()
        if message["type"] == "websocket.disconnect":
            break

        if message.get("bytes") is not None:
            pcm = np.frombuffer(message["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
            stream.add_audio(pcm)
            if not stream.ready():
                continue

            buffer_s = stream.buffer_seconds()
            start = time.perf_counter()
            # inference berat dijalankan di thread lain supaya websocket tetap responsif
            confirmed, partial = await loop.run_in_executor(None, stream.step)
            infer_s = time.perf_counter() - start

            write_log([MODEL_PATH, round(start - session_start, 2), round(buffer_s, 2), round(infer_s, 3),
                       round(infer_s / max(buffer_s, 1e-6), 3), len(confirmed), len(partial.split())])
            await ws.send_json({"type": "update", "confirmed": confirmed, "partial": partial,
                                "infer_s": round(infer_s, 2)})

        elif message.get("text") == "stop":
            confirmed, partial = await loop.run_in_executor(None, stream.finish)
            await ws.send_json({"type": "final", "confirmed": confirmed, "partial": partial, "infer_s": 0})
            break
