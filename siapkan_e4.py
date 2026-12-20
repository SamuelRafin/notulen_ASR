"""Siapkan rekaman E4: ubah ke wav 16 kHz mono dan buat data/e4.jsonl.

Cara pakai (jalankan dari folder utama repo):
  1. Taruh rekaman (m4a, wav, mp3, flac, atau ogg) di folder rekaman_mentah/
  2. Simpan naskah yang dibaca di file naskah.txt
  3. python siapkan_e4.py
File m4a/aac dibaca lewat PyAV (pip install av), tidak perlu memasang ffmpeg.
"""
import json
import os
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
RAW_DIR = "rekaman_mentah"
OUT_DIR = os.path.join("data", "e4")
AV_EXT = (".m4a", ".aac", ".mp4", ".opus", ".ogg")
SF_EXT = (".wav", ".mp3", ".flac")


def read_with_av(path):
    """Baca m4a/aac dan kembalikan audio float32 mono 16 kHz."""
    import av

    container = av.open(path)
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
    chunks = []

    def collect(result):
        frames = result if isinstance(result, list) else [result]
        for frame in frames:
            if frame is not None:
                chunks.append(frame.to_ndarray().reshape(-1))

    for frame in container.decode(audio=0):
        collect(resampler.resample(frame))
    collect(resampler.resample(None))  # ambil sisa
    container.close()
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def read_audio(path):
    """Baca file apa pun yang didukung dan kembalikan audio float32 mono 16 kHz."""
    if path.lower().endswith(AV_EXT):
        return read_with_av(path)
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    return audio


os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.exists("naskah.txt"):
    raise SystemExit("File naskah.txt belum ada. Buat file itu dan isi dengan naskah yang dibaca.")
naskah = " ".join(open("naskah.txt", encoding="utf-8").read().split())

files = [n for n in sorted(os.listdir(RAW_DIR)) if n.lower().endswith(AV_EXT + SF_EXT)]
if not files:
    raise SystemExit(f"Belum ada rekaman di folder {RAW_DIR}/. Taruh file m4a/wav/mp3 di sana lalu jalankan lagi.")

rows = []
for name in files:
    try:
        audio = read_audio(os.path.join(RAW_DIR, name))
    except ImportError:
        raise SystemExit("Untuk membaca m4a, jalankan dulu: pip install av")
    out_path = os.path.join(OUT_DIR, os.path.splitext(name)[0] + ".wav")
    sf.write(out_path, audio, SR)
    rows.append({"audio": out_path.replace("\\", "/"), "text": naskah})
    print(f"{name} -> {out_path}: {len(audio) / SR:.1f} detik")

with open(os.path.join("data", "e4.jsonl"), "w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"Selesai: {len(rows)} rekaman -> data/e4.jsonl")
