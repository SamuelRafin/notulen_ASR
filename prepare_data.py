"""Ubah Common Voice / FLEURS menjadi file wav 16 kHz + manifest jsonl.

Contoh:
  python prepare_data.py --source cv --cv_dir /path/cv-corpus/id --split train --n 1000 --out data
  python prepare_data.py --source cv --cv_dir /path/cv-corpus/id --split test --n 500 --out data
  python prepare_data.py --source fleurs --split test --out data
"""
import argparse
import os

import librosa
import pandas as pd
import soundfile as sf

from common import SAMPLE_RATE, save_manifest

MAX_SECONDS = 30  # batas input Whisper


def prepare_common_voice(cv_dir, split, n, wav_dir, seed):
    table = pd.read_csv(os.path.join(cv_dir, f"{split}.tsv"), sep="\t", quoting=3)
    table = table.dropna(subset=["path", "sentence"])
    if n and n < len(table):
        table = table.sample(n=n, random_state=seed)

    rows = []
    for _, r in table.iterrows():
        audio, _ = librosa.load(os.path.join(cv_dir, "clips", r["path"]), sr=SAMPLE_RATE, mono=True)
        if len(audio) > MAX_SECONDS * SAMPLE_RATE:
            continue
        wav_path = os.path.join(wav_dir, os.path.splitext(r["path"])[0] + ".wav")
        sf.write(wav_path, audio, SAMPLE_RATE)
        rows.append({"audio": wav_path, "text": r["sentence"], "duration": len(audio) / SAMPLE_RATE})
    return rows


def prepare_fleurs(split, n, wav_dir, seed):
    from datasets import load_dataset

    data = load_dataset("google/fleurs", "id_id", split=split, trust_remote_code=True)
    if n and n < len(data):
        data = data.shuffle(seed=seed).select(range(n))

    rows = []
    for i, item in enumerate(data):
        audio = item["audio"]["array"]
        if len(audio) > MAX_SECONDS * SAMPLE_RATE:
            continue
        wav_path = os.path.join(wav_dir, f"fleurs_{split}_{i}.wav")
        sf.write(wav_path, audio, SAMPLE_RATE)
        rows.append({"audio": wav_path, "text": item["raw_transcription"], "duration": len(audio) / SAMPLE_RATE})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["cv", "fleurs"], required=True)
    parser.add_argument("--cv_dir", help="folder Common Voice berisi train.tsv, dev.tsv, test.tsv, dan clips/")
    parser.add_argument("--split", default="train", help="train / dev / test (FLEURS: train / validation / test)")
    parser.add_argument("--n", type=int, default=0, help="jumlah clip (0 = semua)")
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    name = f"{args.source}_{args.split}"
    wav_dir = os.path.join(args.out, name, "wav")
    os.makedirs(wav_dir, exist_ok=True)

    if args.source == "cv":
        rows = prepare_common_voice(args.cv_dir, args.split, args.n, wav_dir, args.seed)
    else:
        rows = prepare_fleurs(args.split, args.n, wav_dir, args.seed)

    manifest_path = os.path.join(args.out, f"{name}.jsonl")
    save_manifest(rows, manifest_path)
    hours = sum(r["duration"] for r in rows) / 3600
    print(f"{len(rows)} clip ({hours:.2f} jam) -> {manifest_path}")


if __name__ == "__main__":
    main()
