"""Hitung WER/CER dan real-time factor (RTF) di satu set data dan satu kondisi uji.

Baseline (B0, model asli):
  python evaluate.py --model base --manifest data/cv_test.jsonl --name B0 --condition clean
Model hasil fine-tuning (sudah dikonversi ke format CTranslate2, lihat README):
  python evaluate.py --model runs/T1/ct2 --manifest data/cv_test.jsonl --name T1 --condition noise10
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from augment import add_noise, add_reverb, change_speed
from common import SAMPLE_RATE, compute_wer_cer, load_manifest

CONDITIONS = {
    "clean": lambda audio, rng: audio,
    "noise20": lambda audio, rng: add_noise(audio, 20, rng),
    "noise10": lambda audio, rng: add_noise(audio, 10, rng),
    "noise5": lambda audio, rng: add_noise(audio, 5, rng),
    "fast125": lambda audio, rng: change_speed(audio, 1.25),
    "reverb": lambda audio, rng: add_reverb(audio, rng),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="nama ukuran (tiny/base/small) atau folder CTranslate2")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--name", required=True, help="label model, mis. B0 / T1 / T2")
    parser.add_argument("--condition", default="clean", choices=CONDITIONS.keys())
    parser.add_argument("--max_n", type=int, default=0)
    parser.add_argument("--compute_type", default="int8")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = load_manifest(args.manifest)
    if args.max_n:
        rows = rows[: args.max_n]

    model = WhisperModel(args.model, device="auto", compute_type=args.compute_type)
    apply_condition = CONDITIONS[args.condition]

    refs, hyps, rtfs, per_utt = [], [], [], []
    for i, row in enumerate(rows):
        audio, _ = sf.read(row["audio"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        rng = np.random.default_rng(args.seed + i)  # noise sama untuk semua model
        audio = apply_condition(audio, rng)

        start = time.perf_counter()
        segments, _ = model.transcribe(audio, language="id", beam_size=1, condition_on_previous_text=False)
        text = " ".join(seg.text.strip() for seg in segments)
        elapsed = time.perf_counter() - start

        rtf = elapsed / (len(audio) / SAMPLE_RATE)
        refs.append(row["text"])
        hyps.append(text)
        rtfs.append(rtf)
        per_utt.append([row["audio"], row["text"], text, round(rtf, 3)])

    wer, cer = compute_wer_cer(refs, hyps)
    summary = {"model": args.name, "manifest": os.path.basename(args.manifest), "condition": args.condition,
               "n": len(rows), "wer": round(wer, 4), "cer": round(cer, 4), "mean_rtf": round(float(np.mean(rtfs)), 3)}
    print(summary)

    with open(os.path.join(args.out_dir, "summary.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")

    # simpan per kalimat untuk error analysis
    manifest_name = os.path.splitext(os.path.basename(args.manifest))[0]
    detail_path = os.path.join(args.out_dir, f"detail_{args.name}_{manifest_name}_{args.condition}.csv")
    with open(detail_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["audio", "reference", "hypothesis", "rtf"])
        writer.writerows(per_utt)


if __name__ == "__main__":
    main()
