"""Benchmark streaming terkontrol: audio yang SAMA diputar ke tiap model / konfigurasi.

Audio dikirim per 0,25 detik (sama seperti browser) dengan jam virtual real-time. Kalau satu update
lebih lama dari audio yang masuk, antrean menumpuk persis seperti di server asli, dan itu terukur
sebagai keterlambatan.

Contoh (rekaman naskah rapat / E4):
  python benchmark_streaming.py --manifest data/e4.jsonl --concat 1 \
      --models runs/T2/ct2 runs_openai_whisper/T3_small/ct2 --beams 1 3 --prompts off default --repeats 3

Contoh cepat dengan FLEURS (beberapa kalimat digabung jadi satu aliran panjang):
  python benchmark_streaming.py --manifest data/fleurs_test.jsonl --max_n 10 --concat 5 \
      --models runs/T2/ct2 --beams 1 3 --prompts default

Catatan:
  - prompts "default" = pakai DEFAULT_PROMPT dari app/streaming.py, "off" = tanpa prompt.
    Prompt berisi istilah yang juga ada di naskah rapat, jadi WER E4 resmi pakai "off".
  - Simulasi meniru app/server.py: setiap kali model selesai, semua audio yang sudah masuk
    diambil sekaligus (tidak ada antrean yang menumpuk).
  - Tutup aplikasi lain saat mengukur. Pakai --repeats 3 atau lebih supaya hasil stabil.
"""
import argparse
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from common import compute_wer_cer, load_manifest  # noqa: E402
from streaming import SAMPLE_RATE, StreamingTranscriber, build_prompt  # noqa: E402

CHUNK_SAMPLES = 4000  # 0,25 detik, sama dengan blok yang dikirim browser


def build_streams(rows, concat, max_n):
    """Gabungkan beberapa kalimat jadi satu aliran panjang (dipisah jeda 0,7 detik)."""
    if max_n:
        rows = rows[:max_n]
    gap = np.zeros(int(0.7 * SAMPLE_RATE), dtype=np.float32)
    streams = []
    for i in range(0, len(rows), concat):
        parts, texts, names = [], [], []
        for row in rows[i:i + concat]:
            names.append(os.path.splitext(os.path.basename(row["audio"]))[0])
            audio, sr = sf.read(row["audio"], dtype="float32")
            if sr != SAMPLE_RATE:
                raise SystemExit(f"{row['audio']} bukan 16 kHz. Konversi dulu: ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            parts += [audio, gap]
            if row.get("text"):
                texts.append(row["text"])
        streams.append({"audio": np.concatenate(parts), "text": " ".join(texts), "name": "+".join(names)})
    return streams


def simulate(model, audio, beam, prompt_mode, max_buffer):
    """Putar satu aliran audio dengan jam virtual, meniru app/server.py.

    Audio datang per 0,25 detik. Selama model bekerja, audio baru tetap masuk; begitu model
    selesai, semua audio yang sudah tiba diambil sekaligus, lalu diproses lagi kalau sudah
    ada minimal 1 detik audio baru."""
    stream = StreamingTranscriber(model, beam_size=beam, prompt=build_prompt(prompt_mode == "default", ""),
                                  max_buffer_s=max_buffer)
    duration = len(audio) / SAMPLE_RATE
    n_chunks = int(np.ceil(len(audio) / CHUNK_SAMPLES))

    def arrival(k):  # waktu chunk ke-k selesai direkam
        return min((k + 1) * CHUNK_SAMPLES, len(audio)) / SAMPLE_RATE

    updates, word_delays, words_confirmed = [], [], []
    first_text_emit = None
    first_word_start = None
    max_wait = 0.0
    oldest_pending = None   # waktu tiba audio tertua yang belum diproses
    t = 0.0                 # jam virtual: kapan server bebas
    k = 0

    while True:
        while k < n_chunks and arrival(k) <= t + 1e-9:     # ambil semua audio yang sudah tiba
            stream.add_audio(audio[k * CHUNK_SAMPLES:(k + 1) * CHUNK_SAMPLES])
            if oldest_pending is None:
                oldest_pending = arrival(k)
            k += 1

        if stream.ready():
            max_wait = max(max_wait, t - oldest_pending)    # berapa lama audio menunggu diproses
            oldest_pending = None
            buffer_s = stream.buffer_seconds()
            t0 = time.perf_counter()
            confirmed, partial = stream.step()
            infer_s = time.perf_counter() - t0
            t += infer_s                                    # hasil sampai ke browser saat ini

            has_text = bool(confirmed) or bool(partial.strip())
            updates.append({"t_emit": t, "buffer_s": buffer_s, "infer_s": infer_s,
                            "has_text": has_text, "n_confirmed": len(confirmed)})
            for w in confirmed:
                word_delays.append(t - w["end"])            # keterlambatan kata sejak selesai diucapkan
                words_confirmed.append(w["w"])
            if has_text and first_text_emit is None:
                first_text_emit = t
            if confirmed and first_word_start is None:
                first_word_start = confirmed[0]["start"]
            continue

        if k >= n_chunks:
            break
        t = max(t, arrival(k))                              # server menganggur, tunggu audio berikutnya

    flush_words, _ = stream.finish()           # tombol Berhenti: sisa kata jadi pasti
    hypothesis = " ".join(words_confirmed + [w["w"] for w in flush_words])

    ttft = None
    if first_text_emit is not None and first_word_start is not None:
        ttft = max(0.0, first_text_emit - first_word_start)

    return {"duration": duration, "updates": updates, "word_delays": word_delays,
            "max_lag": max_wait, "ttft": ttft, "hypothesis": hypothesis}


def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def run_config(model, beam, prompt_mode, max_buffer, streams):
    """Jalankan semua aliran untuk satu konfigurasi, kembalikan ringkasan dan daftar update."""
    all_updates, delays, lags, ttfts, refs, hyps = [], [], [], [], [], []
    per_audio = []  # hasil per rekaman (misalnya per peserta user testing)
    audio_s = 0.0
    for idx, s in enumerate(streams):
        r = simulate(model, s["audio"], beam, prompt_mode, max_buffer)
        audio_s += r["duration"]
        delays += r["word_delays"]
        lags.append(r["max_lag"])
        if r["ttft"] is not None:
            ttfts.append(r["ttft"])
        for u in r["updates"]:
            all_updates.append({"stream": idx, **u})
        if s["text"]:
            refs.append(s["text"])
            hyps.append(r["hypothesis"])
        one_wer = one_cer = float("nan")
        if s["text"]:
            one_wer, one_cer = compute_wer_cer([s["text"]], [r["hypothesis"]])
        sp = [u["infer_s"] for u in r["updates"] if u["has_text"]]
        per_audio.append({"audio": s["name"], "audio_s": round(r["duration"], 1), "wer": one_wer, "cer": one_cer,
                          "infer_median_s": pct(sp, 50), "word_delay_median_s": pct(r["word_delays"], 50),
                          "ttft_s": r["ttft"], "hypothesis": r["hypothesis"]})

    speech = [u["infer_s"] for u in all_updates if u["has_text"]]
    total_infer = sum(u["infer_s"] for u in all_updates)
    wer = cer = float("nan")
    if refs:
        wer, cer = compute_wer_cer(refs, hyps)
    summary = {
        "audio_s": round(audio_s, 1), "n_updates": len(all_updates), "n_speech_updates": len(speech),
        "infer_mean_s": np.mean(speech) if speech else float("nan"),
        "infer_median_s": pct(speech, 50), "infer_p95_s": pct(speech, 95),
        "rtf": total_infer / audio_s if audio_s else float("nan"),
        "word_delay_median_s": pct(delays, 50), "word_delay_p95_s": pct(delays, 95),
        "ttft_median_s": pct(ttfts, 50), "max_lag_s": max(lags) if lags else float("nan"),
        "wer": wer, "cer": cer,
    }
    return summary, all_updates, per_audio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="jsonl berisi audio (wav 16 kHz mono) dan text")
    parser.add_argument("--models", nargs="+", required=True, help="nama ukuran atau folder CTranslate2")
    parser.add_argument("--beams", nargs="+", type=int, default=[1])
    parser.add_argument("--prompts", nargs="+", choices=["default", "off"], default=["off", "default"])
    parser.add_argument("--max_buffers", nargs="+", type=float, default=[15.0],
                        help="batas buffer (detik) sebelum semua kata dipaksa jadi pasti")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--concat", type=int, default=5, help="jumlah kalimat per aliran (1 = tanpa digabung)")
    parser.add_argument("--max_n", type=int, default=0)
    parser.add_argument("--compute_type", default="int8")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu_threads", type=int, default=0, help="0 = default faster-whisper")
    parser.add_argument("--out_dir", default="bench_results", help="pakai folder lain supaya hasil lama tidak tertimpa")
    args = parser.parse_args()

    from faster_whisper import WhisperModel

    os.makedirs(args.out_dir, exist_ok=True)
    streams = build_streams(load_manifest(args.manifest), args.concat, args.max_n)
    total_audio = sum(len(s["audio"]) for s in streams) / SAMPLE_RATE
    print(f"{len(streams)} aliran, total {total_audio:.0f} detik audio")
    print(f"Perangkat: {platform.processor() or platform.machine()}, {os.cpu_count()} thread logis, "
          f"device={args.device}, compute_type={args.compute_type}, cpu_threads={args.cpu_threads}")

    models = {}
    for path in args.models:
        models[path] = WhisperModel(path, device=args.device, compute_type=args.compute_type,
                                    cpu_threads=args.cpu_threads)

    configs = [(m, b, p, mb) for m in args.models for b in args.beams for p in args.prompts for mb in args.max_buffers]
    warm_audio = streams[0]["audio"][: 6 * SAMPLE_RATE]
    for path in args.models:  # pemanasan: hasilnya dibuang
        simulate(models[path], warm_audio, args.beams[0], args.prompts[0], args.max_buffers[0])

    rows, update_rows, audio_rows = [], [], []
    for rep in range(args.repeats):  # urutan konfigurasi diacak per ulangan supaya tidak bias urutan
        order = np.random.default_rng(rep).permutation(len(configs))
        for ci in order:
            path, beam, prompt, max_buffer = configs[ci]
            summary, updates, per_audio = run_config(models[path], beam, prompt, max_buffer, streams)
            audio_rows += [{"model": path, "beam": beam, "prompt": prompt, "max_buffer": max_buffer,
                            "repeat": rep + 1, **a} for a in per_audio]
            row = {"model": path, "beam": beam, "prompt": prompt, "max_buffer": max_buffer,
                   "cpu_threads": args.cpu_threads, "repeat": rep + 1, **summary}
            rows.append(row)
            update_rows += [{"model": path, "beam": beam, "prompt": prompt, "max_buffer": max_buffer,
                             "repeat": rep + 1, **u} for u in updates]
            print(f"[ulangan {rep + 1}] {path} beam={beam} prompt={prompt} max_buffer={max_buffer}: "
                  f"infer median {summary['infer_median_s']:.2f}s, rtf {summary['rtf']:.2f}, "
                  f"delay kata median {summary['word_delay_median_s']:.2f}s, WER {summary['wer']:.3f}")

    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(args.out_dir, "streaming_summary.csv"), index=False)
    pd.DataFrame(update_rows).to_csv(os.path.join(args.out_dir, "streaming_updates.csv"), index=False)
    per_audio = pd.DataFrame(audio_rows)
    per_audio.to_csv(os.path.join(args.out_dir, "streaming_per_audio.csv"), index=False, encoding="utf-8-sig")

    cols = ["infer_median_s", "infer_p95_s", "rtf", "word_delay_median_s", "word_delay_p95_s",
            "ttft_median_s", "max_lag_s", "wer"]
    table = result.groupby(["model", "beam", "prompt", "max_buffer", "cpu_threads"])[cols].mean().round(3)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\nRata-rata semua ulangan:")
    print(table)
    table.to_csv(os.path.join(args.out_dir, "streaming_table.csv"))
    print("\nPer rekaman (WER dan keterlambatan kata median):")
    print(per_audio[["model", "prompt", "repeat", "audio", "audio_s", "wer", "word_delay_median_s"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
