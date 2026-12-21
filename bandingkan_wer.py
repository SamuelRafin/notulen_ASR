"""Bandingkan WER dua model pada kalimat yang sama dengan bootstrap 95%.

Contoh (dari folder utama):
  python bandingkan_wer.py results/detail_B0_fleurs_test_clean.csv results/detail_T1_fleurs_test_clean.csv
"""
import sys
import jiwer
import numpy as np
import pandas as pd
from common import normalize_text


def errors_per_sentence(path):
    d = pd.read_csv(path).sort_values("audio").reset_index(drop=True)
    errs, words = [], []
    for ref, hyp in zip(d.reference, d.hypothesis.fillna("")):
        ref, hyp = normalize_text(ref), normalize_text(str(hyp))
        out = jiwer.process_words(ref, hyp)
        errs.append(out.substitutions + out.deletions + out.insertions)
        words.append(len(ref.split()))
    return d.audio.tolist(), np.array(errs), np.array(words)


audio_a, err_a, n_a = errors_per_sentence(sys.argv[1])
audio_b, err_b, n_b = errors_per_sentence(sys.argv[2])
assert audio_a == audio_b, "kedua file harus berisi kalimat yang sama"

wer_a, wer_b = 100 * err_a.sum() / n_a.sum(), 100 * err_b.sum() / n_a.sum()
rng = np.random.default_rng(42)
diffs = []
for _ in range(10000):  # ambil ulang kalimat secara acak (dengan pengembalian)
    i = rng.integers(0, len(n_a), len(n_a))
    diffs.append(100 * (err_a[i].sum() - err_b[i].sum()) / n_a[i].sum())
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"WER A = {wer_a:.2f}%  |  WER B = {wer_b:.2f}%  |  A - B = {wer_a - wer_b:.2f} poin")
print(f"CI 95% bootstrap: [{lo:.2f}; {hi:.2f}]  ->  {'signifikan' if lo > 0 or hi < 0 else 'tidak signifikan'}")