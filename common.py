import json
import re
import unicodedata

import jiwer

SAMPLE_RATE = 16000


def normalize_text(text):
    """Samakan format teks sebelum hitung WER: huruf kecil, tanpa tanda baca."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_manifest(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def save_manifest(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def compute_wer_cer(references, hypotheses):
    """WER dan CER untuk seluruh kumpulan data (bukan rata-rata per kalimat)."""
    refs, hyps = [], []
    for ref, hyp in zip(references, hypotheses):
        ref, hyp = normalize_text(ref), normalize_text(hyp)
        if ref:  # jiwer tidak menerima referensi kosong
            refs.append(ref)
            hyps.append(hyp)
    return jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)
