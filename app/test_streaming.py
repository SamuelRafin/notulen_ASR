"""Uji logika konfirmasi kata tanpa model asli (pakai model palsu).
Jalankan dari folder app/:  python test_streaming.py
"""
import numpy as np

from streaming import SAMPLE_RATE, StreamingTranscriber


class FakeWord:
    def __init__(self, word, start, end):
        self.word, self.start, self.end = " " + word, start, end


class FakeSegment:
    def __init__(self, words):
        self.words = words


class FakeModel:
    """Mengembalikan hasil transkripsi yang sudah disiapkan, satu per pemanggilan."""

    def __init__(self, hypotheses):
        self.hypotheses = list(hypotheses)

    def transcribe(self, audio, **kwargs):
        words = self.hypotheses.pop(0)
        seg = FakeSegment([FakeWord(w, i * 0.3, i * 0.3 + 0.25) for i, w in enumerate(words)])
        return [seg], None


def one_second():
    return np.zeros(SAMPLE_RATE, dtype=np.float32)


def main():
    model = FakeModel([
        ["selamat", "pagi"],                      # belum ada pembanding -> semua sementara
        ["selamat", "pagi", "semuanya"],          # selamat, pagi sama -> pasti
        ["semuanya", "hari", "ini"],              # semuanya sama -> pasti
    ])
    stream = StreamingTranscriber(model)
    confirmed_text = []

    for step_no in range(3):
        stream.add_audio(one_second())
        assert stream.ready()
        confirmed, partial = stream.step()
        confirmed_text += [w["w"] for w in confirmed]
        print(step_no + 1, "pasti:", [w["w"] for w in confirmed], "| sementara:", partial)

    assert confirmed_text == ["selamat", "pagi", "semuanya"], confirmed_text
    assert stream.prev_words and [w["w"] for w in stream.prev_words] == ["hari", "ini"]

    model.hypotheses = [["hari", "ini", "kita", "rapat"]]
    words, _ = stream.finish()
    assert [w["w"] for w in words] == ["hari", "ini", "kita", "rapat"]
    print("Semua pengecekan lolos.")


if __name__ == "__main__":
    main()
