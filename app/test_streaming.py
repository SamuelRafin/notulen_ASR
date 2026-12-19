"""Uji logika konfirmasi kata tanpa model asli (pakai model palsu).
Jalankan dari folder app/:  python test_streaming.py
"""
import numpy as np

from streaming import SAMPLE_RATE, StreamingTranscriber, build_prompt


class FakeWord:
    def __init__(self, word, start, end, probability=0.9):
        self.word, self.start, self.end = " " + word, start, end
        self.probability = probability


class FakeSegment:
    def __init__(self, words, compression_ratio=1.5):
        self.words = words
        self.compression_ratio = compression_ratio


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
    assert all("p" in w for w in stream.prev_words), "nilai keyakinan kata harus ikut terkirim"
    assert stream.prev_words and [w["w"] for w in stream.prev_words] == ["hari", "ini"]

    model.hypotheses = [["hari", "ini", "kita", "rapat"]]
    words, _ = stream.finish()
    assert [w["w"] for w in words] == ["hari", "ini", "kita", "rapat"]
    assert build_prompt(False, "") is None
    assert build_prompt(False, "Samuel, FastAPI") == "Nama dan istilah: Samuel, FastAPI."
    assert build_prompt(True, "").startswith("Notulen rapat")
    # kata dobel di sambungan buffer: "saya" sudah pasti, lalu muncul lagi di awal buffer baru
    model2 = FakeModel([["nama", "saya"], ["nama", "saya", "samuel"], ["saya", "samuel", "suka"]])
    s2 = StreamingTranscriber(model2)
    hasil = []
    for _ in range(3):
        s2.add_audio(one_second())
        hasil += [w["w"] for w in s2.step()[0]]
    assert hasil == ["nama", "saya", "samuel"], "kata 'saya' tidak boleh dobel: %s" % hasil
    assert [w["w"] for w in s2.prev_words] == ["suka"]
    # halusinasi pengulangan: kata sama berturut-turut dipotong jadi maksimal 3
    model3 = FakeModel([["rapat", "ditutup"] + ["setiap"] * 20])
    s3 = StreamingTranscriber(model3)
    s3.add_audio(one_second())
    s3.step()
    assert [w["w"] for w in s3.prev_words] == ["rapat", "ditutup", "setiap", "setiap", "setiap"]

    # segmen dengan compression ratio tinggi dibuang seluruhnya
    class LoopModel:
        def transcribe(self, audio, **kw):
            ok = FakeSegment([FakeWord("halo", 0, 0.3)])
            loop = FakeSegment([FakeWord("setiap", 0.4 + i * 0.1, 0.45 + i * 0.1) for i in range(30)], 8.0)
            return [ok, loop], None
    s4 = StreamingTranscriber(LoopModel())
    s4.add_audio(one_second())
    s4.step()
    assert [w["w"] for w in s4.prev_words] == ["halo"]
    print("Semua pengecekan lolos.")


if __name__ == "__main__":
    main()
