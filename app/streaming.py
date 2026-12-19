"""Logika transkripsi bertahap (streaming) di atas faster-whisper.

Whisper bukan model streaming, jadi caranya: transkripsi ulang audio yang sudah terkumpul
tiap beberapa detik. Kata yang sama di dua hasil berturut-turut dianggap pasti (confirmed),
sisanya masih sementara (partial). Ini versi sederhana dari pendekatan LocalAgreement.
"""
import numpy as np

SAMPLE_RATE = 16000

# Prompt bawaan berisi istilah rapat. Bisa dimatikan (PROMPT=off di server) untuk evaluasi,
# karena istilah ini juga muncul di naskah rapat dan bisa membuat WER terlihat lebih bagus.
DEFAULT_PROMPT = ("Notulen rapat tim pengembangan aplikasi: backend, frontend, API, database, "
                  "repository GitHub, user testing, deployment, deadline.")


def _clean(word):
    return "".join(ch for ch in word.lower() if ch.isalnum())


def drop_repeats(words, max_run=3):
    """Whisper kadang terjebak mengulang kata yang sama ("setiap, setiap, setiap, ...").
    Kata yang sama lebih dari max_run kali berturut-turut dibuang."""
    out = []
    for w in words:
        run = 0
        for prev in reversed(out):
            if _clean(prev["w"]) != _clean(w["w"]):
                break
            run += 1
        if run < max_run:
            out.append(w)
    return out


def build_prompt(use_default, terms):
    """Gabungkan prompt bawaan dengan nama/istilah yang diisi user di halaman web."""
    parts = []
    if use_default:
        parts.append(DEFAULT_PROMPT)
    terms = (terms or "").strip()
    if terms:
        parts.append("Nama dan istilah: " + terms + ".")
    return " ".join(parts) or None


class StreamingTranscriber:
    def __init__(self, model, language="id", min_step_s=1.0, max_buffer_s=15.0,
                 beam_size=1, prompt=None):
        self.model = model
        self.language = language
        self.min_step_samples = int(min_step_s * SAMPLE_RATE)
        self.max_buffer_s = max_buffer_s
        self.beam_size = beam_size
        self.prompt = prompt

        self.buffer = np.zeros(0, dtype=np.float32)
        self.buffer_start = 0.0      # waktu (detik) awal buffer dalam sesi
        self.new_samples = 0
        self.prev_words = []         # kata sementara dari hasil sebelumnya
        self.last_word = None        # kata pasti terakhir, untuk mencegah kata dobel di sambungan buffer

    def add_audio(self, chunk):
        self.buffer = np.concatenate([self.buffer, chunk])
        self.new_samples += len(chunk)

    def ready(self):
        return self.new_samples >= self.min_step_samples

    def buffer_seconds(self):
        return len(self.buffer) / SAMPLE_RATE

    def _transcribe(self):
        segments, _ = self.model.transcribe(
            self.buffer,
            language=self.language,
            beam_size=self.beam_size,
            word_timestamps=True,
            vad_filter=True,
            initial_prompt=self.prompt,
            condition_on_previous_text=False,
            # tanpa fallback: kalau model ragu, faster-whisper biasanya mengulang decoding sampai 5x
            # dengan temperature lain. Itu membuat waktu proses tidak menentu. Di streaming tidak perlu,
            # karena audio yang sama akan ditranskripsi ulang di update berikutnya.
            temperature=0.0,
        )
        words = []
        for seg in segments:
            # compression ratio tinggi = teks berulang-ulang (halusinasi). Batas 2,4 sama dengan yang
            # dipakai Whisper sendiri. Tanpa temperature fallback, segmen seperti ini harus dibuang manual.
            if getattr(seg, "compression_ratio", 0) > 2.4:
                continue
            for w in seg.words or []:
                words.append({
                    "w": w.word.strip(),
                    "start": w.start + self.buffer_start,
                    "end": w.end + self.buffer_start,
                    "p": round(float(w.probability), 3),   # keyakinan model, 0 sampai 1
                })
        return drop_repeats(words)

    def _drop_repeat(self, words):
        """Buffer dipotong tepat di akhir kata pasti terakhir. Karena timestamp Whisper tidak presisi,
        ujung kata itu kadang masih terdengar dan ditulis lagi (contoh: "saya Saya").
        Kata pertama dibuang kalau sama dengan kata pasti terakhir dan letaknya di awal buffer."""
        if words and self.last_word and _clean(words[0]["w"]) == self.last_word \
                and words[0]["start"] - self.buffer_start < 0.5:
            return words[1:]
        return words

    def _trim_to(self, session_time):
        cut = int((session_time - self.buffer_start) * SAMPLE_RATE)
        cut = max(0, min(cut, len(self.buffer)))
        self.buffer = self.buffer[cut:]
        self.buffer_start += cut / SAMPLE_RATE

    def step(self):
        """Proses buffer saat ini. Mengembalikan (kata_baru_yang_pasti, teks_sementara)."""
        self.new_samples = 0
        words = self._drop_repeat(self._transcribe())

        agree = 0
        limit = min(len(words), len(self.prev_words))
        while agree < limit and _clean(words[agree]["w"]) == _clean(self.prev_words[agree]["w"]):
            agree += 1

        # buffer terlalu panjang -> paksa semua kata jadi pasti supaya proses tidak makin lambat
        if self.buffer_seconds() > self.max_buffer_s:
            agree = len(words)

        confirmed = words[:agree]
        rest = words[agree:]

        if confirmed:
            self.last_word = _clean(confirmed[-1]["w"])
            self._trim_to(confirmed[-1]["end"])
        elif not words and self.buffer_seconds() > 5:
            # hanya hening: buang audio lama, sisakan 0,5 detik
            self._trim_to(self.buffer_start + self.buffer_seconds() - 0.5)

        self.prev_words = rest
        return confirmed, " ".join(w["w"] for w in rest)

    def finish(self):
        """Dipanggil saat user menekan Berhenti: semua kata tersisa dijadikan pasti."""
        words = self._drop_repeat(self._transcribe()) if len(self.buffer) else []
        self.buffer = np.zeros(0, dtype=np.float32)
        self.prev_words = []
        return words, ""
