"""Logika transkripsi bertahap (streaming) di atas faster-whisper.

Whisper bukan model streaming, jadi caranya: transkripsi ulang audio yang sudah terkumpul
tiap beberapa detik. Kata yang sama di dua hasil berturut-turut dianggap pasti (confirmed),
sisanya masih sementara (partial). Ini versi sederhana dari pendekatan LocalAgreement.
"""
import numpy as np

SAMPLE_RATE = 16000


def _clean(word):
    return "".join(ch for ch in word.lower() if ch.isalnum())


class StreamingTranscriber:
    def __init__(self, model, language="id", min_step_s=1.0, max_buffer_s=15.0):
        self.model = model
        self.language = language
        self.min_step_samples = int(min_step_s * SAMPLE_RATE)
        self.max_buffer_s = max_buffer_s

        self.buffer = np.zeros(0, dtype=np.float32)
        self.buffer_start = 0.0      # waktu (detik) awal buffer dalam sesi
        self.new_samples = 0
        self.prev_words = []         # kata sementara dari hasil sebelumnya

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
            beam_size=3,
            word_timestamps=True,
            vad_filter=True,
            initial_prompt="Notulen rapat tim pengembangan aplikasi: backend, frontend, API, database, repository GitHub, user testing, deployment, deadline.",
            condition_on_previous_text=False,
        )
        words = []
        for seg in segments:
            for w in seg.words or []:
                words.append({
                    "w": w.word.strip(),
                    "start": w.start + self.buffer_start,
                    "end": w.end + self.buffer_start,
                })
        return words

    def _trim_to(self, session_time):
        cut = int((session_time - self.buffer_start) * SAMPLE_RATE)
        cut = max(0, min(cut, len(self.buffer)))
        self.buffer = self.buffer[cut:]
        self.buffer_start += cut / SAMPLE_RATE

    def step(self):
        """Proses buffer saat ini. Mengembalikan (kata_baru_yang_pasti, teks_sementara)."""
        self.new_samples = 0
        words = self._transcribe()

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
            self._trim_to(confirmed[-1]["end"])
        elif not words and self.buffer_seconds() > 5:
            # hanya hening: buang audio lama, sisakan 0,5 detik
            self._trim_to(self.buffer_start + self.buffer_seconds() - 0.5)

        self.prev_words = rest
        return confirmed, " ".join(w["w"] for w in rest)

    def finish(self):
        """Dipanggil saat user menekan Berhenti: semua kata tersisa dijadikan pasti."""
        words = self._transcribe() if len(self.buffer) else []
        self.buffer = np.zeros(0, dtype=np.float32)
        self.prev_words = []
        return words, ""
