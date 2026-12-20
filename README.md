# Notulen Rapat Real-time Berbahasa Indonesia (Whisper + LoRA)

Aplikasi web yang menulis notulen rapat langsung dari mikrofon. Model Whisper di-fine-tune untuk bahasa Indonesia dengan LoRA, dan semua proses suara berjalan di komputer sendiri (tanpa API ASR eksternal).

Final project COMP6822001 Speech Recognition dan COMP6826001 Deep Learning, BINUS University.

## Fitur

- Transkripsi real-time dari mikrofon browser lewat WebSocket
- Kata yang modelnya kurang yakin diberi garis bawah oranye
- Kolom nama peserta dan istilah penting untuk membantu model
- Transkrip bisa diedit lalu diunduh sebagai `.txt` bertimestamp
- Otomatis memakai GPU NVIDIA kalau ada, CPU kalau tidak

## Cara cepat mencoba

1. Pasang Python 3.10 atau lebih baru, lalu `pip install faster-whisper fastapi "uvicorn[standard]"`
2. Unduh `model_T3_small_ct2.zip` dari [Google Drive](https://drive.google.com/drive/folders/1pibsGfiLhYqbOopVgguHByosKV8fYMrL?usp=sharing), ekstrak sehingga ada folder `runs_openai_whisper/T3_small/ct2/` berisi `model.bin`
3. Jalankan server (lihat [Menjalankan aplikasi](#menjalankan-aplikasi)), buka http://localhost:8000, tekan **Mulai merekam**, lalu bicara

## Hasil utama

WER (Word Error Rate) = persentase kata yang salah; makin kecil makin baik.

WER (%) di FLEURS `id_id` test (684 kalimat), faster-whisper int8, beam 1:

| Model | Bersih | Noise 20 dB | Noise 10 dB | Noise 5 dB | Cepat 1,25x | Gema |
|---|---|---|---|---|---|---|
| B0: whisper-base asli | 37,84 | 41,33 | 55,68 | 71,69 | 41,38 | 51,48 |
| T1: base + LoRA r16 | 30,27 | 34,61 | 47,61 | 60,94 | 33,29 | 42,51 |
| T2: T1 + augmentasi | 30,57 | 33,93 | 44,83 | 58,18 | 32,61 | 41,00 |
| T3_small: small + LoRA r32 | 15,52 | - | 27,44 | - | 17,20 | 23,31 |

Kondisi noise, kecepatan, dan gema adalah simulasi dari audio bersih.

Latensi di aplikasi (CPU Intel Core i5-12400F, int8, beam 1, prompt off, rekaman naskah rapat diputar real-time, rata-rata 3 ulangan):

| Model | WER (%) | Waktu proses per update, median | Keterlambatan kata, median |
|---|---|---|---|
| T2 | 45,5 | 0,59 dtk | 3,42 dtk |
| T3_small | 23,4 | 1,99 dtk | 7,40 dtk |

Detail lengkap ada di folder `results/`, `results_openai_whisper/`, dan `bench_results/`.

User testing dengan 5 peserta (rekaman naskah rapat, model T3_small): WER gabungan 19,7% dan rata-rata kuesioner 4,1 dari 5.

## Model hasil training

File model tidak disimpan di repo karena ukurannya besar. Unduh dari Google Drive:
https://drive.google.com/drive/folders/1pibsGfiLhYqbOopVgguHByosKV8fYMrL?usp=sharing

- `model_T2_ct2.zip`: T2 (whisper-base + LoRA r16 + augmentasi)
- `model_T3_small_ct2.zip`: T3_small (whisper-small + LoRA r32), model utama aplikasi

Ekstrak zip, lalu taruh folder `ct2` di `runs/T2/ct2` dan `runs_openai_whisper/T3_small/ct2`.

## Menjalankan aplikasi

```
pip install faster-whisper fastapi "uvicorn[standard]"
cd app
python test_streaming.py
```

PowerShell (Windows):

```
$env:MODEL_PATH="..\runs_openai_whisper\T3_small\ct2"
uvicorn server:app --port 8000
```

Linux / Mac:

```
MODEL_PATH=../runs_openai_whisper/T3_small/ct2 uvicorn server:app --port 8000
```

Buka http://localhost:8000. Pakai `localhost`, bukan alamat IP, supaya browser mengizinkan mikrofon.

Pengaturan lewat environment variable (semua opsional):

| Variabel | Bawaan | Fungsi |
|---|---|---|
| `MODEL_PATH` | `base` | Folder model CTranslate2 atau nama model (tiny/base/small) |
| `DEVICE` | `auto` | `auto`, `cpu`, atau `cuda` |
| `BEAM` | 1 di CPU, 3 di GPU | Ukuran beam search |
| `PROMPT` | `on` | `off` untuk evaluasi (prompt berisi istilah rapat) |
| `CPU_THREADS` | 0 (bawaan) | Jumlah thread CPU |
| `MAX_BUFFER` | 15 | Detik audio maksimal sebelum kata dipaksa jadi pasti |
| `SAVE_AUDIO` | 0 | `1` = simpan rekaman sesi ke `app/rekaman_sesi/` (hanya dengan persetujuan peserta) |

## Reproduksi training dan evaluasi

```
pip install -r requirements.txt
python prepare_data.py --source fleurs --split train --out data
python prepare_data.py --source fleurs --split validation --out data
python prepare_data.py --source fleurs --split test --out data

# T1 dan T2 (whisper-base)
python train_lora.py --train data/fleurs_train.jsonl --dev data/fleurs_validation.jsonl --out runs/T1
python train_lora.py --train data/fleurs_train.jsonl --dev data/fleurs_validation.jsonl --out runs/T2 --augment

# T3_small (whisper-small)
python train_lora.py --train data/fleurs_train.jsonl --dev data/fleurs_validation.jsonl --out runs_openai_whisper/T3_small --model openai/whisper-small --lora_r 32 --epochs 4 --batch_size 4 --grad_accum 4

# konversi ke format faster-whisper
ct2-transformers-converter --model runs/T2/merged --output_dir runs/T2/ct2 --copy_files tokenizer.json preprocessor_config.json --quantization float16
# ganti runs/T2 dengan folder model lain, misalnya runs_openai_whisper/T3_small

# evaluasi (kondisi: clean, noise20, noise10, noise5, fast125, reverb)
python evaluate.py --model base --manifest data/fleurs_test.jsonl --name B0 --condition clean
python evaluate.py --model runs/T2/ct2 --manifest data/fleurs_test.jsonl --name T2 --condition noise10
```

Training dijalankan di Kaggle (GPU T4 x2): T1 sekitar 9,7 menit, T2 sekitar 10,5 menit, T3_small sekitar 45,3 menit.

## Benchmark latensi dan error analysis

```
# rekaman di rekaman_mentah/, naskah di naskah.txt
python siapkan_e4.py
python benchmark_streaming.py --manifest data/e4.jsonl --concat 1 --models runs/T2/ct2 runs_openai_whisper/T3_small/ct2 --beams 1 --prompts off default --repeats 3

# daftar kesalahan per kalimat
python ekstrak_error.py results/error_analysis_samples.csv T2
```

Hasil kategorisasi kesalahan: `results/error_analysis_T2_kategori.csv` dan `results/error_analysis_T3_small_kategori.csv`.

## Struktur folder

```
common.py, augment.py, prepare_data.py, train_lora.py, evaluate.py   training dan evaluasi
benchmark_streaming.py, siapkan_e4.py, ekstrak_error.py, naskah.txt  benchmark dan analisis
app/server.py           server FastAPI + WebSocket
app/streaming.py        logika streaming dan konfirmasi kata
app/test_streaming.py   tes otomatis dengan model palsu
app/static/index.html   halaman web
results/                hasil whisper-base (B0, T1, T2)
results_openai_whisper/ hasil whisper-small (T3_small)
bench_results/          hasil benchmark latensi
```

## Dataset dan lisensi

- Data latih dan uji: [FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau dkk., 2022), lisensi CC-BY-4.0. Audio tidak disertakan di repo; unduh sendiri dengan `prepare_data.py`.
- Rekaman user testing hanya diambil dengan persetujuan peserta dan tidak disimpan di repo.
- Kode proyek ini berlisensi MIT.

## Penggunaan AI

Sebagian kode dan draf laporan dibuat dengan bantuan Claude dan Gemini. Semua kode dijalankan dan diuji sendiri, dan semua angka berasal dari hasil eksekusi. Rincian ada di AI Usage Log di laporan.