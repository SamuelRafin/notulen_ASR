# Notulen real-time (Whisper + LoRA)

Urutan kerja:

1. `pip install -r requirements.txt` (butuh ffmpeg untuk membaca mp3 Common Voice)
2. Siapkan data: `python prepare_data.py ...` (contoh perintah ada di docstring file)
3. Baseline: `python evaluate.py --model base --manifest data/cv_test.jsonl --name B0 --condition clean`
4. Fine-tuning: `python train_lora.py --train data/cv_train.jsonl --dev data/cv_dev.jsonl --out runs/T1`
   (tambah `--augment` untuk T2)
5. Konversi hasil ke format faster-whisper:
   `ct2-transformers-converter --model runs/T1/merged --output_dir runs/T1/ct2 --copy_files tokenizer.json preprocessor_config.json --quantization float16`
6. Evaluasi model baru dengan `evaluate.py --model runs/T1/ct2 ...` di semua kondisi uji
7. Aplikasi: `cd app` lalu `MODEL_PATH=../runs/T1/ct2 uvicorn server:app --port 8000`, buka http://localhost:8000
   Log latensi tersimpan di `app/latency_log.csv`

Uji logika streaming tanpa model: `cd app && python test_streaming.py`
