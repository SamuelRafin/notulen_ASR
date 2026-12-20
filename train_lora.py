"""Fine-tune Whisper dengan LoRA (skenario T1, T2, T3_small) memakai data FLEURS id_id.

Contoh T1 (tanpa augmentasi):
  python train_lora.py --train data/fleurs_train.jsonl --dev data/fleurs_validation.jsonl --out runs/T1
Contoh T2 (dengan augmentasi):
  python train_lora.py --train data/fleurs_train.jsonl --dev data/fleurs_validation.jsonl --out runs/T2 --augment
"""
import argparse
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from augment import random_augment
from common import SAMPLE_RATE, load_manifest


class WhisperDataset(torch.utils.data.Dataset):
    """Audio dibaca dan diubah ke log-Mel saat dibutuhkan, jadi augmentasi berbeda di tiap epoch."""

    def __init__(self, rows, processor, augment):
        self.rows = rows
        self.processor = processor
        self.augment = augment
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        audio, _ = sf.read(row["audio"], dtype="float32")
        if self.augment:
            audio = random_augment(audio, self.rng)
        features = self.processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE).input_features[0]
        labels = self.processor.tokenizer(row["text"]).input_ids
        return {"input_features": features, "labels": labels}


@dataclass
class Collator:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, items):
        batch = self.processor.feature_extractor.pad(
            [{"input_features": x["input_features"]} for x in items], return_tensors="pt"
        )
        labels_batch = self.processor.tokenizer.pad(
            [{"input_ids": x["labels"]} for x in items], return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        # token awal ditambahkan sendiri oleh model, jadi buang kalau sudah ada
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="openai/whisper-base")
    parser.add_argument("--method", choices=["lora", "full"], default="lora")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=None, help="default: 5e-4 (lora) / 1e-5 (full)")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    lr = args.lr or (5e-4 if args.method == "lora" else 1e-5)
    os.makedirs(args.out, exist_ok=True)

    processor = WhisperProcessor.from_pretrained(args.model, language="indonesian", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    if args.method == "lora":
        config = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, target_modules=["q_proj", "v_proj"],
                            lora_dropout=0.05, bias="none")
        model = get_peft_model(model, config)
        model.print_trainable_parameters()

    train_ds = WhisperDataset(load_manifest(args.train), processor, augment=args.augment)
    dev_ds = WhisperDataset(load_manifest(args.dev), processor, augment=False) if args.dev else None

    training_args = Seq2SeqTrainingArguments(
        output_dir=os.path.join(args.out, "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=lr,
        num_train_epochs=args.epochs,
        warmup_steps=50,
        fp16=torch.cuda.is_available(),
        logging_steps=20,
        eval_strategy="epoch" if dev_ds else "no",
        save_strategy="no",
        remove_unused_columns=False,
        label_names=["labels"],
        report_to="none",
        seed=args.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
    )

    start = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - start

    # simpan kurva loss untuk grafik di laporan
    with open(os.path.join(args.out, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    with open(os.path.join(args.out, "run_info.json"), "w") as f:
        json.dump({"args": vars(args), "lr": lr, "train_seconds": train_seconds,
                   "n_train": len(train_ds)}, f, indent=2)

    if args.method == "lora":
        model = model.merge_and_unload()
    merged_dir = os.path.join(args.out, "merged")
    model.save_pretrained(merged_dir)
    processor.save_pretrained(merged_dir)
    print(f"Selesai dalam {train_seconds / 60:.1f} menit. Model tersimpan di {merged_dir}")


if __name__ == "__main__":
    main()
