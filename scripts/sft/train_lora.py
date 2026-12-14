#!/usr/bin/env python3
"""Train a LoRA adapter on the SFT prompt/completion pairs.

Usage:
    # rehearsal (32 pairs, output to runs/variant_c/lora-adapter)
    python scripts/sft/train_lora.py

    # augmented run (288 pairs, output to runs/variant_c_augmented/lora-adapter)
    python scripts/sft/train_lora.py \
        --train data/sft/train_augmented.jsonl \
        --out runs/variant_c_augmented/lora-adapter
"""
import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

MODEL_DIR = "/lhome/ific/d/dancon/LLModels/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=Path("data/sft/train.jsonl"),
                    help="prompt/completion JSONL (train.jsonl or train_augmented.jsonl)")
    ap.add_argument("--out", type=Path,
                    default=Path("runs/variant_c/lora-adapter"),
                    help="output directory for the adapter and run manifest")
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Load the tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        revision=REVISION,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    # 2. Load the prompt/completion data
    dataset = load_dataset("json", data_files=str(args.train), split="train")

    # 3. LoRA configuration (same as the rehearsal)
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    # 4. Training arguments
    # Note: loss_type is deliberately left at the default. The fused LM head
    # (and its Triton kernel) is mandatory in TRL >= 1.15; the cluster fix
    # for it is binutils + the conda env's bin on PATH in the job wrapper,
    # not a loss_type override.
    training_args = SFTConfig(
        output_dir=str(args.out),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=args.epochs,
        logging_steps=1,
        save_strategy="epoch",
        bf16=True,
        max_length=2048,
    )

    # 5. Create the trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
    )

    # 6. Train and save the adapter
    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0
    trainer.save_model(str(args.out))

    # 7. Write a run manifest next to the adapter
    manifest = {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "revision": REVISION,
        "train_file": str(args.train),
        "n_train": len(dataset),
        "epochs": args.epochs,
        "per_device_train_batch_size": training_args.per_device_train_batch_size,
        "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
        "learning_rate": training_args.learning_rate,
        "lora": {
            "r": peft_config.r,
            "lora_alpha": peft_config.lora_alpha,
            "lora_dropout": peft_config.lora_dropout,
            "target_modules": list(peft_config.target_modules),
        },
        "elapsed_seconds": elapsed,
        "out_dir": str(args.out),
    }
    (args.out / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()