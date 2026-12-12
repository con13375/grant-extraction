import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

# 1. Paths (same model dir as A/B)
MODEL_DIR = "/lhome/ific/d/dancon/LLModels/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
OUTPUT_DIR = "/lhome/ific/d/dancon/grant-extraction/runs/variant_c/lora-adapter"

# 2. Load the tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    revision=REVISION,
    dtype=torch.bfloat16,
    device_map="auto",
)

# 3. Load your prompt/completion data
dataset = load_dataset("json", data_files="data/sft/train.jsonl", split="train")

# 4. LoRA configuration (TRL recommends passing this directly to the trainer)
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    # Qwen2 target modules typically include attention projections:
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

# 5. Training arguments
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,  # LoRA typically needs a higher LR than full fine-tuning
    num_train_epochs=1,
    logging_steps=1,
    save_strategy="epoch",
    bf16=True,
    max_length=2048,
    loss_type="nll",
)

# 6. Create the trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    peft_config=peft_config,
)

# 7. Train and save the adapter
trainer.train()
trainer.save_model(OUTPUT_DIR)