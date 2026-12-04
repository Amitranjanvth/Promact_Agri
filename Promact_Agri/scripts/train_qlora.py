import json
import time
import torch
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUTPUT_DIR = Path("models/agri-slm-qwen2.5-1.5b-qlora")
RESULTS_DIR = Path("results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_chat(example, tokenizer):
    messages = [
        {"role": "system", "content": example["system"]},
        {"role": "user", "content": example["user"]},
        {"role": "assistant", "content": example["assistant"]},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}


def main():
    print(f"Loading tokenizer & 4-bit quantized base model: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    for name, param in model.named_parameters():
        if param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float16)
    model.print_trainable_parameters()

    train_raw = load_jsonl("data/train.jsonl")
    val_raw = load_jsonl("data/val.jsonl")

    train_ds = Dataset.from_list([format_chat(x, tokenizer) for x in train_raw])
    val_ds = Dataset.from_list([format_chat(x, tokenizer) for x in val_raw])

    sft_config = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=4,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=6,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        fp16=False,
        bf16=False,
        max_length=512,
        dataset_text_field="text",
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start_time = time.time()
    train_result = trainer.train()
    elapsed = round(time.time() - start_time, 2)

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    trainer.model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    log_summary = {
        "base_model": BASE_MODEL,
        "quantization": "4-bit NF4 (double quant)",
        "lora_r": 16,
        "lora_alpha": 32,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": 4,
        "train_loss": round(float(train_result.training_loss), 4),
        "training_time_sec": elapsed,
        "peak_gpu_vram_gb": peak_vram_gb,
        "log_history": trainer.state.log_history,
    }
    with open(RESULTS_DIR / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(log_summary, f, indent=2)

    print("\n--- TRAINING COMPLETE ---")
    print(f"Final Train Loss: {log_summary['train_loss']} | Peak VRAM: {peak_vram_gb} GB | Time: {elapsed}s")


if __name__ == "__main__":
    main()