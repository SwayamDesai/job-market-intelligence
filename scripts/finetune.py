"""
QLoRA finetuning of google/gemma-2b-it on job signal extraction.

Key design decisions:
- 4-bit quantization via BitsAndBytes: reduces GPU memory from ~16GB to ~5GB
- LoRA adapters on attention projections only: we don't need to update FFN weights
  for a structured extraction task — attention patterns matter most
- Aggressive checkpointing (every 50 steps): Colab sessions die randomly
- Gradient accumulation × 8 simulates batch_size=32 with only 4 samples in memory
- Cosine LR scheduler: prevents late-stage overfitting on small datasets
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import get_settings, setup_logging

logger = setup_logging("finetune")
settings = get_settings()

# Lazy imports — heavy ML libs, only pulled in when this script runs
def _run_finetuning() -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

    # ── Config ────────────────────────────────────────────────────────────────

    BASE_MODEL = "google/gemma-2b-it"
    MAX_SEQ_LEN = 1024
    OUTPUT_DIR = str(settings.checkpoint_path)
    FINAL_DIR = str(settings.finetuned_model_path)
    DATASET_DIR = settings.dataset_path

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,   # nested quantization saves ~0.4 bits/param
        bnb_4bit_quant_type="nf4",        # NF4 is optimal for normally-distributed weights
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,   # effective batch = 4 × 8 = 32
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_grad_norm=1.0,               # gradient clipping prevents instability
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=50,                   # aggressive saves for Colab compatibility
        save_total_limit=3,             # keep last 3 checkpoints to save disk
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=False,
        bf16=True,                       # BF16 is more numerically stable than FP16
        dataloader_num_workers=2,
        report_to="none",                # disable wandb/tensorboard by default
        optim="paged_adamw_32bit",       # paged optimizer avoids OOM on adapter params
    )

    # ── Load tokenizer ────────────────────────────────────────────────────────

    logger.info("Loading tokenizer", extra={"model": BASE_MODEL})
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # required for causal LM training

    # ── Load model in 4-bit ───────────────────────────────────────────────────

    logger.info("Loading base model in 4-bit")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",  # flash_attention_2 requires specific CUDA versions
    )

    # Required before applying LoRA to a quantized model
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    logger.info(
        "LoRA applied",
        extra={
            "trainable_params": trainable,
            "total_params": total,
            "trainable_pct": f"{trainable / total * 100:.2f}%",
        },
    )

    # ── Dataset formatting ────────────────────────────────────────────────────

    def _format_prompt(example: dict) -> dict:
        """
        Gemma-2b-it uses a specific chat template.
        We format as: <bos><start_of_turn>user\n{instruction}\n\n{input}<end_of_turn>\n<start_of_turn>model\n{output}<end_of_turn>
        """
        user_content = f"{example['instruction']}\n\n{example['input']}"
        text = (
            f"<bos><start_of_turn>user\n{user_content}<end_of_turn>\n"
            f"<start_of_turn>model\n{example['output']}<end_of_turn>"
        )
        return {"text": text}

    train_data = load_dataset("json", data_files=str(DATASET_DIR / "train.jsonl"), split="train")
    val_data = load_dataset("json", data_files=str(DATASET_DIR / "val.jsonl"), split="train")

    train_data = train_data.map(_format_prompt, remove_columns=train_data.column_names)
    val_data = val_data.map(_format_prompt, remove_columns=val_data.column_names)

    logger.info(
        "Datasets ready",
        extra={"train_size": len(train_data), "val_size": len(val_data)},
    )

    # ── Train ─────────────────────────────────────────────────────────────────

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        tokenizer=tokenizer,
        max_seq_length=MAX_SEQ_LEN,
        dataset_text_field="text",
        packing=False,  # packing can improve throughput but hurts extraction tasks
    )

    logger.info("Starting training")
    trainer.train()
    logger.info("Training complete")

    # ── Merge LoRA weights and save ───────────────────────────────────────────
    # After merging, the model is a standard HuggingFace model that vLLM can load.
    logger.info("Merging LoRA weights into base model")
    from peft import PeftModel
    merged = model.merge_and_unload()

    merged.save_pretrained(FINAL_DIR)
    tokenizer.save_pretrained(FINAL_DIR)
    logger.info("Merged model saved", extra={"path": FINAL_DIR})

    # ── Evaluate on test set ──────────────────────────────────────────────────
    _evaluate_on_test(merged, tokenizer, DATASET_DIR, MAX_SEQ_LEN)


def _evaluate_on_test(model: object, tokenizer: object, dataset_dir: Path, max_len: int) -> None:
    """
    Run inference on the test split and compute F1 per field.
    Saves results to evaluation/finetune_results.json.
    """
    import torch
    from sklearn.metrics import f1_score

    logger.info("Evaluating on test set")
    test_path = dataset_dir / "test.jsonl"
    if not test_path.exists():
        logger.warning("No test split found")
        return

    examples = [json.loads(l) for l in test_path.read_text().splitlines() if l.strip()]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    predictions = []
    targets = []

    for ex in examples[:200]:  # evaluate first 200 for speed
        prompt = (
            f"<bos><start_of_turn>user\n{ex['instruction']}\n\n{ex['input']}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_len).to(device)  # type: ignore[operator]

        with torch.no_grad():
            output_ids = model.generate(  # type: ignore[union-attr]
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,  # type: ignore[union-attr]
            )

        generated = tokenizer.decode(  # type: ignore[union-attr]
            output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        try:
            pred = json.loads(generated.strip())
        except json.JSONDecodeError:
            pred = {}

        try:
            target = json.loads(ex["output"])
        except json.JSONDecodeError:
            target = {}

        predictions.append(pred)
        targets.append(target)

    # Compute per-field metrics
    def _tech_f1(preds: list, tgts: list) -> float:
        scores = []
        for p, t in zip(preds, tgts):
            pred_set = set(p.get("tech_stack", []))
            tgt_set = set(t.get("tech_stack", []))
            if not tgt_set:
                continue
            tp = len(pred_set & tgt_set)
            precision = tp / len(pred_set) if pred_set else 0
            recall = tp / len(tgt_set) if tgt_set else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            scores.append(f1)
        return sum(scores) / len(scores) if scores else 0.0

    def _accuracy(preds: list, tgts: list, field: str) -> float:
        correct = sum(1 for p, t in zip(preds, tgts) if p.get(field) == t.get(field))
        return correct / len(preds) if preds else 0.0

    results = {
        "tech_stack_f1": round(_tech_f1(predictions, targets), 4),
        "seniority_accuracy": round(_accuracy(predictions, targets, "seniority"), 4),
        "remote_type_accuracy": round(_accuracy(predictions, targets, "remote_type"), 4),
        "n_evaluated": len(predictions),
    }

    eval_path = settings.evaluation_path / "finetune_results.json"
    eval_path.write_text(json.dumps(results, indent=2))

    print("\n" + "="*50)
    print("Finetuning Evaluation Results")
    print("="*50)
    for k, v in results.items():
        print(f"  {k}: {v}")

    logger.info("Evaluation complete", extra=results)


if __name__ == "__main__":
    _run_finetuning()
