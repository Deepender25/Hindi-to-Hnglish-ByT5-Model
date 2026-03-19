"""
train_model.py
==============
Fine-tunes Google's ByT5-Small model on the Hindi → Hinglish transliteration dataset.
Optimized for CPU training on i5-12500H with 16GB RAM.

Usage:
    Full training:  python train_model.py
    Quick test run: python train_model.py --test-run
"""

import os
import sys
import argparse
import torch
import numpy as np
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)


# ─── Configuration ───────────────────────────────────────────────────────────

MODEL_NAME = "google/byt5-small"

# Training hyperparameters optimized for RTX 3050 (4GB VRAM)
FULL_TRAIN_CONFIG = {
    "num_train_epochs": 12,
    "per_device_train_batch_size": 1,  # Reduced heavily for 4GB VRAM
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 32, # Effective batch = 1 * 32 = 32
    "learning_rate": 2e-4,  # Lower LR since we are continuing training
    "warmup_steps": 100,
    "weight_decay": 0.01,
    "logging_steps": 10,
    "eval_steps": 50,  # Evaluate and save often
    "save_steps": 50,  # Ensure we save checkpoints so user can stop anytime
    "eval_strategy": "steps",
    "save_strategy": "steps",
    "save_total_limit": 3,
    "load_best_model_at_end": True,
    "metric_for_best_model": "eval_loss",
    "greater_is_better": False,
    "fp16": False,  # DISABLED: T5/ByT5 models notoriously produce NaN loss with FP16
    "dataloader_num_workers": 0,  # CRITICAL: Keep 0 on Windows GPU to prevent CUDA IPC multiprocessing crashes
    "max_grad_norm": 1.0,
}

# Quick test config (2 epochs)
TEST_RUN_CONFIG = {
    "num_train_epochs": 2,
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 2,
    "learning_rate": 3e-4,
    "warmup_steps": 10,
    "weight_decay": 0.01,
    "logging_steps": 10,
    "eval_steps": 50,
    "save_steps": 50,
    "eval_strategy": "steps",
    "save_strategy": "steps",
    "save_total_limit": 1,
    "load_best_model_at_end": True,
    "metric_for_best_model": "eval_loss",
    "greater_is_better": False,
    "fp16": False,  # DISABLED: T5/ByT5 models notoriously produce NaN loss with FP16
    "dataloader_num_workers": 0,
    "max_grad_norm": 1.0,
}

# Maximum sequence lengths
MAX_INPUT_LENGTH = 1024
MAX_TARGET_LENGTH = 1024


# ─── Tokenization ────────────────────────────────────────────────────────────

def tokenize_function(examples, tokenizer):
    """Tokenize inputs and targets for ByT5."""
    model_inputs = tokenizer(
        examples["input_text"],
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding=False,
    )
    
    # Tokenize targets
    labels = tokenizer(
        examples["target_text"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding=False,
    )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


# ─── Main Training ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train Hindi→Hinglish ByT5 model")
    parser.add_argument("--test-run", action="store_true",
                        help="Quick test run with 2 epochs on small subset")
    args = parser.parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "processed_data")
    output_dir = os.path.join(script_dir, "model_output")
    
    is_test_run = args.test_run
    config = TEST_RUN_CONFIG if is_test_run else FULL_TRAIN_CONFIG
    
    print("=" * 60)
    print("  Hindi → Hinglish ByT5 Fine-Tuning")
    print(f"  Mode: {'TEST RUN' if is_test_run else 'FULL TRAINING'}")
    print(f"  Device: GPU (Mixed Precision Enabled)")
    print("=" * 60)
    
    # ── Step 1: Load processed data ──────────────────────────────────────
    print("\n[1/4] Loading processed dataset...")
    if not os.path.exists(data_dir):
        print(f"ERROR: Processed data not found at {data_dir}")
        print("Please run preprocess_data.py first!")
        sys.exit(1)
    
    dataset = load_from_disk(data_dir)
    print(f"  Train: {len(dataset['train'])} examples")
    print(f"  Validation: {len(dataset['validation'])} examples")
    print(f"  Test: {len(dataset['test'])} examples")
    
    if is_test_run:
        dataset["train"] = dataset["train"].select(range(min(200, len(dataset["train"]))))
        dataset["validation"] = dataset["validation"].select(range(min(50, len(dataset["validation"]))))
        print(f"\n  [TEST RUN] Using subset: {len(dataset['train'])} train, {len(dataset['validation'])} val")
    
    # ── Step 2: Load model and tokenizer ─────────────────────────────────
    print(f"\n[2/4] Loading pre-trained model")
    
    # LOAD FROM THE PARENT DIRECTORY'S hindi_hinglish_model TO CONTINUE TRAINING
    base_model_path = os.path.join(script_dir, "hindi_hinglish_model")
    
    if not os.path.exists(base_model_path):
        print("Model not found in hindi_hinglish_model. Falling back to Google's byt5.")
        base_model_path = "google/byt5-small"
        
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model_path)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # ── Step 3: Tokenize dataset ─────────────────────────────────────────
    print("\n[3/4] Tokenizing dataset...")
    
    tokenized_dataset = dataset.map(
        lambda examples: tokenize_function(examples, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing",
    )
    
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        max_length=MAX_INPUT_LENGTH,
        label_pad_token_id=-100,
    )
    
    # ── Step 4: Training ─────────────────────────────────────────────────
    print(f"\n[4/4] Starting training...")
    print(f"  Epochs: {config['num_train_epochs']}")
    print(f"  Batch size: {config['per_device_train_batch_size']}")
    print(f"  Gradient accumulation: {config['gradient_accumulation_steps']}")
    print(f"  Effective batch size: {config['per_device_train_batch_size'] * config['gradient_accumulation_steps']}")
    print(f"  Learning rate: {config['learning_rate']}")
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        predict_with_generate=False,
        report_to="none",
        num_train_epochs=config["num_train_epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_eval_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        warmup_steps=config["warmup_steps"],
        weight_decay=config["weight_decay"],
        logging_steps=config["logging_steps"],
        eval_steps=config["eval_steps"],
        save_steps=config["save_steps"],
        eval_strategy=config["eval_strategy"],
        save_strategy=config["save_strategy"],
        save_total_limit=config["save_total_limit"],
        load_best_model_at_end=config["load_best_model_at_end"],
        metric_for_best_model=config["metric_for_best_model"],
        greater_is_better=config["greater_is_better"],
        fp16=config["fp16"], # Enables GPU mixed precision
        dataloader_num_workers=config["dataloader_num_workers"],
        max_grad_norm=config["max_grad_norm"],
    )
    
    callbacks = [EarlyStoppingCallback(early_stopping_patience=5)]
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        data_collator=data_collator,
        callbacks=callbacks,
    )
    
    print("\n  Training started on GPU! Keep an eye on VRAM usage...")
    print("  Progress will be logged below:\n")
    
    # Detect if we should resume from a checkpoint inside model_output (from a stopped run)
    resume_checkpoint = None
    if os.path.exists(output_dir) and len(os.listdir(output_dir)) > 0:
        checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
        if checkpoints:
            latest_checkpoint = max(checkpoints, key=lambda x: int(x.split("-")[1]))
            resume_checkpoint = os.path.join(output_dir, latest_checkpoint)
            print(f"  --> FOUND EXISTING CHECKPOINT: Resuming training from {resume_checkpoint}")
    
    # Train
    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)

    
    # ── Save final model ─────────────────────────────────────────────────
    final_model_dir = os.path.join(script_dir, "hindi_hinglish_model")
    print(f"\n  Saving final model to: {final_model_dir}")
    trainer.save_model(final_model_dir)
    tokenizer.save_pretrained(final_model_dir)
    
    # ── Print results ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    print(f"  Training loss: {train_result.training_loss:.4f}")
    print(f"  Total steps: {train_result.global_step}")
    print(f"  Model saved to: {final_model_dir}")
    
    # Quick evaluation on test set
    print("\n  Running evaluation on test set...")
    eval_results = trainer.evaluate(tokenized_dataset["test"])
    print(f"  Test loss: {eval_results['eval_loss']:.4f}")
    
    print("\n  You can now use inference.py to transliterate Hindi → Hinglish!")
    print(f"  Run: python inference.py")


if __name__ == "__main__":
    main()
