import os
import json
from typing import Dict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainingArguments
from .config import load_config
from .data import load_dataset_from_config
from .model import create_model
from .train import compute_metrics


def eval_main(config_path: str, checkpoint_path: str):
    cfg = load_config(config_path)

    ds = load_dataset_from_config(cfg.dataset)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, use_fast=True)

    def preprocess(examples):
        return tokenizer(examples["text"], truncation=True, padding=False, max_length=128)

    ds_tokenized = ds.map(preprocess, batched=True, remove_columns=["text"])  # keep labels

    data_collator = DataCollatorWithPadding(tokenizer)

    # Load base model first
    base_model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model.name, num_labels=cfg.model.num_labels
    )
    
    # Load LoRA weights if enabled
    if cfg.lora.enabled:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base_model, checkpoint_path)
    else:
        model = base_model.from_pretrained(checkpoint_path)

    args = TrainingArguments(
        output_dir=os.path.join(cfg.training.output_dir, "eval"),
        per_device_eval_batch_size=cfg.training.per_device_eval_batch_size,
        report_to=["none"],
    )

    trainer = Trainer(
        model=model,
        args=args,
        eval_dataset=ds_tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    metrics = trainer.evaluate()
    metrics_path = os.path.join(cfg.training.output_dir, "metrics")
    os.makedirs(metrics_path, exist_ok=True)
    with open(os.path.join(metrics_path, "eval_from_checkpoint.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(metrics)
