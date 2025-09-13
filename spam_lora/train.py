import os
import json
from typing import Dict
from transformers import AutoTokenizer, DataCollatorWithPadding, TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from .config import load_config
from .data import load_dataset_from_config
from .model import create_model


def compute_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    acc = accuracy_score(labels, preds)
    
    # Use macro average for multi-class, binary for binary classification
    num_classes = len(set(labels))
    if num_classes == 2:
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
        try:
            # For binary classification, use class 1 probabilities
            import numpy as np
            probs = (logits - logits.max(axis=1, keepdims=True))
            probs = np.exp(probs) / np.exp(probs).sum(axis=1, keepdims=True)
            auroc = roc_auc_score(labels, probs[:, 1])
        except Exception:
            auroc = 0.0
    else:
        # Multi-class classification
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
        try:
            # For multi-class, use macro average of one-vs-rest AUROC
            import numpy as np
            probs = (logits - logits.max(axis=1, keepdims=True))
            probs = np.exp(probs) / np.exp(probs).sum(axis=1, keepdims=True)
            auroc = roc_auc_score(labels, probs, multi_class='ovr', average='macro')
        except Exception:
            auroc = 0.0
    
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1, "auroc": auroc}


def train_main(config_path: str):
    cfg = load_config(config_path)

    ds = load_dataset_from_config(cfg.dataset)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, use_fast=True)

    def preprocess(examples):
        return tokenizer(examples["text"], truncation=True, padding=False, max_length=128)

    ds_tokenized = ds.map(preprocess, batched=True, remove_columns=["text"])  # keep labels

    data_collator = DataCollatorWithPadding(tokenizer)

    model = create_model(
        model_name=cfg.model.name,
        num_labels=cfg.model.num_labels,
        enable_lora=cfg.lora.enabled,
        r=cfg.lora.r,
        alpha=cfg.lora.alpha,
        dropout=cfg.lora.dropout,
        target_modules=cfg.lora.target_modules,
    )

    os.makedirs(cfg.training.output_dir, exist_ok=True)

    args = TrainingArguments(
        output_dir=cfg.training.output_dir,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.training.per_device_eval_batch_size,
        num_train_epochs=cfg.training.num_train_epochs,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        warmup_ratio=cfg.training.warmup_ratio,
        logging_steps=cfg.training.logging_steps,
        eval_strategy=cfg.training.eval_strategy,
        save_strategy=cfg.training.save_strategy,
        load_best_model_at_end=cfg.training.load_best_model_at_end,
        metric_for_best_model=cfg.training.metric_for_best_model,
        greater_is_better=cfg.training.greater_is_better,
        report_to=["none"],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_tokenized["train"],
        eval_dataset=ds_tokenized["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()

    metrics_path = os.path.join(cfg.training.output_dir, "metrics")
    os.makedirs(metrics_path, exist_ok=True)
    with open(os.path.join(metrics_path, "eval_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    trainer.save_model(os.path.join(cfg.training.output_dir, "checkpoint-best"))
