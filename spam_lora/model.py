from typing import Optional, List
from transformers import AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType


def create_model(model_name: str, num_labels: int, enable_lora: bool, r: int, alpha: int, dropout: float, target_modules: Optional[List[str]] = None):
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    if enable_lora:
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=r,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules or ["query", "value", "key", "output.dense"],
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
    return model
