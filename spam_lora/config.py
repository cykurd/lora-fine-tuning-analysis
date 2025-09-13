from dataclasses import dataclass
from typing import List, Optional
import yaml


@dataclass
class DatasetConfig:
    name: str
    source: str
    url: Optional[str] = None
    dataset_name: Optional[str] = None
    dataset_config: Optional[str] = None
    text_column: str = "text"
    label_column: str = "label"
    val_ratio: float = 0.2
    seed: int = 42


@dataclass
class ModelConfig:
    name: str
    num_labels: int


@dataclass
class LoRAConfig:
    enabled: bool
    r: int
    alpha: int
    dropout: float
    target_modules: List[str]


@dataclass
class TrainingConfig:
    output_dir: str
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    num_train_epochs: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    logging_steps: int
    eval_strategy: str
    save_strategy: str
    load_best_model_at_end: bool
    metric_for_best_model: str
    greater_is_better: bool


@dataclass
class AppConfig:
    dataset: DatasetConfig
    model: ModelConfig
    lora: LoRAConfig
    training: TrainingConfig


def load_config(path: str) -> AppConfig:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    
    # Ensure numeric types are properly converted
    training_config = raw["training"].copy()
    training_config["learning_rate"] = float(training_config["learning_rate"])
    training_config["weight_decay"] = float(training_config["weight_decay"])
    training_config["warmup_ratio"] = float(training_config["warmup_ratio"])
    
    return AppConfig(
        dataset=DatasetConfig(**raw["dataset"]),
        model=ModelConfig(**raw["model"]),
        lora=LoRAConfig(**raw["lora"]),
        training=TrainingConfig(**training_config),
    )
