import os
import zipfile
import io
import requests
import pandas as pd
from typing import Optional
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split


def load_sms_spam_from_url(url: str, val_ratio: float = 0.2, seed: int = 42) -> DatasetDict:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(resp.content))
    with z.open("SMSSpamCollection") as f:
        rows = [line.decode("utf-8").rstrip("\n").split("\t", 1) for line in f]
    df = pd.DataFrame(rows, columns=["label_raw", "text"])  # label_raw in {ham, spam}
    df["label"] = (df["label_raw"].str.lower() == "spam").astype(int)
    idx = range(len(df))
    train_idx, val_idx = train_test_split(list(idx), test_size=val_ratio, stratify=df["label"], random_state=seed)
    train_df = df.iloc[train_idx][["text", "label"]].reset_index(drop=True)
    val_df = df.iloc[val_idx][["text", "label"]].reset_index(drop=True)
    return DatasetDict({
        "train": Dataset.from_pandas(train_df, preserve_index=False),
        "validation": Dataset.from_pandas(val_df, preserve_index=False),
    })


def load_huggingface_dataset(dataset_name: str, text_column: str, label_column: str, val_ratio: float = 0.2, seed: int = 42, dataset_config: Optional[str] = None) -> DatasetDict:
    """Load and split a HuggingFace dataset"""
    # Load the dataset
    if dataset_config:
        dataset = load_dataset(dataset_name, dataset_config)
    else:
        dataset = load_dataset(dataset_name)
    
    # Use the train split if available, otherwise use the first available split
    if "train" in dataset:
        data = dataset["train"]
    else:
        data = list(dataset.values())[0]
    
    # Convert to pandas for easier manipulation
    df = data.to_pandas()
    
    # Ensure we have the required columns
    if text_column not in df.columns or label_column not in df.columns:
        raise ValueError(f"Required columns {text_column} or {label_column} not found in dataset")
    
    # Create stratified split
    idx = range(len(df))
    train_idx, val_idx = train_test_split(
        list(idx), 
        test_size=val_ratio, 
        stratify=df[label_column], 
        random_state=seed
    )
    
    train_df = df.iloc[train_idx][[text_column, label_column]].reset_index(drop=True)
    val_df = df.iloc[val_idx][[text_column, label_column]].reset_index(drop=True)
    
    return DatasetDict({
        "train": Dataset.from_pandas(train_df, preserve_index=False),
        "validation": Dataset.from_pandas(val_df, preserve_index=False),
    })


def load_dataset_from_config(config) -> DatasetDict:
    """Load dataset based on configuration"""
    if config.source == "url":
        return load_sms_spam_from_url(config.url, config.val_ratio, config.seed)
    elif config.source == "huggingface":
        return load_huggingface_dataset(
            config.dataset_name, 
            config.text_column, 
            config.label_column, 
            config.val_ratio, 
            config.seed,
            config.dataset_config
        )
    else:
        raise ValueError(f"Unsupported dataset source: {config.source}")
