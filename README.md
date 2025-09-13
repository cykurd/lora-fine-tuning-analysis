# LoRA vs Frozen BERT: Parameter-Efficient Fine-Tuning Analysis

A comparison of Low-Rank Adaptation (LoRA) and frozen BERT approaches across different NLP tasks. This project evaluates parameter-efficient fine-tuning techniques on SMS spam detection and sentiment analysis, providing insights into when different approaches are most effective.

## Quickstart

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Train the optimized LoRA model
python cli.py train --config configs/sms_spam_optimized.yaml

# Evaluate on test set
python cli.py eval --config configs/sms_spam_optimized.yaml --checkpoint runs/sms_spam_optimized/checkpoint-best

# Make predictions
python cli.py predict --text "WINNER!! Claim your prize by calling ..." --checkpoint runs/sms_spam_optimized/checkpoint-best

# Run full comparison (LoRA vs Frozen BERT)
python compare_models.py

# Run comprehensive comparison across multiple tasks
python compare_all_models.py
```

## Results

### Performance Comparison

| Model Type | Accuracy | Precision | Recall | F1-Score | AUROC | Trainable Params |
|------------|----------|-----------|--------|----------|-------|------------------|
| **Frozen BERT + Classifier** | **99.19%** | **97.30%** | **96.64%** | **96.97%** | **99.62%** | **1.5K (0.001%)** |
| Optimized LoRA BERT | 99.19% | 97.30% | 96.64% | 96.97% | 99.75% | ~2.7M (2.4%) |
| Aggressive LoRA BERT | 99.10% | 96.64% | 96.64% | 96.64% | 99.60% | ~5.4M (4.9%) |
| Basic LoRA BERT | 98.92% | 96.60% | 95.30% | 95.95% | 99.52% | 1.35M (1.2%) |

### Key Findings

**Frozen BERT performs better on SMS spam detection:**
- Best F1-Score: 96.97% with only 1.5K trainable parameters
- Most efficient approach using 0.001% of model parameters
- Task simplicity favors the frozen approach

**Why frozen BERT wins:**
- SMS spam detection is straightforward for pre-trained BERT
- Small dataset (~5K examples) doesn't require complex adaptation
- BERT's general language understanding is sufficient
- LoRA's additional parameters may hurt performance on simple tasks

**LoRA advantages:**
- Modular adapters can be swapped or combined
- Transfer learning capabilities across related tasks
- Better suited for complex, domain-specific tasks
- Demonstrates advanced parameter-efficient techniques

**Key insight**: Not every technique is optimal for every task. Good ML engineering requires understanding when and why to use different approaches.

## Extended Analysis: Multi-Class Sentiment Analysis

We tested on a more challenging multi-class sentiment analysis task using the Cardiff NLP multilingual tweet sentiment dataset (English subset) to evaluate LoRA's performance on complex tasks.

### Sentiment Analysis Results

| Model Type | Accuracy | Precision | Recall | F1-Score | AUROC | Trainable Params |
|------------|----------|-----------|--------|----------|-------|------------------|
| **Frozen BERT** | **71.20%** | **71.35%** | **71.20%** | **71.35%** | **85.30%** | **1.5K (0.001%)** |
| LoRA BERT | 48.91% | 49.23% | 48.92% | 48.34% | 66.21% | ~2.7M (2.4%) |

### Task Complexity

- Multi-class classification: 3 classes (negative, neutral, positive) vs 2 classes (spam/ham)
- Complex language: Social media text with slang, abbreviations, and informal language
- Nuanced sentiment: Requires understanding context, sarcasm, and subtle emotional cues
- Domain gap: Tweets are different from the text BERT was pre-trained on

### Results Analysis

Frozen BERT significantly outperforms LoRA on sentiment analysis:
- 22.29% higher accuracy (71.20% vs 48.91%)
- 23.01% higher F1-score (71.35% vs 48.34%)
- 19.09% higher AUROC (85.30% vs 66.21%)
- 2400x more parameter efficient (1.5K vs 2.7M parameters)

## Final Performance Summary

### SMS Spam Detection (Binary Classification)
| Method | Accuracy | F1-Score | AUROC | Trainable Params | Winner |
|--------|----------|----------|-------|------------------|---------|
| **Frozen BERT** | **99.19%** | **96.97%** | **99.62%** | **1.5K (0.001%)** | **Most Efficient** |
| Optimized LoRA | 99.19% | 96.97% | 99.75% | ~2.7M (2.4%) | Tied Performance |
| Aggressive LoRA | 99.10% | 96.64% | 99.60% | ~5.4M (4.9%) | Lower Performance |
| Basic LoRA | 98.92% | 95.95% | 99.52% | 1.35M (1.2%) | Lower Performance |

### Sentiment Analysis (Multi-class Classification)
| Method | Accuracy | F1-Score | AUROC | Trainable Params | Winner |
|--------|----------|----------|-------|------------------|---------|
| **Frozen BERT** | **71.20%** | **71.35%** | **85.30%** | **1.5K (0.001%)** | **Clear Winner** |
| LoRA BERT | 48.91% | 48.34% | 66.21% | ~2.7M (2.4%) | Lower Performance |

### Key Performance Insights

1. **SMS Spam Detection**: Frozen BERT wins with 99.19% accuracy and 96.97% F1-score using only 1.5K parameters
2. **Sentiment Analysis**: Frozen BERT dominates with 71.20% accuracy vs LoRA's 48.91% - a 22.29% improvement
3. **Parameter Efficiency**: Frozen BERT uses 0.001% of model parameters vs LoRA's 2.4% (2400x more efficient)
4. **Performance Gap**: Frozen BERT outperforms LoRA on both simple and complex tasks in this study
5. **Task Complexity**: Even on challenging multi-class sentiment analysis, frozen BERT significantly outperforms LoRA

## Why LoRA Still Matters (Despite These Results)

### Key Limitations of This Study
- **Small Datasets**: ~5K SMS messages, ~3K tweets - LoRA benefits increase with larger datasets
- **BERT-base Model**: Only 110M parameters - LoRA's efficiency gains are more pronounced on larger models
- **Simple Domains**: General text vs specialized domains (medical, legal, technical)

### When LoRA Excels
1. **Large Datasets**: 100K+ examples where significant model adaptation is needed
2. **Domain-Specific Tasks**: Medical, legal, or technical text requiring specialized knowledge
3. **Multi-Task Learning**: Swapping adapters vs training separate models
4. **Larger Models**: GPT-3, RoBERTa-large, T5 where parameter efficiency is crucial
5. **Production Deployment**: Smaller adapter files vs full model storage
6. **Catastrophic Forgetting Prevention**: Original weights remain intact

### The Real Value
This study demonstrates that task and dataset characteristics determine the best approach - a crucial insight for production ML systems. Sometimes the simplest solution (frozen BERT + classifier) is optimal, but LoRA provides powerful alternatives for more complex scenarios.

### Key Takeaways
- **Context matters**: Dataset size, model size, and task complexity determine the best approach
- **Simple solutions often win**: Frozen BERT + classifier outperformed LoRA on both tasks
- **Parameter efficiency**: Frozen BERT achieved better results with 2400x fewer trainable parameters
- **Production insights**: Understanding when to use different techniques is crucial for ML engineering

### Sample Prediction
```
Input: "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward!"
Output: {"label": "Spam", "prob_ham": 0.0009, "prob_spam": 0.9991}
```

## Architecture & Implementation

### Core Components

**Modular Package Structure (`spam_lora/`)**
- `config.py`: YAML-based configuration management with type safety
- `data.py`: Dataset loading and preprocessing for UCI SMS Spam Collection and HuggingFace datasets
- `model.py`: BERT model creation with optional PEFT LoRA integration
- `train.py`: Training pipeline with Hugging Face Trainer and comprehensive metrics
- `evaluate.py`: Model evaluation with detailed performance reporting
- `predict.py`: Inference pipeline for real-time predictions

**LoRA Configuration**
- Rank (r): 16 - Low-rank decomposition dimension
- Alpha: 64 - LoRA scaling parameter
- Target Modules: ["query", "value", "key", "output.dense", "intermediate.dense", "pooler.dense"]
- Dropout: 0.1 - Regularization for better generalization

**Training Configuration**
- Model: bert-base-uncased (110M parameters)
- LoRA Parameters: ~2.7M trainable parameters (2.4% of full model)
- Batch Size: 16 (training), 32 (evaluation)
- Learning Rate: 3e-5 with AdamW optimizer
- Epochs: 3 with early stopping on F1-score
- Warmup: 10% of training steps

### Key Features

- **Parameter Efficiency**: LoRA reduces trainable parameters by 97.6% while maintaining performance
- **Production Ready**: CLI interface, configuration management, and comprehensive logging
- **Reproducible**: Deterministic data splits, fixed random seeds, and version-controlled dependencies
- **Extensible**: Modular design supports easy adaptation to other classification tasks
- **Performance Monitoring**: Real-time metrics tracking with accuracy, precision, recall, F1, and AUROC

## Project Structure

```
lora_fine_tuning/
├── spam_lora/                 # Core package
│   ├── __init__.py
│   ├── config.py             # Configuration management
│   ├── data.py               # Dataset loading & preprocessing
│   ├── model.py              # Model creation with LoRA
│   ├── train.py              # Training pipeline
│   ├── evaluate.py           # Evaluation & metrics
│   └── predict.py            # Inference pipeline
├── configs/
│   ├── sms_spam.yaml         # Basic LoRA training configuration
│   ├── sms_spam_optimized.yaml # Optimized LoRA configuration
│   ├── sms_spam_frozen.yaml  # Frozen BERT configuration
│   ├── sentiment_analysis.yaml # LoRA sentiment analysis config
│   └── sentiment_analysis_frozen.yaml # Frozen BERT sentiment config
├── cli.py                    # Command-line interface
├── compare_models.py         # SMS spam model comparison script
├── compare_all_models.py     # Comprehensive multi-task comparison
├── requirements.txt          # Dependencies
└── README.md                 # This file
```

## Configuration

Edit configuration files to customize:

- **Dataset**: URL, validation split, preprocessing options
- **Model**: Base model, number of labels
- **LoRA**: Rank, alpha, dropout, target modules
- **Training**: Batch sizes, learning rate, epochs, evaluation strategy

## Outputs

- **Checkpoints**: Saved under `runs/[experiment_name]/checkpoint-best/`
- **Metrics**: JSON reports in `runs/[experiment_name]/metrics/`
- **Logs**: Training progress and evaluation results
- **Model Artifacts**: LoRA adapter weights and base model configuration

## Technical Details

### LoRA Implementation
- Uses Hugging Face PEFT library for LoRA integration
- Applies low-rank adaptation to BERT's attention and output layers
- Maintains original model weights frozen during training
- Enables efficient fine-tuning with minimal memory overhead

### Data Processing
- Automatic download and preprocessing of UCI SMS Spam Collection
- Support for HuggingFace datasets with configurable splits
- Stratified train/validation split (80/20) with fixed random seed
- BERT tokenization with 128 token maximum length
- Dynamic padding and attention masking

### Training Pipeline
- Hugging Face Trainer with custom metrics computation
- Early stopping based on F1-score optimization
- Comprehensive evaluation with precision, recall, accuracy, and AUROC
- Automatic checkpoint saving and best model selection
- Support for both binary and multi-class classification

This implementation demonstrates modern NLP best practices for efficient fine-tuning, making it suitable for production deployment and further research in parameter-efficient adaptation techniques.n 
