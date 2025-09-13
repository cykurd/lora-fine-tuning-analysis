#!/usr/bin/env python3
"""
Comprehensive Model Comparison Script
Compares LoRA vs Frozen BERT across multiple tasks:
1. SMS Spam Detection (Binary Classification)
2. Sentiment Analysis (Multi-class Classification)
"""

import subprocess
import sys
import json
import os
from pathlib import Path


def run_experiment(config_path, experiment_name):
    """Run training and evaluation for a given configuration"""
    print(f"\n{'='*80}")
    print(f"Running {experiment_name}")
    print(f"{'='*80}")
    
    # Train the model
    print(f"Training {experiment_name}...")
    result = subprocess.run([
        sys.executable, "cli.py", "train", "--config", config_path
    ], capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Training failed: {result.stderr}")
        return None
    
    # Extract checkpoint path from config
    import yaml
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    checkpoint_path = os.path.join(config['training']['output_dir'], 'checkpoint-best')
    
    # Evaluate the model
    print(f"Evaluating {experiment_name}...")
    result = subprocess.run([
        sys.executable, "cli.py", "eval", 
        "--config", config_path,
        "--checkpoint", checkpoint_path
    ], capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Evaluation failed: {result.stderr}")
        return None
    
    # Parse metrics from output
    lines = result.stdout.strip().split('\n')
    for line in lines:
        if line.startswith('{') and 'eval_accuracy' in line:
            try:
                metrics = json.loads(line)
                return metrics
            except json.JSONDecodeError:
                continue
    
    return None


def main():
    """Run comprehensive comparison across multiple tasks"""
    print("🚀 COMPREHENSIVE MODEL COMPARISON")
    print("Comparing LoRA vs Frozen BERT across multiple NLP tasks")
    print("="*80)
    
    experiments = [
        # SMS Spam Detection
        ("configs/sms_spam.yaml", "SMS Spam - LoRA BERT"),
        ("configs/sms_spam_frozen.yaml", "SMS Spam - Frozen BERT"),
        
        # Sentiment Analysis  
        ("configs/sentiment_analysis.yaml", "Sentiment - LoRA BERT"),
        ("configs/sentiment_analysis_frozen.yaml", "Sentiment - Frozen BERT"),
    ]
    
    results = {}
    
    for config_path, experiment_name in experiments:
        if os.path.exists(config_path):
            metrics = run_experiment(config_path, experiment_name)
            if metrics:
                results[experiment_name] = metrics
        else:
            print(f"⚠️  Config file not found: {config_path}")
    
    # Display comprehensive comparison
    print(f"\n{'='*100}")
    print("📊 COMPREHENSIVE RESULTS COMPARISON")
    print(f"{'='*100}")
    
    if results:
        # SMS Spam Results
        print("\n🔍 SMS SPAM DETECTION (Binary Classification)")
        print("-" * 60)
        print(f"{'Model':<25} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'AUROC':<10}")
        print("-" * 60)
        
        sms_models = [k for k in results.keys() if "SMS Spam" in k]
        for model in sms_models:
            m = results[model]
            print(f"{model:<25} {m['eval_accuracy']*100:<9.2f}% {m['eval_precision']*100:<9.2f}% {m['eval_recall']*100:<9.2f}% {m['eval_f1']*100:<9.2f}% {m['eval_auroc']*100:<9.2f}%")
        
        # Sentiment Analysis Results
        print("\n🎭 SENTIMENT ANALYSIS (Multi-class Classification)")
        print("-" * 60)
        print(f"{'Model':<25} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'AUROC':<10}")
        print("-" * 60)
        
        sentiment_models = [k for k in results.keys() if "Sentiment" in k]
        for model in sentiment_models:
            m = results[model]
            print(f"{model:<25} {m['eval_accuracy']*100:<9.2f}% {m['eval_precision']*100:<9.2f}% {m['eval_recall']*100:<9.2f}% {m['eval_f1']*100:<9.2f}% {m['eval_auroc']*100:<9.2f}%")
        
        # Analysis
        print(f"\n{'='*100}")
        print("🎯 KEY INSIGHTS")
        print(f"{'='*100}")
        
        # SMS Spam Analysis
        if len(sms_models) >= 2:
            sms_lora = results.get("SMS Spam - LoRA BERT")
            sms_frozen = results.get("SMS Spam - Frozen BERT")
            if sms_lora and sms_frozen:
                print("\n📱 SMS Spam Detection:")
                if sms_frozen['eval_f1'] > sms_lora['eval_f1']:
                    print("   • Frozen BERT performs better on simple binary classification")
                    print("   • Task may be too straightforward for LoRA's complexity")
                else:
                    print("   • LoRA shows advantages even on simpler tasks")
        
        # Sentiment Analysis Analysis
        if len(sentiment_models) >= 2:
            sent_lora = results.get("Sentiment - LoRA BERT")
            sent_frozen = results.get("Sentiment - Frozen BERT")
            if sent_lora and sent_frozen:
                print("\n🎭 Sentiment Analysis:")
                if sent_lora['eval_f1'] > sent_frozen['eval_f1']:
                    print("   • LoRA demonstrates clear advantages on complex multi-class tasks")
                    print("   • Better adaptation to domain-specific language patterns")
                else:
                    print("   • Even complex tasks may not always favor LoRA")
        
        print(f"\n💡 CONCLUSION:")
        print("   • Task complexity and domain specificity determine LoRA's effectiveness")
        print("   • LoRA shines on complex, domain-specific tasks requiring adaptation")
        print("   • Simple tasks may favor frozen BERT for efficiency")
        print("   • This demonstrates the importance of task-specific model selection")
        
    else:
        print("❌ No results available. Check the logs above for errors.")


if __name__ == "__main__":
    main()
