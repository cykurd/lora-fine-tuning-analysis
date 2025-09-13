from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch


def predict_main(checkpoint_path: str, text: str):
    # Load base model and tokenizer first
    base_model_name = "bert-base-uncased"  # This should match the config
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    base_model = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=2)
    
    # Load LoRA weights
    from peft import PeftModel
    model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval()

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        pred = int(torch.argmax(probs).item())
        label = "Spam" if pred == 1 else "Ham"
        print({"label": label, "prob_ham": float(probs[0]), "prob_spam": float(probs[1])})
