import os
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "text_roberta"

CLASSES = [
    "Normal",
    "Anxiety",
    "Stress",
    "Bipolar",
    "Personality Disorder",
    "Highly Depressed"
]

id2label = {i: label for i, label in enumerate(CLASSES)}
label2id = {label: i for i, label in enumerate(CLASSES)}

_model_cache = {}

def get_text_model(model_dir=MODEL_DIR):
    model_dir = Path(model_dir).resolve()
    if model_dir in _model_cache:
        return _model_cache[model_dir]

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[TextService] Loading RoBERTa model from {model_dir} on {_device}...")
        _tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        _model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
        if {int(k): v for k, v in _model.config.id2label.items()} != id2label:
            raise ValueError("RoBERTa checkpoint labels do not match the six-class pipeline.")
        _model.to(_device)
        _model.eval()
        _model_cache[model_dir] = (_tokenizer, _model, _device)
        print("[TextService] RoBERTa text model successfully loaded.")
        return _tokenizer, _model, _device
    except Exception as e:
        print(f"[TextService] Warning: Could not load RoBERTa model: {e}")
        return None, None, "cpu"

def predict_text(text: str, model_dir=MODEL_DIR):
    """
    Analyzes input text and returns classification distribution across the 6 mental health classes.
    """
    if not text or not str(text).strip():
        return {
            "status": "invalid_input",
            "available": True,
            "evaluated": False,
            "prediction": None,
            "confidence": None,
            "probabilities": {},
            "error": "Empty input text"
        }

    tokenizer, model, device = get_text_model(model_dir)

    if tokenizer is None or model is None:
        return {
            "status": "unavailable",
            "available": False,
            "evaluated": False,
            "prediction": None,
            "confidence": None,
            "probabilities": {},
            "warning": "RoBERTa model could not be initialized."
        }

    import torch
    import numpy as np

    inputs = tokenizer(
        str(text),
        truncation=True,
        padding=True,
        max_length=160,
        return_tensors="pt"
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_id = int(np.argmax(probs))
    pred_label = id2label[pred_id]
    confidence = float(probs[pred_id])

    probabilities = {id2label[i]: float(probs[i]) for i in range(len(probs))}

    return {
        "status": "success",
        "available": True,
        "evaluated": True,
        "prediction": pred_label,
        "confidence": confidence,
        "probabilities": probabilities
    }
