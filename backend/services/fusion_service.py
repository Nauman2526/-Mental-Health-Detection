# Multimodal Fusion Service (Pure Python, zero-dependency)

CONDITIONS = [
    "Normal",
    "Anxiety",
    "Stress",
    "Bipolar",
    "Personality Disorder",
    "Highly Depressed"
]

FACE_EMOTION_TO_CONDITION_MAP = {
    "Neutral": {
        "Normal": 0.80, "Stress": 0.10, "Anxiety": 0.10, "Bipolar": 0.0, "Personality Disorder": 0.0, "Highly Depressed": 0.0
    },
    "Happiness": {
        "Normal": 0.90, "Stress": 0.05, "Anxiety": 0.00, "Bipolar": 0.05, "Personality Disorder": 0.0, "Highly Depressed": 0.0
    },
    "Surprise": {
        "Normal": 0.20, "Stress": 0.30, "Anxiety": 0.50, "Bipolar": 0.0, "Personality Disorder": 0.0, "Highly Depressed": 0.0
    },
    "Sadness": {
        "Normal": 0.00, "Stress": 0.15, "Anxiety": 0.15, "Bipolar": 0.05, "Personality Disorder": 0.05, "Highly Depressed": 0.60
    },
    "Anger": {
        "Normal": 0.00, "Stress": 0.45, "Anxiety": 0.15, "Bipolar": 0.10, "Personality Disorder": 0.30, "Highly Depressed": 0.0
    },
    "Disgust": {
        "Normal": 0.00, "Stress": 0.30, "Anxiety": 0.15, "Bipolar": 0.05, "Personality Disorder": 0.35, "Highly Depressed": 0.15
    },
    "Fear": {
        "Normal": 0.00, "Stress": 0.20, "Anxiety": 0.65, "Bipolar": 0.0, "Personality Disorder": 0.05, "Highly Depressed": 0.10
    },
    "Contempt": {
        "Normal": 0.00, "Stress": 0.30, "Anxiety": 0.10, "Bipolar": 0.10, "Personality Disorder": 0.40, "Highly Depressed": 0.10
    }
}

DEFAULT_BASE_WEIGHTS = {
    "text": 0.40,
    "voice": 0.35,
    "face": 0.25
}

def map_face_probabilities_to_conditions(face_probs):
    condition_probs = {c: 0.0 for c in CONDITIONS}
    total_face_prob = sum(face_probs.values()) if face_probs else 0.0

    if total_face_prob == 0:
        return {c: (1.0 / len(CONDITIONS)) for c in CONDITIONS}

    for emotion, p in face_probs.items():
        if emotion in FACE_EMOTION_TO_CONDITION_MAP:
            mapping = FACE_EMOTION_TO_CONDITION_MAP[emotion]
            for cond, weight in mapping.items():
                condition_probs[cond] += p * weight

    s = sum(condition_probs.values())
    if s > 0:
        condition_probs = {c: condition_probs[c] / s for c in CONDITIONS}

    return condition_probs

def fuse_multimodal_signals(text_result=None, voice_result=None, face_result=None, custom_weights=None):
    active_modalities = {}
    modality_details = {}

    if text_result and text_result.get("evaluated", True) and text_result.get("probabilities"):
        active_modalities["text"] = text_result["probabilities"]
        modality_details["text"] = {
            "prediction": text_result.get("prediction"),
            "confidence": text_result.get("confidence")
        }

    if voice_result and voice_result.get("evaluated", True) and voice_result.get("probabilities"):
        active_modalities["voice"] = voice_result["probabilities"]
        modality_details["voice"] = {
            "prediction": voice_result.get("prediction"),
            "confidence": voice_result.get("confidence"),
            "transcript": voice_result.get("transcript", "")
        }

    if (
        face_result
        and face_result.get("evaluated", True)
        and face_result.get("fusion_eligible", True)
        and face_result.get("probabilities")
    ):
        mapped_face = map_face_probabilities_to_conditions(face_result["probabilities"])
        active_modalities["face"] = mapped_face
        modality_details["face"] = {
            "prediction": face_result.get("prediction"),
            "confidence": face_result.get("confidence"),
            "raw_emotions": face_result.get("probabilities")
        }

    if not active_modalities:
        return {
            "prediction": None,
            "confidence": 0.0,
            "severity": "Insufficient usable input",
            "severity_level": "unknown",
            "probabilities": {},
            "modalities_used": [],
            "fusion_weights": {},
            "interpretation_notice": "No model produced a usable result; no screening conclusion was generated."
        }

    raw_weights = custom_weights or DEFAULT_BASE_WEIGHTS
    active_weight_sum = sum(raw_weights.get(m, 0.33) for m in active_modalities.keys())

    normalized_weights = {}
    for m in active_modalities.keys():
        w = raw_weights.get(m, 0.33)
        normalized_weights[m] = (w / active_weight_sum) if active_weight_sum > 0 else (1.0 / len(active_modalities))

    fused_probs = {c: 0.0 for c in CONDITIONS}
    for m, probs in active_modalities.items():
        w = normalized_weights[m]
        for c in CONDITIONS:
            fused_probs[c] += probs.get(c, 0.0) * w

    tot = sum(fused_probs.values())
    if tot > 0:
        fused_probs = {c: round(fused_probs[c] / tot, 4) for c in CONDITIONS}

    sorted_conds = sorted(fused_probs.items(), key=lambda x: x[1], reverse=True)
    top_pred, top_conf = sorted_conds[0]

    if top_pred == "Normal":
        severity = "Normal / Wellbeing"
        severity_level = "normal"
    elif top_conf < 0.40:
        severity = "Mild Indicators Detected"
        severity_level = "mild"
    elif top_conf < 0.70:
        severity = "Moderate Indicators Detected"
        severity_level = "moderate"
    else:
        severity = "High Indicators Detected"
        severity_level = "high"

    return {
        "prediction": top_pred,
        "confidence": round(top_conf, 4),
        "severity": severity,
        "severity_level": severity_level,
        "probabilities": fused_probs,
        "modalities_used": list(active_modalities.keys()),
        "fusion_weights": {k: round(v, 3) for k, v in normalized_weights.items()},
        "modalities": modality_details,
        "interpretation_notice": "Fusion scores are experimental screening signals, not calibrated clinical severity or diagnosis."
    }
