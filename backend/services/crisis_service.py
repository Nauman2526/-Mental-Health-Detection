import re

DEPRESSION_CRISIS_THRESHOLD = 0.85

HIGH_RISK_PATTERNS = [
    r"\bkill myself\b",
    r"\bend my life\b",
    r"\bwant to die\b",
    r"\bdon['\u2019]?t want to live\b",
    r"\bsuicid(?:e|al)\b",
    r"\bhurt myself\b",
    r"\bself[- ]?harm\b",
    r"\bno reason to live\b",
    r"\bbetter off dead\b",
    r"\bend it all\b"
]

PAKISTAN_HELPLINES = [
    {
        "name": "Emergency Services",
        "phone": "1122",
        "details": "Call immediately when there is imminent danger or an active medical emergency",
        "website": "https://www.rescue.gov.pk"
    },
    {
        "name": "Umang Pakistan",
        "phone": "0311-7786264",
        "details": "Mental health counseling and suicide-prevention support; use emergency services for imminent danger",
        "website": "https://www.umang.com.pk"
    },
    {
        "name": "Rozan Counseling Helpline",
        "phone": "0304-111-1741",
        "toll_free": "0800-22-444",
        "details": "Monday to Friday, 9:30 AM - 5:00 PM; Ramadan hours may differ",
        "website": "https://rozan.org"
    },
    {
        "name": "Taskeen Health Initiative",
        "phone": "0316-8275336",
        "details": "Free telephonic mental health support, Monday to Saturday, 11:00 AM - 11:00 PM",
        "website": "https://taskeen.org"
    }
]

def check_crisis_safeguards(fusion_result: dict, user_text: str = "", voice_transcript: str = ""):
    combined_text = f"{user_text or ''} {voice_transcript or ''}".strip().lower()

    detected_patterns = []
    for pattern in HIGH_RISK_PATTERNS:
        if re.search(pattern, combined_text, flags=re.IGNORECASE):
            detected_patterns.append(pattern)

    probs = fusion_result.get("probabilities", {})
    depression_prob = max(
        probs.get("Highly Depressed", 0.0),
        probs.get("Depression", 0.0)
    )

    triggered = False
    reasons = []

    if detected_patterns:
        triggered = True
        reasons.append("Crisis language patterns detected in user input.")

    if depression_prob >= DEPRESSION_CRISIS_THRESHOLD:
        triggered = True
        reasons.append(f"Depression risk confidence reached {round(depression_prob * 100, 1)}%, exceeding the safety threshold (85%).")

    return {
        "crisis_triggered": triggered,
        "reasons": reasons,
        "depression_risk_probability": round(depression_prob, 4),
        "helplines": PAKISTAN_HELPLINES if triggered else [],
        "mandatory_disclaimer": "This system is an AI-powered screening tool and does NOT provide medical or clinical diagnosis. If you are experiencing thoughts of self-harm or extreme distress, please reach out to the professional helplines immediately."
    }
