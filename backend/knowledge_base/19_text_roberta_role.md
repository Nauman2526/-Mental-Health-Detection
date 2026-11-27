TITLE: Text modality in this FYP — six-class RoBERTa screening
SOURCE_ORG: FYP implementation note
SOURCE_URL: local://voice_to_text_roberta_groq_inference.py
TOPIC: text_evidence
MODALITY: text
EVIDENCE_ROLE: implementation_constraint

# Text modality interpretation
The current RoBERTa classifier uses these project labels:
- Normal
- Anxiety
- Stress
- Bipolar
- Personality Disorder
- Highly Depressed

These are machine-learning classification labels, not confirmed clinical diagnoses. RAG must preserve the original prediction, explain it cautiously, retrieve relevant educational information, and avoid changing the label based on LLM reasoning.

Bipolar and Personality Disorder predictions require especially careful wording because diagnosis depends on longitudinal patterns and professional assessment that cannot be established from a single text sample.