TITLE: Voice modality in this FYP — Whisper transcript plus text classification
SOURCE_ORG: FYP implementation note
SOURCE_URL: local://voice_to_text_roberta_groq_inference.py
TOPIC: voice_evidence
MODALITY: voice
EVIDENCE_ROLE: implementation_constraint

# Voice modality interpretation
The current FYP voice pipeline uses Whisper speech-to-text followed by the RoBERTa mental-health text classifier.

Therefore the current voice result is primarily semantic evidence from what the user said after transcription. It is not the same as an independent acoustic model measuring MFCCs, pitch, energy, or speech rate.

RAG should preserve the transcript source, avoid claiming acoustic/prosodic diagnosis, recognize correlation between manual text and voice-transcript predictions, and avoid presenting Text + Voice as two fully independent clinical measurements.