TITLE: Multimodal screening — how RAG should use model evidence
SOURCE_ORG: FYP architecture note
SOURCE_URL: local://Multimodal_Mental_Health_Detection_System
TOPIC: multimodal
MODALITY: fusion
EVIDENCE_ROLE: implementation_constraint

# Multimodal evidence for RAG
RAG runs after machine-learning inference and fusion. It must not perform the original classification.

Context may include final label and confidence, text-model output, voice-transcript-model output, face-expression output, available/missing modalities, and fusion warnings.

Retrieval should prioritize the final screening label while using modality outputs as context. Facial expressions remain non-diagnostic. Text and voice-transcript outputs may be correlated and should not be described as independent biological evidence.

The LLM explains the supplied result using retrieved knowledge and must not overrule it.