TITLE: Facial-expression AI — quality and context considerations
SOURCE_ORG: Peer-reviewed systematic review (PMC)
SOURCE_URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC12849402/
TOPIC: face_evidence
MODALITY: face
EVIDENCE_ROLE: modality_quality

# Face model quality
Facial-expression AI can be affected by lighting, camera angle, resolution, occlusion, pose, face coverings, and voluntary facial behaviour. These factors can lower reliability and should be reflected in application warnings.

The face module should reject unusable images rather than return arbitrary predictions. A confidence score is model confidence, not proof of the user's emotional or psychiatric state.

In the multimodal system, face output is one contextual signal alongside text and voice.