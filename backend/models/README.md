# Local model files

The repository tracks model configuration, tokenizer metadata, labels, and evaluation metadata, but not large weight binaries.

Place separately distributed weights at these exact paths:

```text
backend/models/text_roberta/model.safetensors
backend/models/face_ferplus/ferplus_v2_8class_float32.tflite
backend/models/face_ferplus/ferplus_v2_8class_best.keras  # optional
```

Required text directory:

```text
text_roberta/
├── config.json
├── model.safetensors
├── tokenizer.json
└── tokenizer_config.json
```

Required face directory:

```text
face_ferplus/
├── ferplus_v2_8class_float32.tflite
├── labels.txt
└── model_config.json
```

The runtime prefers the Float32 TFLite face model. Do not commit API keys or upload model weights unless you intentionally configure an appropriate release asset or Git LFS workflow.
