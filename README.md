# MindPulse AI

MindPulse AI is a university research prototype for non-diagnostic mental-health self-reflection. It combines written language, a Whisper-generated speech transcript, and optional facial-affect classification into an experimental screening summary with cited supportive guidance.

> This project is not a medical device, diagnosis service, therapist, or emergency-response system.

## Repository contents

```text
backend/                 FastAPI API, inference services, tests, and knowledge base
frontend/                React + TypeScript + Vite interface
scripts/setup.ps1        Installs backend and frontend dependencies
scripts/run.ps1          Starts both development servers
```

Proposal documents, notebooks, training exports, ZIP archives, generated builds, local environments, secrets, runtime databases, and large model weights are intentionally excluded from Git.

## Requirements

- Windows 10/11 with PowerShell
- Python 3.10–3.12
- Node.js 20.19+ or 22.12+
- Approximately 3 GB of free disk space for dependencies and local models
- A Groq API key for Whisper transcription and live AI-assisted guidance

## 1. Clone and install

```powershell
git clone https://github.com/YOUR_USERNAME/mindpulse-ai-multimodal-screening.git
cd mindpulse-ai-multimodal-screening
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\setup.ps1
```

The setup script creates `backend/venv`, installs `backend/requirements.txt`, installs the frontend packages, and creates `backend/.env` from `.env.example` when needed.

## 2. Add the local models

Large weights are not committed because the RoBERTa checkpoint is approximately 499 MB and exceeds GitHub's normal file limit. Obtain the approved project model packages separately and place the files exactly as follows:

```text
backend/models/
├── text_roberta/
│   ├── config.json
│   ├── model.safetensors          # supplied separately
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── face_ferplus/
    ├── ferplus_v2_8class_float32.tflite  # supplied separately
    ├── ferplus_v2_8class_best.keras      # optional archive/fallback
    ├── labels.txt
    ├── model_config.json
    └── class_weights.csv
```

The runtime requires `model.safetensors` for text inference and the Float32 `.tflite` file for facial-affect inference. The Keras file is not required when TFLite loads successfully.

For voice transcript classification, extract `config.json`, `tokenizer.json`, `tokenizer_config.json`, and `model.safetensors` from the voice package's `final_nomi_roberta_6class_text_model/` directory into `backend/models/voice_roberta/`. Written text uses the Aadhi checkpoint in `text_roberta`; transcribed speech uses the Nomi checkpoint in `voice_roberta`.

Set `GROQ_MODEL` in `backend/.env` to a text-generation model available to your Groq account. Whisper transcription uses `whisper-large-v3` independently.

## 3. Configure Groq and local settings

Edit `backend/.env`:

```env
GROQ_API_KEY=<paste-your-groq-key-here>
ENABLE_VECTOR_RAG=false
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
RATE_LIMIT_PER_MINUTE=30
PORT=8000
```

Create a Groq key at <https://console.groq.com/keys>. Never commit `backend/.env`; it is excluded by `.gitignore`.

`ENABLE_VECTOR_RAG=false` searches the 21 local knowledge files using ranked lexical retrieval. Each prediction receives a researched category guide plus relevant context from the written reflection and speech transcript. Set it to `true` to also rerank contextual results with cached MiniLM embeddings and ChromaDB. If the embedding model is absent, local search still works; set `RAG_ALLOW_MODEL_DOWNLOAD=true` to allow its initial download.

Guidance includes references to the retrieved library summaries and original publisher pages. Groq responses are checked for structure and valid citation IDs. Without a key, or if generation fails, the app assembles cited explanations and practical steps from the category guide. See [the RAG operations guide](backend/RAG.md) for source references, configuration, response fields, validation, and limitations.

## 4. Run frontend and backend

```powershell
.\scripts\run.ps1
```

The script opens the backend and frontend in separate PowerShell windows. Then visit:

- Frontend: <http://localhost:5173>
- Backend API: <http://127.0.0.1:8000>
- Swagger documentation: <http://127.0.0.1:8000/docs>

Manual alternative:

```powershell
# Terminal 1
cd backend
.\venv\Scripts\Activate.ps1
python app.py

# Terminal 2
cd frontend
npm run dev
```

## Verification

```powershell
cd backend
.\venv\Scripts\python.exe -m unittest discover -s tests -v
.\venv\Scripts\python.exe -m pip check

cd ..\frontend
npm run build
npm audit
```

## Model roles

- **Written text:** local six-class RoBERTa checkpoint.
- **Speech:** Groq Whisper Large-v3 transcription followed by the Nomi six-class RoBERTa checkpoint; it does not analyze pitch or tone.
- **Face:** local EfficientNetV2B2 + CBAM FERPlus TFLite model after OpenCV frontal-face detection.
- **Fusion:** inspectable weighted late fusion with graceful handling of missing or failed inputs.
- **RAG:** Input-aware ranked search over 21 curated Markdown documents, with optional MiniLM + ChromaDB reranking and automatic index refresh.
- **Guidance:** Cited Groq output when available, otherwise relevant library excerpts with source links.

See [backend/README.md](backend/README.md) and [frontend/README.md](frontend/README.md) for component details.

## Safety and privacy

- All outputs are experimental and non-diagnostic.
- Facial images require explicit consent.
- Audio is sent through the backend to Groq Whisper.
- The application does not implement persistent user accounts or assessment history.
- Production deployment still requires HTTPS, secret management, retention controls, organizational privacy documentation, and expert/ethics review.
