# 🧠 Multimodal Mental Health Detection System — Backend (FastAPI)

This is the AI backend service for the Final Year Project **Multimodal Mental Health Detection System (Text, Face, Voice)**.

---

## 📋 What This Backend Does

1. **Text Analysis:** Evaluates written reflections using a fine-tuned **RoBERTa** model across 6 mental health classes (`Normal`, `Anxiety`, `Stress`, `Bipolar`, `Personality Disorder`, `Highly Depressed`).
2. **Face Analysis:** Validates JPEG/PNG/WebP uploads, detects and crops the primary frontal face, checks basic image quality, and evaluates facial affect with an **EfficientNetV2B2 + CBAM** TFLite model trained on FERPlus across 8 emotion categories (`Neutral`, `Happiness`, `Surprise`, `Sadness`, `Anger`, `Disgust`, `Fear`, `Contempt`). Facial affect is supporting evidence, not a diagnosis.
3. **Speech-Transcript Analysis:** Sends audio to **Groq Whisper Large-v3** for speech-to-text, then classifies the resulting words with the Nomi RoBERTa checkpoint in `models/voice_roberta/`. This is semantic transcript analysis; it does not analyze pitch, tone, speaking rate, or other acoustic biomarkers.
4. **Multimodal Fusion Layer:** Combines Text, Face, and Voice probability distributions using weighted averaging with graceful degradation.
5. **Deterministic Crisis Safeguards:** Detects crisis-language patterns or a high `Highly Depressed` score and displays emergency and support resources: Rescue 1122, Umang (`0311-7786264`), Rozan (`0304-111-1741` / `0800-22-444`), and Taskeen (`0316-8275336`).
6. **Cited Guidance:** Searches curated summaries using the written reflection and voice transcript, with optional cached MiniLM + ChromaDB reranking. Groq responses must contain valid source citations; otherwise the API returns retrieved library excerpts. The interface shows source summaries and publisher links. See [RAG operations and configuration](RAG.md).

---

## 🚀 Step-by-Step Setup Guide

### Step 1: Open Terminal in Backend Directory
```powershell
cd "d:\RAW DATA\Nomi Fyp\backend"
```

### Step 2: Create a Python Virtual Environment
```powershell
python -m venv venv
```

### Step 3: Activate the Virtual Environment
```powershell
.\venv\Scripts\Activate.ps1
```
*(If PowerShell asks about execution policies, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once).*

### Step 4: Install Required Packages
```powershell
pip install -r requirements.txt
```

TensorFlow provides the Windows-compatible TFLite interpreter used by the face model. Native Windows installations use CPU inference; WSL2 is required for current TensorFlow GPU support.

### Step 5: Configure Your Environment Variables
Open `backend/.env` and insert a Groq API key. The key is required for Whisper transcription and live AI-assisted guidance:
```env
GROQ_API_KEY=<paste-your-groq-key-here>
GROQ_MODEL=openai/gpt-oss-20b
ENABLE_VECTOR_RAG=false
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
RATE_LIMIT_PER_MINUTE=30
PORT=8000
```
> **How to get a Groq API key:**
> 1. Visit [https://console.groq.com/keys](https://console.groq.com/keys)
> 2. Sign up or log in with Google / GitHub.
> 3. Click **Create API Key** and paste it into `backend/.env`.

### Step 6: Start the FastAPI Server
```powershell
python app.py
```
Or with Uvicorn directly:
```powershell
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Once started:
- 🌐 **Backend API:** `http://127.0.0.1:8000`
- 📖 **Interactive Swagger UI Documentation:** `http://127.0.0.1:8000/docs`
- 📖 **ReDoc Alternative:** `http://127.0.0.1:8000/redoc`

---

## 📡 API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Loads and reports component readiness, including whether the FERPlus interpreter is operational. |
| `POST` | `/api/analyze/text` | Analyzes written text using RoBERTa. |
| `POST` | `/api/analyze/face` | Analyzes photo/snapshot using FERPlus. |
| `POST` | `/api/analyze/voice` | Transcribes audio via Groq Whisper and classifies it. |
| `POST` | `/api/analyze/multimodal` | **Main pipeline:** Takes Text + Face + Voice, fuses signals, applies crisis checks, and returns cited guidance with `rag` source metadata. |

---

## 📁 Directory Structure

```
backend/
├── app.py                   # FastAPI main application
├── requirements.txt         # Python package dependencies
├── .env                     # API keys & port configuration
├── models/
│   ├── text_roberta/        # 6-class RoBERTa model weights
│   └── face_ferplus/        # FERPlus EfficientNetV2B2-CBAM model
├── services/
│   ├── text_service.py      # Text NLP inference
│   ├── face_service.py      # Computer vision emotion inference
│   ├── voice_service.py     # Speech-to-text & voice inference
│   ├── fusion_service.py    # Weighted multimodal fusion
│   ├── crisis_service.py    # Safety guardrails & helpline contacts
│   ├── knowledge_service.py # Ranked local search & optional semantic reranking
│   └── rag_service.py       # Validated cited generation & library fallback
└── knowledge_base/          # 21 clinical medical markdown files
```

## Face Input and Privacy Rules

- Accepted formats: JPEG, PNG, and WebP.
- Maximum image size: 5 MB.
- A clear frontal face of at least 48×48 pixels must be detectable.
- When multiple faces are present, only the largest detected face is evaluated and the response includes a warning.
- Uploaded image bytes are processed in memory and are not intentionally written to disk by the API.
- Failed, unavailable, low-confidence, and no-face results are excluded from multimodal fusion rather than being reported as `Neutral`.

Run the face pipeline tests with:

```powershell
python -m unittest discover -s tests -v
```

## Operational limits

- Text input is limited to 5,000 characters.
- Audio uploads are limited to 25 MB and retain their real browser/file MIME type; they are not relabeled as WAV.
- Image uploads are limited to 5 MB and 25 megapixels.
- The default CORS allow-list is `http://localhost:5173` and `http://127.0.0.1:5173`; override it with `CORS_ORIGINS` when deploying.
- Analysis endpoints use an in-memory per-process rate limit of 30 requests per minute per client IP.
- No persistent user-profile or assessment database is implemented. Uploaded media is processed in memory or a temporary file and is not intentionally retained by the application.
- All condition/severity outputs are experimental, uncalibrated screening signals—not diagnoses. The speech and face branches must not be interpreted as independent evidence of a psychiatric disorder.
