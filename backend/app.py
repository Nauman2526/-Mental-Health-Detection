import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

load_dotenv(BACKEND_DIR / ".env")

from services.text_service import predict_text
from services.face_service import (
    ALLOWED_IMAGE_MIME_TYPES,
    MAX_IMAGE_BYTES,
    FaceInputError,
    get_face_model_status,
    predict_face,
)
from services.voice_service import predict_voice
from services.fusion_service import fuse_multimodal_signals
from services.crisis_service import check_crisis_safeguards
from services.rag_service import GROQ_LLM_MODEL, generate_guidance, get_rag_status

MAX_TEXT_CHARACTERS = 5000
MAX_AUDIO_BYTES = 25 * 1024 * 1024
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".mp4", ".mpeg", ".mpga", ".ogg", ".webm", ".flac"}
ALLOWED_AUDIO_MIME_TYPES = {
    "audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp4", "audio/x-m4a",
    "audio/ogg", "audio/webm", "audio/flac", "video/mp4", "video/webm",
}

app = FastAPI(
    title="Multimodal Mental Health Screening API",
    description="FYP backend for experimental screening support using written/transcribed text, facial affect, weighted fusion, cited evidence retrieval, and optional AI-assisted guidance. It is not a diagnostic system.",
    version="2.0.0"
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
_request_times = defaultdict(deque)


@app.middleware("http")
async def analysis_rate_limit(request, call_next):
    if request.url.path.startswith("/api/analyze/"):
        client_host = request.client.host if request.client else "unknown"
        now = time.monotonic()
        recent = _request_times[client_host]
        while recent and recent[0] <= now - 60:
            recent.popleft()
        if len(recent) >= RATE_LIMIT_PER_MINUTE:
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many analysis requests. Please wait and try again."},
            )
        recent.append(now)
    return await call_next(request)

class TextRequest(BaseModel):
    text: str

class FaceRequest(BaseModel):
    image: str

class VoiceJsonRequest(BaseModel):
    audio: Optional[str] = None

class MultimodalJsonRequest(BaseModel):
    text: Optional[str] = ""
    image: Optional[str] = None
    audio: Optional[str] = None
    skip_face: Optional[bool] = False
    skip_voice: Optional[bool] = False


async def read_validated_image_upload(file: UploadFile) -> bytes:
    content_type = (file.content_type or "").lower().split(";", 1)[0]
    if content_type not in ALLOWED_IMAGE_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Only JPEG, PNG, or WebP image uploads are accepted.",
        )

    image_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 5 MB upload limit.")
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    return image_bytes


def run_face_prediction(image_input):
    try:
        return predict_face(image_input)
    except FaceInputError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def validate_text(text: str) -> str:
    normalized = (text or "").strip()
    if len(normalized) > MAX_TEXT_CHARACTERS:
        raise HTTPException(
            status_code=413,
            detail=f"Text exceeds the {MAX_TEXT_CHARACTERS}-character limit.",
        )
    return normalized


async def read_validated_audio_upload(file: UploadFile) -> bytes:
    suffix = Path(file.filename or "").suffix.lower()
    content_type = (file.content_type or "").lower().split(";", 1)[0]
    if suffix not in ALLOWED_AUDIO_EXTENSIONS or content_type not in ALLOWED_AUDIO_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported audio format. Use WAV, MP3, M4A/MP4, OGG, WebM, or FLAC.",
        )
    audio_bytes = await file.read(MAX_AUDIO_BYTES + 1)
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio exceeds the 25 MB upload limit.")
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio is empty.")
    return audio_bytes

@app.get("/")
async def root():
    return {
        "project": "Multimodal Mental Health Screening System (FYP)",
        "framework": "FastAPI",
        "documentation": "/docs",
        "redoc": "/redoc",
        "endpoints": [
            "/api/health",
            "/api/analyze/text",
            "/api/analyze/face",
            "/api/analyze/voice",
            "/api/analyze/multimodal"
        ]
    }

@app.get("/api/health")
async def health_check():
    groq_configured = bool(os.getenv("GROQ_API_KEY") and os.getenv("GROQ_API_KEY").strip())
    face_status = await run_in_threadpool(get_face_model_status, load_model=True)
    rag_status = await run_in_threadpool(get_rag_status)
    return {
        "status": "healthy" if face_status["ready"] and rag_status["ready"] else "degraded",
        "system": "Multimodal Mental Health Screening FYP",
        "framework": "FastAPI",
        "groq_api_configured": groq_configured,
        "active_models": {
            "text": "RoBERTa (6-class)",
            "face": f"FERPlus EfficientNetV2B2-CBAM (8 emotions, {'ready' if face_status['ready'] else 'unavailable'})",
            "voice": "Groq Whisper-Large-v3 + RoBERTa",
            "rag": f"{rag_status['mode']} retrieval + {'Groq (configured)' if groq_configured else 'library excerpts'}"
        },
        "components": {
            "api": {"ready": True},
            "text": {"ready": True, "model_present": (BACKEND_DIR / "models" / "text_roberta" / "model.safetensors").exists()},
            "face": face_status,
            "voice": {"ready": groq_configured, "provider": "Groq Whisper Large-v3"},
            "rag": {
                **rag_status,
                "generation_configured": groq_configured,
                "generation_model": GROQ_LLM_MODEL if groq_configured else None,
            },
        },
    }

@app.post("/api/analyze/text")
async def analyze_text(request: TextRequest):
    normalized_text = validate_text(request.text)
    if not normalized_text:
        raise HTTPException(status_code=400, detail="Text input cannot be empty.")
    result = predict_text(normalized_text)
    return result

@app.post("/api/analyze/face")
async def analyze_face(
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None)
):
    image_input = None
    if file:
        image_input = await read_validated_image_upload(file)
    elif image_base64:
        image_input = image_base64
    else:
        raise HTTPException(status_code=400, detail="No image file or base64 string provided.")

    result = run_face_prediction(image_input)
    return result

@app.post("/api/analyze/voice")
async def analyze_voice(
    file: Optional[UploadFile] = File(None),
    x_groq_api_key: Optional[str] = Header(None)
):
    api_key = x_groq_api_key or os.getenv("GROQ_API_KEY")
    if not file:
        raise HTTPException(status_code=400, detail="No audio file provided.")

    audio_bytes = await read_validated_audio_upload(file)
    result = predict_voice(audio_bytes, api_key=api_key, filename=file.filename or "recording.wav")
    return result

@app.post("/api/analyze/multimodal")
async def analyze_multimodal(
    text: Optional[str] = Form(""),
    skip_face: Optional[bool] = Form(False),
    skip_voice: Optional[bool] = Form(False),
    image: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    audio: Optional[UploadFile] = File(None),
    x_groq_api_key: Optional[str] = Header(None)
):
    api_key = x_groq_api_key or os.getenv("GROQ_API_KEY")

    normalized_text = validate_text(text or "")
    if not normalized_text and not image and not image_base64 and not audio:
        raise HTTPException(status_code=400, detail="At least one assessment input is required.")

    text_result = None
    if normalized_text:
        text_result = predict_text(normalized_text)

    face_result = None
    if not skip_face:
        image_data = None
        if image:
            image_data = await read_validated_image_upload(image)
        elif image_base64:
            image_data = image_base64

        if image_data:
            face_result = run_face_prediction(image_data)

    voice_result = None
    if not skip_voice and audio:
        audio_bytes = await read_validated_audio_upload(audio)
        voice_result = predict_voice(
            audio_bytes,
            api_key=api_key,
            filename=audio.filename or "recording.wav"
        )

    fusion_result = fuse_multimodal_signals(
        text_result=text_result,
        voice_result=voice_result,
        face_result=face_result
    )

    voice_transcript = voice_result.get("transcript", "") if voice_result else ""
    crisis_check = check_crisis_safeguards(
        fusion_result=fusion_result,
        user_text=normalized_text,
        voice_transcript=voice_transcript
    )

    if crisis_check.get("crisis_triggered"):
        rag_metadata = {
            "mode": "crisis", "retrieval_mode": "none", "generation_reason": "crisis_safeguard",
            "citations_validated": False, "sources": [], "model": None,
        }
        ai_response = (
            "### Immediate Support Required\n\n"
            "Our safety checks have detected signs of severe psychological distress. "
            "Please remember that you do not have to carry this alone. "
            "AI-generated self-help advice has been paused in favor of immediate human care. "
            "Please contact the verified helplines below or reach out to a trusted professional immediately."
        )
    elif fusion_result.get("modalities_used"):
        guidance = await run_in_threadpool(
            generate_guidance,
            fusion_result=fusion_result,
            user_text=normalized_text,
            voice_transcript=voice_transcript,
            api_key=api_key
        )
        ai_response = guidance["ai_response"]
        rag_metadata = guidance["rag"]
    else:
        rag_metadata = {
            "mode": "unavailable", "retrieval_mode": "none", "generation_reason": "no_usable_modalities",
            "citations_validated": False, "sources": [], "model": None,
        }
        ai_response = (
            "### No Screening Conclusion Generated\n\n"
            "None of the selected models produced a usable result. Please review the modality warnings, "
            "correct the configuration or input, and try again."
        )

    return {
        "status": "success",
        "assessment": {
            "prediction": fusion_result.get("prediction"),
            "confidence": fusion_result.get("confidence"),
            "severity": fusion_result.get("severity"),
            "severity_level": fusion_result.get("severity_level"),
            "probabilities": fusion_result.get("probabilities"),
            "modalities_used": fusion_result.get("modalities_used"),
            "fusion_weights": fusion_result.get("fusion_weights")
        },
        "modalities": {
            "text": text_result,
            "face": face_result,
            "voice": voice_result
        },
        "crisis_safety": crisis_check,
        "ai_response": ai_response,
        "rag": rag_metadata,
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    print(f"\n=======================================================")
    print(f"🚀 FastAPI Mental Health Server starting on:")
    print(f"👉 http://127.0.0.1:{port}")
    print(f"📖 Interactive Swagger Docs: http://127.0.0.1:{port}/docs")
    print(f"=======================================================\n")
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
