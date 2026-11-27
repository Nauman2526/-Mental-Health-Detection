import os
import io
import tempfile
from pathlib import Path
from services.text_service import predict_text

GROQ_WHISPER_MODEL = "whisper-large-v3"
VOICE_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "voice_roberta"

def get_groq_client(api_key=None):
    from groq import Groq
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key or not str(key).strip():
        return None
    return Groq(api_key=key.strip())

def transcribe_audio(audio_bytes_or_path, api_key=None, filename="audio.wav"):
    """
    Transcribes audio using Groq cloud-hosted Whisper Large-v3.
    """
    client = get_groq_client(api_key)
    if client is None:
        return "", "GROQ_API_KEY not configured. Please set your Groq API key in backend/.env"

    try:
        if isinstance(audio_bytes_or_path, (str, Path)):
            with open(audio_bytes_or_path, "rb") as f:
                content = f.read()
                file_tuple = (Path(audio_bytes_or_path).name, content)
        else:
            file_tuple = (filename, audio_bytes_or_path)

        transcription = client.audio.transcriptions.create(
            file=file_tuple,
            model=GROQ_WHISPER_MODEL,
            temperature=0.0,
            response_format="verbose_json"
        )
        return transcription.text.strip(), None
    except Exception as e:
        return "", str(e)

def predict_voice(audio_input, api_key=None, filename="audio.wav"):
    """
    Voice Modality Pipeline:
    1. Transcribe audio with Groq Whisper Large-v3
    2. Classify transcript with RoBERTa 6-class model
    """
    if audio_input is None:
        return {
            "status": "invalid_input",
            "available": False,
            "evaluated": False,
            "transcript": "",
            "prediction": None,
            "confidence": None,
            "probabilities": {},
            "error": "No audio provided"
        }

    transcript, err = transcribe_audio(audio_input, api_key=api_key, filename=filename)

    if err or not transcript:
        missing_key = bool(err and "GROQ_API_KEY" in err)
        return {
            "status": "unavailable" if missing_key else ("transcription_error" if err else "no_speech"),
            "available": not missing_key,
            "evaluated": False,
            "transcript": transcript,
            "prediction": None,
            "confidence": None,
            "probabilities": {},
            "warning": err or "No speech detected or empty audio."
        }

    text_result = predict_text(transcript, model_dir=VOICE_MODEL_DIR)

    return {
        **text_result,
        "transcript": transcript,
        "prediction": text_result.get("prediction"),
        "confidence": text_result.get("confidence"),
        "probabilities": text_result.get("probabilities")
    }
