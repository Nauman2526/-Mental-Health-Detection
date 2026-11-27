import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app as app_module
from services.crisis_service import PAKISTAN_HELPLINES
from services.fusion_service import fuse_multimodal_signals
from services.rag_service import retrieve_knowledge
from services.text_service import predict_text
from services.voice_service import VOICE_MODEL_DIR, predict_voice


class ServiceContractTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app_module.app)

    @patch("services.text_service.get_text_model", return_value=(None, None, "cpu"))
    def test_text_model_failure_is_not_normal_prediction(self, _model):
        result = predict_text("A valid non-empty reflection")
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["prediction"])
        self.assertEqual(result["probabilities"], {})

    @patch("services.voice_service.get_groq_client", return_value=None)
    def test_missing_voice_provider_is_not_normal_prediction(self, _client):
        result = predict_voice(b"audio", filename="recording.webm")
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["prediction"])
        self.assertEqual(result["probabilities"], {})

    def test_empty_fusion_has_no_conclusion(self):
        result = fuse_multimodal_signals()
        self.assertIsNone(result["prediction"])
        self.assertEqual(result["severity_level"], "unknown")
        self.assertEqual(result["modalities_used"], [])

    @patch("services.voice_service.transcribe_audio", return_value=("Test transcript", None))
    @patch("services.voice_service.predict_text")
    def test_voice_uses_its_checkpoint_and_preserves_model_failure(self, classify, _transcribe):
        classify.return_value = {
            "status": "unavailable", "available": False, "evaluated": False,
            "prediction": None, "confidence": None, "probabilities": {},
            "warning": "Model unavailable",
        }
        result = predict_voice(b"audio", filename="recording.webm")
        classify.assert_called_once_with("Test transcript", model_dir=VOICE_MODEL_DIR)
        self.assertFalse(result["evaluated"])
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["transcript"], "Test transcript")

    def test_local_rag_fallback_returns_curated_sources(self):
        results = retrieve_knowledge("Anxiety")
        self.assertGreaterEqual(len(results), 1)
        self.assertTrue(all(item["source"].endswith(".md") for item in results))

    def test_crisis_contacts_match_current_project_configuration(self):
        contacts = {item["name"]: item["phone"] for item in PAKISTAN_HELPLINES}
        self.assertEqual(contacts["Umang Pakistan"], "0311-7786264")
        self.assertEqual(contacts["Rozan Counseling Helpline"], "0304-111-1741")
        self.assertEqual(contacts["Taskeen Health Initiative"], "0316-8275336")

    def test_multimodal_rejects_empty_submission(self):
        response = self.client.post(
            "/api/analyze/multimodal",
            data={"text": "", "skip_face": "true", "skip_voice": "true"},
        )
        self.assertEqual(response.status_code, 400)

    def test_voice_rejects_unsupported_file_type(self):
        response = self.client.post(
            "/api/analyze/voice",
            files={"file": ("audio.txt", b"not audio", "text/plain")},
        )
        self.assertEqual(response.status_code, 415)


if __name__ == "__main__":
    unittest.main()
