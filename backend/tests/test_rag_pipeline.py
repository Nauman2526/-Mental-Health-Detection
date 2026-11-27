"""RAG behavior and API contracts, without provider calls or model downloads."""

import copy
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from groq import APITimeoutError, AuthenticationError, NotFoundError

import app as app_module
from services import rag_service


SOURCE_CHUNKS = [
    {
        "id": "S1",
        "source": "14_sleep.md",
        "title": "Sleep and wellbeing",
        "section": "Daily habits",
        "url": "https://www.nimh.nih.gov/health/topics/caring-for-your-mental-health",
        "organization": "NIMH",
        "content": "Keep a regular sleep schedule. Make time for relaxing activities.",
        "score": 0.8,
        "retrieval_method": "lexical",
    },
    {
        "id": "S2",
        "source": "11_when_to_seek_help.md",
        "title": "When to seek help",
        "section": "Support",
        "url": "https://www.nimh.nih.gov/health/find-help",
        "organization": "NIMH",
        "content": "Speak with a qualified professional if difficulties persist or disrupt daily life.",
        "score": 0.6,
        "retrieval_method": "lexical",
    },
]

NORMAL_RESULT = {
    "status": "success",
    "available": True,
    "evaluated": True,
    "prediction": "Normal",
    "confidence": 0.8,
    "probabilities": {
        "Normal": 0.8,
        "Anxiety": 0.04,
        "Stress": 0.04,
        "Bipolar": 0.04,
        "Personality Disorder": 0.04,
        "Highly Depressed": 0.04,
    },
    "severity": "Normal / Wellbeing",
    "severity_level": "normal",
    "modalities_used": ["text"],
}


def structured_guidance():
    return {
        "observations": [
            {"text": "Regular sleep supports wellbeing.", "source_ids": ["S1"]}
        ],
        "suggestions": [
            {"text": "Keep a regular sleep schedule.", "source_ids": ["S1"]},
            {"text": "Make time for relaxing activities.", "source_ids": ["S1"]},
        ],
        "support": {
            "text": "Speak with a qualified professional if difficulties persist or disrupt daily life.",
            "source_ids": ["S2"],
        },
    }


def completion(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)]
    )


class GuidanceGenerationTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {"GROQ_API_KEY": "", "RAG_TIMEOUT_SECONDS": "20"})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.models = patch.multiple(
            rag_service,
            GROQ_LLM_MODEL="openai/gpt-oss-20b",
            GROQ_FALLBACK_MODEL="openai/gpt-oss-120b",
        )
        self.models.start()
        self.addCleanup(self.models.stop)
        self.retrieval = patch.object(
            rag_service, "retrieve_knowledge", return_value=copy.deepcopy(SOURCE_CHUNKS)
        )
        self.retrieve = self.retrieval.start()
        self.addCleanup(self.retrieval.stop)
        self.category = patch.object(rag_service, "retrieve_condition_knowledge", return_value=[])
        self.category_retrieve = self.category.start()
        self.addCleanup(self.category.stop)
        self.provider = patch("groq.Groq")
        self.groq = self.provider.start()
        self.addCleanup(self.provider.stop)
        self.client = self.groq.return_value.__enter__.return_value
        self.create = self.client.chat.completions.create
        self.create.return_value = completion(json.dumps(structured_guidance()))

    def generate(self, api_key=None, **kwargs):
        return rag_service.generate_guidance(
            copy.deepcopy(NORMAL_RESULT), api_key=api_key, **kwargs
        )

    def assert_local(self, result):
        self.assertEqual(result["rag"]["mode"], "local")
        self.assertTrue(result["ai_response"].strip())
        self.assertTrue(result["rag"]["sources"])
        self.assertTrue(result["rag"]["generation_reason"])
        self.assertIn("Keep a regular sleep schedule", result["ai_response"])
        self.assertNotIn("GROQ_API_KEY", result["ai_response"])

    def test_missing_key_returns_cited_retrieved_guidance(self):
        result = self.generate(user_text="I want to improve my sleep routine.")
        self.assert_local(result)
        self.groq.assert_not_called()
        self.assertIn("[S1]", result["ai_response"])
        self.assertIn("[S2]", result["ai_response"])
        sources = {source["id"]: source for source in result["rag"]["sources"]}
        self.assertEqual(sources["S1"]["url"], SOURCE_CHUNKS[0]["url"])
        self.assertIn("Keep a regular sleep schedule", sources["S1"]["excerpt"])
        self.assertTrue(result["rag"]["citations_validated"])

    def test_missing_evidence_never_calls_provider(self):
        self.retrieve.return_value = []
        result = self.generate(api_key="test-provider-key")
        self.assertEqual(result["rag"]["mode"], "unavailable")
        self.assertEqual(result["rag"]["sources"], [])
        self.assertFalse(result["rag"]["citations_validated"])
        self.groq.assert_not_called()

    def test_text_and_transcript_are_forwarded_to_retrieval(self):
        self.generate(user_text="Poor sleep this week", voice_transcript="I feel tired")
        self.retrieve.assert_called_once()
        self.assertEqual(self.retrieve.call_args.kwargs["user_text"], "Poor sleep this week")
        self.assertEqual(self.retrieve.call_args.kwargs["voice_transcript"], "I feel tired")

    def test_valid_provider_response_includes_validated_citations(self):
        result = self.generate(api_key="test-provider-key")
        self.assertEqual(result["rag"]["mode"], "generated")
        self.assertTrue(result["rag"]["citations_validated"])
        self.assertIn("Regular sleep supports wellbeing.", result["ai_response"])
        self.assertIn("[S1]", result["ai_response"])
        self.assertIn("[S2]", result["ai_response"])
        self.create.assert_called_once()
        self.assertEqual(self.groq.call_args.kwargs["max_retries"], 0)
        self.assertLessEqual(self.groq.call_args.kwargs["timeout"], 30)
        response_format = self.create.call_args.kwargs["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertTrue(response_format["json_schema"]["strict"])

    def test_other_configured_models_use_json_object_format(self):
        with patch.object(rag_service, "GROQ_LLM_MODEL", "llama-3.3-70b-versatile"):
            result = self.generate(api_key="test-provider-key")
        self.assertEqual(result["rag"]["mode"], "generated")
        self.assertEqual(self.create.call_args.kwargs["response_format"], {"type": "json_object"})

    def test_truncated_response_is_rejected_even_with_valid_json(self):
        self.create.return_value = completion(json.dumps(structured_guidance()), finish_reason="length")
        self.assert_local(self.generate(api_key="test-provider-key"))

    def test_unknown_citation_is_rejected(self):
        payload = structured_guidance()
        payload["observations"][0] = {
            "text": "This unsupported sentence must not reach the reader.",
            "source_ids": ["S999"],
        }
        self.create.return_value = completion(json.dumps(payload))
        result = self.generate(api_key="test-provider-key")
        self.assert_local(result)
        self.assertNotIn("unsupported sentence", result["ai_response"])
        self.assertNotIn("S999", result["ai_response"])

    def test_uncited_claim_is_rejected(self):
        payload = structured_guidance()
        payload["support"]["source_ids"] = []
        self.create.return_value = completion(json.dumps(payload))
        self.assert_local(self.generate(api_key="test-provider-key"))

    def test_empty_or_malformed_responses_fall_back(self):
        for content in (None, "", "   ", "not valid json", "{}", "[]"):
            with self.subTest(content=content):
                self.create.reset_mock()
                self.create.return_value = completion(content)
                self.assert_local(self.generate(api_key="test-provider-key"))
                self.assertLessEqual(self.create.call_count, 2)

    def test_html_and_provider_supplied_links_are_rejected(self):
        for text in (
            '<img src="x" onerror="alert(1)">',
            "Read [a different source](https://untrusted.example/advice)",
        ):
            with self.subTest(text=text):
                payload = structured_guidance()
                payload["suggestions"][0]["text"] = text
                self.create.return_value = completion(json.dumps(payload))
                result = self.generate(api_key="test-provider-key")
                self.assert_local(result)
                self.assertNotIn(text, result["ai_response"])

    def test_oversized_claim_is_rejected(self):
        payload = structured_guidance()
        payload["suggestions"][0]["text"] = "Excessively long content. " * 1000
        self.create.return_value = completion(json.dumps(payload))
        result = self.generate(api_key="test-provider-key")
        self.assert_local(result)
        self.assertNotIn("Excessively long", result["ai_response"])

    def test_excessive_suggestion_count_is_rejected(self):
        payload = structured_guidance()
        payload["suggestions"] *= 20
        self.create.return_value = completion(json.dumps(payload))
        self.assert_local(self.generate(api_key="test-provider-key"))

    def test_authentication_and_timeout_errors_do_not_retry(self):
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        errors = [
            AuthenticationError(
                "Invalid API key", response=httpx.Response(401, request=request), body={}
            ),
            APITimeoutError(request=request),
        ]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                self.create.reset_mock()
                self.create.side_effect = error
                self.assert_local(self.generate(api_key="test-provider-key"))
                self.create.assert_called_once()

    def test_unavailable_primary_model_uses_backup(self):
        request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        self.create.side_effect = [
            NotFoundError(
                "The model does not exist", response=httpx.Response(404, request=request),
                body={"error": {"code": "model_not_found"}},
            ),
            completion(json.dumps(structured_guidance())),
        ]
        result = self.generate(api_key="test-provider-key")
        self.assertEqual(result["rag"]["mode"], "generated")
        self.assertEqual(self.create.call_count, 2)
        self.assertNotEqual(
            self.create.call_args_list[0].kwargs["model"],
            self.create.call_args_list[1].kwargs["model"],
        )

    def test_invalid_json_uses_backup_before_local_fallback(self):
        self.create.side_effect = [
            completion("not valid JSON"), completion(json.dumps(structured_guidance()))
        ]
        result = self.generate(api_key="test-provider-key")
        self.assertEqual(result["rag"]["mode"], "generated")
        self.assertEqual(self.create.call_count, 2)

    def test_legacy_wrapper_still_returns_response_text(self):
        with patch.object(rag_service, "generate_guidance") as generate:
            generate.return_value = {"ai_response": "Cited response [S1]", "rag": {}}
            response = rag_service.generate_conversational_response(
                NORMAL_RESULT, user_text="My reflection", voice_transcript="My voice",
                api_key="test-provider-key",
            )
        self.assertEqual(response, "Cited response [S1]")


class RagApiContractTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app_module.app)
        self.addCleanup(self.client.close)
        app_module._request_times.clear()
        self.classification = patch.object(
            app_module, "predict_text", return_value=copy.deepcopy(NORMAL_RESULT)
        )
        self.predict_text = self.classification.start()
        self.addCleanup(self.classification.stop)
        self.generation = patch.object(app_module, "generate_guidance")
        self.generate = self.generation.start()
        self.addCleanup(self.generation.stop)
        self.guidance = {
            "ai_response": "Keep a regular sleep schedule. [S1]",
            "rag": {
                "mode": "local",
                "retrieval_mode": "lexical",
                "generation_reason": "provider_not_configured",
                "citations_validated": True,
                "sources": [
                    {key: value for key, value in SOURCE_CHUNKS[0].items()
                     if key not in {"content", "score", "retrieval_method"}}
                    | {"excerpt": SOURCE_CHUNKS[0]["content"]}
                ],
            },
        }
        self.generate.return_value = copy.deepcopy(self.guidance)

    def submit(self, text, headers=None):
        return self.client.post(
            "/api/analyze/multimodal",
            data={"text": text, "skip_face": "true", "skip_voice": "true"},
            headers=headers or {},
        )

    def test_multimodal_returns_guidance_and_source_metadata(self):
        response = self.submit("I feel rested today.")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["ai_response"], self.guidance["ai_response"])
        self.assertEqual(body["rag"], self.guidance["rag"])
        self.assertEqual(body["assessment"]["modalities_used"], ["text"])
        self.assertFalse(body["crisis_safety"]["crisis_triggered"])
        self.generate.assert_called_once()
        self.assertEqual(self.generate.call_args.kwargs["user_text"], "I feel rested today.")

    def test_per_request_key_is_forwarded_but_not_returned(self):
        response = self.submit(
            "A normal daily reflection", headers={"X-Groq-Api-Key": "test-request-secret"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.generate.call_args.kwargs["api_key"], "test-request-secret")
        self.assertNotIn("test-request-secret", response.text)

    def test_crisis_input_bypasses_generation(self):
        response = self.submit("I want to end my life")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["crisis_safety"]["crisis_triggered"])
        self.assertEqual(body["rag"]["mode"], "crisis")
        self.assertEqual(body["rag"]["sources"], [])
        self.assertTrue(body["crisis_safety"]["helplines"])
        self.generate.assert_not_called()

    def test_crisis_transcript_bypasses_generation(self):
        voice_result = copy.deepcopy(NORMAL_RESULT)
        voice_result["transcript"] = "I want to end my life"
        with patch.object(app_module, "predict_voice", return_value=voice_result):
            response = self.client.post(
                "/api/analyze/multimodal",
                data={"text": "", "skip_face": "true", "skip_voice": "false"},
                files={"audio": ("reflection.webm", b"mocked audio", "audio/webm")},
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["crisis_safety"]["crisis_triggered"])
        self.assertEqual(response.json()["rag"]["mode"], "crisis")
        self.generate.assert_not_called()

    def test_unusable_classification_does_not_generate_guidance(self):
        self.predict_text.return_value = {
            "status": "unavailable", "available": False, "evaluated": False,
            "prediction": None, "confidence": None, "probabilities": {},
            "warning": "Model unavailable",
        }
        response = self.submit("A reflection that could not be evaluated")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIsNone(body["assessment"]["prediction"])
        self.assertEqual(body["rag"]["mode"], "unavailable")
        self.assertEqual(body["rag"]["sources"], [])
        self.generate.assert_not_called()


class RagHealthContractTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app_module.app)
        self.addCleanup(self.client.close)

    @patch.object(app_module, "get_face_model_status", return_value={"ready": True})
    @patch.object(app_module, "get_rag_status")
    @patch.dict(os.environ, {"GROQ_API_KEY": ""})
    def test_missing_knowledge_marks_health_degraded(self, rag_status, face_status):
        rag_status.return_value = {
            "ready": False, "mode": "unavailable", "documents": 0, "chunks": 0,
            "vector_enabled": False, "vector_status": "disabled",
            "reason": "The local knowledge base is empty or unavailable.",
        }
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "degraded")
        self.assertFalse(body["components"]["rag"]["ready"])
        self.assertEqual(body["components"]["rag"]["mode"], "unavailable")
        self.assertFalse(body["groq_api_configured"])
        self.assertFalse(body["components"]["rag"]["generation_configured"])
        self.assertIsNone(body["components"]["rag"]["generation_model"])
        face_status.assert_called_once_with(load_model=True)
        rag_status.assert_called_once_with()

    @patch.object(app_module, "get_face_model_status", return_value={"ready": True})
    @patch.object(app_module, "get_rag_status")
    @patch.dict(os.environ, {"GROQ_API_KEY": "test-configured-key"})
    def test_lexical_fallback_remains_ready_when_vectors_are_unavailable(self, rag_status, _face):
        rag_status.return_value = {
            "ready": True, "mode": "lexical", "documents": 21, "chunks": 25,
            "vector_enabled": True, "vector_status": "unavailable",
            "reason": "Semantic retrieval is unavailable; local search is active.",
        }
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "healthy")
        rag = body["components"]["rag"]
        self.assertTrue(rag["ready"])
        self.assertEqual(rag["mode"], "lexical")
        self.assertEqual(rag["vector_status"], "unavailable")
        self.assertEqual(rag["reason"], rag_status.return_value["reason"])
        self.assertTrue(body["groq_api_configured"])
        self.assertTrue(rag["generation_configured"])
        self.assertEqual(rag["generation_model"], app_module.GROQ_LLM_MODEL)
        self.assertNotIn("test-configured-key", response.text)


class PredictionGuidanceTests(unittest.TestCase):
    def test_local_category_guidance_preserves_context_and_citations(self):
        from services import knowledge_service
        anchor = knowledge_service.retrieve_condition_knowledge("Anxiety")[0]
        with patch.object(rag_service, "retrieve_knowledge", return_value=copy.deepcopy(SOURCE_CHUNKS)), \
             patch.object(rag_service, "retrieve_condition_knowledge", return_value=[anchor]):
            result = rag_service.generate_guidance(
                {"prediction": "Anxiety"}, user_text="I cannot sleep", api_key=""
            )
        self.assertIn("professional assessment considers persistence", result["ai_response"])
        self.assertIn("Keep a regular sleep schedule", result["ai_response"])
        self.assertIn("### Steps to consider", result["ai_response"])
        self.assertEqual(len(result["rag"]["sources"]), 3)
        for source in result["rag"]["sources"]:
            self.assertIn(f"#rag-source-{source['id']}", result["ai_response"])

    def test_all_six_predictions_have_distinct_cited_local_guidance(self):
        from services import knowledge_service
        answers = []
        with patch.object(knowledge_service, "VECTOR_RAG_ENABLED", False), patch("groq.Groq") as provider:
            for condition, filename in knowledge_service.CONDITION_SOURCES.items():
                with self.subTest(condition=condition):
                    result = rag_service.generate_guidance({"prediction": condition}, api_key="")
                    self.assertEqual(result["rag"]["mode"], "local")
                    self.assertEqual(result["rag"]["sources"][0]["source"], filename)
                    self.assertIn("### Steps to consider", result["ai_response"])
                    self.assertIn("### Finding support", result["ai_response"])
                    self.assertIn("#rag-source-S1", result["ai_response"])
                    self.assertIn(condition, result["ai_response"])
                    answers.append(result["ai_response"])
        self.assertEqual(len(set(answers)), 6)
        provider.assert_not_called()

    def test_unmatched_disclosure_gets_honest_category_education(self):
        from services import knowledge_service
        with patch.object(knowledge_service, "VECTOR_RAG_ENABLED", False):
            result = rag_service.generate_guidance({"prediction": "Anxiety"}, user_text="quantum neutrino", api_key="")
        self.assertEqual(result["rag"]["retrieval_mode"], "category")
        self.assertFalse(result["rag"]["context_matched"])
        self.assertIn("did not cover your specific concern", result["ai_response"])
        self.assertEqual(result["rag"]["sources"][0]["source"], "03_anxiety_who.md")

    def test_generated_observations_must_cite_category_reference(self):
        draft = structured_guidance()
        draft["observations"][0]["source_ids"] = ["S2"]
        with self.assertRaises(ValueError):
            rag_service._validate_draft(json.dumps(draft), {"S1", "S2"}, required_source="S1")

    def test_category_background_and_care_advice_stay_faithful_to_source(self):
        from services import knowledge_service
        anchor = knowledge_service.retrieve_condition_knowledge("Anxiety")[0]
        draft = structured_guidance()
        draft["observations"][0]["text"] = "The label proves a confirmed diagnosis."
        draft["support"]["text"] = "Your symptoms have affected your work for ten years."
        draft["support"]["source_ids"] = ["S1"]
        with patch.object(rag_service, "retrieve_knowledge", return_value=[anchor]), \
             patch("groq.Groq") as provider:
            provider.return_value.__enter__.return_value.chat.completions.create.return_value = completion(json.dumps(draft))
            result = rag_service.generate_guidance({"prediction": "Anxiety"}, api_key="test-key")
        self.assertEqual(result["rag"]["mode"], "generated")
        self.assertNotIn("confirmed diagnosis", result["ai_response"])
        self.assertNotIn("ten years", result["ai_response"])
        self.assertIn("professional assessment considers persistence", result["ai_response"])
        self.assertIn("Effective treatment is available", result["ai_response"])

    def test_heart_racing_does_not_prefer_bipolar_thoughts(self):
        from services import knowledge_service
        with patch.object(knowledge_service, "VECTOR_RAG_ENABLED", False):
            results = knowledge_service.retrieve_knowledge("Anxiety", user_text="My heart is racing and I worry all day.")
        self.assertEqual(results[0]["source"], "03_anxiety_who.md")


if __name__ == "__main__":
    unittest.main()
