"""Retrieval behavior tests; no provider access, embedding downloads or credentials."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from services import knowledge_service as knowledge


class FakeCollection:
    def __init__(self):
        self.documents = {}
        self.metadata = {"hnsw:space": "cosine"}
        self.deleted = []

    def get(self):
        return {"ids": list(self.documents)}

    def upsert(self, ids, documents, **_kwargs):
        self.documents.update(zip(ids, documents))

    def delete(self, ids):
        self.deleted.extend(ids)
        for item in ids:
            self.documents.pop(item, None)

    def modify(self, metadata):
        if "hnsw:space" in metadata:
            raise ValueError("Cannot modify the existing distance function")
        self.metadata = metadata

    def query(self, **_kwargs):
        ids = list(self.documents)
        return {"ids": [ids], "distances": [[0.1] * len(ids)]}


class FakeEmbedder:
    def encode(self, documents, **_kwargs):
        return [[0.1, 0.2, 0.3] for _document in documents]


class KnowledgeServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.patcher = patch.multiple(
            knowledge, KB_DIR=self.directory, CHROMA_DIR=self.directory / "vectors",
            VECTOR_RAG_ENABLED=False, _index=None, _vector_state=None,
            _vector_failure_key=None, _embedding_model=None, _embedding_model_name=None,
            RAG_ALLOW_MODEL_DOWNLOAD=False,
        )
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def document(
        self, name, title, body, url="https://www.nimh.nih.gov/health/topics",
        evidence_role="clinical_education", modality="general",
    ):
        path = self.directory / name
        path.write_text(
            f"TITLE: {title}\nSOURCE_ORG: NIMH\nSOURCE_URL: {url}\nTOPIC: education\n"
            f"EVIDENCE_ROLE: {evidence_role}\nMODALITY: {modality}\n\n{body}\n",
            encoding="utf-8",
        )
        return path

    def test_user_query_overrides_condition_and_voice_is_searched(self):
        self.document("sleep.md", "Sleep support", "# Sleep\nConsistent sleep supports rest and recovery.")
        self.document("anxiety.md", "Anxiety", "# Anxiety\nAnxiety and persistent worry warrant assessment.")
        result = knowledge.retrieve_knowledge("Anxiety", user_text="I cannot sleep at night", top_k=1)
        self.assertEqual(result[0]["source"], "sleep.md")
        result = knowledge.retrieve_knowledge("Anxiety", voice_transcript="I cannot sleep at night", top_k=1)
        self.assertEqual(result[0]["source"], "sleep.md")
        self.assertEqual(result[0]["id"], "S1")
        self.assertEqual(result[0]["title"], "Sleep support")
        self.assertEqual(result[0]["section"], "Sleep")
        self.assertEqual(result[0]["url"], "https://www.nimh.nih.gov/health/topics")
        self.assertEqual(result[0]["organization"], "NIMH")
        self.assertEqual(result[0]["retrieval_method"], "lexical")
        self.assertGreater(result[0]["score"], 0)
        self.assertNotIn("SOURCE_URL", result[0]["content"])

    def test_written_text_and_transcript_both_contribute(self):
        self.document("sleep.md", "Sleep", "# Sleep\nA consistent sleep schedule supports rest.")
        self.document("anxiety.md", "Anxiety", "# Anxiety\nAnxiety and persistent worry warrant assessment.")
        results = knowledge.retrieve_knowledge("Normal", user_text="sleep", voice_transcript="anxiety")
        self.assertEqual({item["source"] for item in results}, {"sleep.md", "anxiety.md"})

    def test_condition_is_only_fallback_for_empty_input(self):
        self.document("anxiety.md", "Anxiety", "# Anxiety\nPersistent anxiety and worry.")
        self.assertTrue(knowledge.retrieve_knowledge("Anxiety"))
        self.assertEqual(knowledge.retrieve_knowledge("Anxiety", user_text="quartz spaceship pizza"), [])
        self.assertEqual(knowledge.retrieve_knowledge("Anxiety", user_text="I feel very"), [])
        self.assertEqual(knowledge.retrieve_knowledge("Unrecognized"), [])

    def test_positive_everyday_wording_retrieves_wellbeing(self):
        self.document("wellbeing.md", "Mental wellbeing", "# Wellbeing\nSupportive routines and connection support wellbeing.")
        for wording in ("I feel okay", "I am fine", "I am happy", "I feel well"):
            with self.subTest(wording=wording):
                results = knowledge.retrieve_knowledge("Normal", user_text=wording)
                self.assertEqual(results[0]["source"], "wellbeing.md")

    def test_boundaries_source_diversity_and_duplicate_evidence(self):
        content = "Sleep routines support rest. " * 150
        self.document("sleep.md", "Sleep support", f"# Sleep\n{content}\n## Duration\nSleep duration matters.")
        self.document("other.md", "Other sleep advice", "# Sleep advice\nA regular sleep schedule supports rest.")
        self.document("duplicate.md", "Duplicate sleep advice", "# Sleep advice\nA regular sleep schedule supports rest.")
        results = knowledge.retrieve_knowledge("Normal", top_k=99, user_text="sleep")
        self.assertEqual(len(results), 2)
        self.assertEqual(len({item["source"] for item in results}), 2)
        self.assertTrue(all(len(item["content"]) <= knowledge.MAX_CHUNK_CHARS for item in results))
        index = knowledge._load_index()
        self.assertGreater(len(index.chunks), 3)
        self.assertTrue(any(chunk.section == "Sleep / Duration" for chunk in index.chunks))
        self.assertTrue(all(len(chunk.content) <= knowledge.MAX_CHUNK_CHARS for chunk in index.chunks))
        self.assertEqual(knowledge.retrieve_knowledge("Normal", top_k=0, user_text="sleep"), [])
        self.assertEqual(knowledge.retrieve_knowledge("Normal", top_k=-2, user_text="sleep"), [])

    def test_top_k_cap_and_citation_order(self):
        for number in range(8):
            self.document(f"sleep{number}.md", f"Sleep {number}", f"# Sleep\nSleep schedule example number {number}.")
        results = knowledge.retrieve_knowledge("Normal", top_k=100, user_text="sleep")
        self.assertEqual(len(results), knowledge.MAX_TOP_K)
        self.assertEqual([item["id"] for item in results], ["S1", "S2", "S3", "S4", "S5"])

    def test_content_fingerprint_detects_edits_additions_and_deletions(self):
        path = self.document("one.md", "Sleep", "# Sleep\nSleep routines matter.")
        self.assertEqual(knowledge.get_rag_status()["documents"], 1)
        self.assertTrue(knowledge.retrieve_knowledge("Normal", user_text="sleep"))
        path.write_text("TITLE: Anxiety\n\n# Anxiety\nPersistent anxiety and worry.\n", encoding="utf-8")
        self.assertEqual(knowledge.retrieve_knowledge("Normal", user_text="sleep"), [])
        self.assertTrue(knowledge.retrieve_knowledge("Normal", user_text="anxiety"))
        self.document("two.md", "Sleep", "# Sleep\nA consistent sleep schedule.")
        self.assertEqual(knowledge.get_rag_status()["documents"], 2)
        path.unlink()
        self.assertEqual(knowledge.get_rag_status()["documents"], 1)
        self.assertEqual(knowledge.retrieve_knowledge("Normal", user_text="anxiety"), [])

    def test_health_does_not_initialize_embeddings(self):
        self.document("sleep.md", "Sleep", "# Sleep\nSleep routines support rest.")
        with patch.object(knowledge, "VECTOR_RAG_ENABLED", True), patch.object(knowledge, "_vector_scores") as vectors:
            status = knowledge.get_rag_status()
        vectors.assert_not_called()
        self.assertTrue(status["ready"])
        self.assertEqual(status["vector_status"], "not_initialized")
        self.assertEqual(status["mode"], "lexical")

    def test_empty_corpus_and_untrusted_urls(self):
        self.assertFalse(knowledge.get_rag_status()["ready"])
        self.assertEqual(knowledge.retrieve_knowledge("Anxiety"), [])
        for number, url in enumerate(("javascript:alert(1)", "http://example.com", "https://user:secret@example.com")):
            self.document(f"sleep{number}.md", "Sleep", f"# Sleep\nSleep routine {number}.", url=url)
        self.assertTrue(all(item["url"] is None for item in knowledge.retrieve_knowledge("Normal", user_text="sleep")))

    def test_vector_failure_is_cached_and_lexical_results_remain_available(self):
        self.document("sleep.md", "Sleep", "# Sleep\nSleep routines support rest.")
        constructor = Mock(side_effect=RuntimeError("sensitive provider token and user details"))
        with patch.object(knowledge, "VECTOR_RAG_ENABLED", True), patch.dict("sys.modules", {
            "chromadb": SimpleNamespace(),
            "sentence_transformers": SimpleNamespace(SentenceTransformer=constructor),
        }):
            for _ in range(2):
                results = knowledge.retrieve_knowledge("Normal", user_text="sleep")
                self.assertEqual(results[0]["retrieval_method"], "lexical")
            status = knowledge.get_rag_status()
        constructor.assert_called_once()
        self.assertTrue(constructor.call_args.kwargs["local_files_only"])
        self.assertTrue(status["ready"])
        self.assertEqual(status["vector_status"], "unavailable")
        self.assertNotIn("sensitive", str(status))
        self.assertNotIn(str(self.directory), str(status))

    def test_vector_rebuild_removes_stale_content_and_init_is_concurrent_safe(self):
        obsolete = self.document("old.md", "Sleep", "# Sleep\nSleep routines support rest.")
        self.document("stay.md", "Sleep habits", "# Sleep\nA regular sleep schedule supports rest.")
        collection = FakeCollection()
        constructor = Mock(return_value=FakeEmbedder())
        client = SimpleNamespace(get_or_create_collection=Mock(return_value=collection))
        with patch.object(knowledge, "VECTOR_RAG_ENABLED", True), patch.dict("sys.modules", {
            "chromadb": SimpleNamespace(PersistentClient=Mock(return_value=client)),
            "sentence_transformers": SimpleNamespace(SentenceTransformer=constructor),
        }):
            with ThreadPoolExecutor(max_workers=4) as workers:
                responses = list(workers.map(lambda _: knowledge.retrieve_knowledge("Normal", user_text="sleep"), range(4)))
            self.assertTrue(all(response[0]["retrieval_method"] == "hybrid" for response in responses))
            constructor.assert_called_once()
            old_ids = set(collection.documents)
            obsolete.unlink()
            self.document("stay.md", "Sleep habits", "# Sleep\nUpdated sleep information.")
            self.assertEqual(knowledge.get_rag_status()["vector_status"], "stale")
            results = knowledge.retrieve_knowledge("Normal", user_text="sleep")
            self.assertEqual([item["source"] for item in results], ["stay.md"])
            self.assertFalse(old_ids & set(collection.documents))
            self.assertEqual(set(collection.deleted), old_ids)
            self.assertEqual(knowledge.get_rag_status()["vector_status"], "ready")

    def test_embedding_model_change_uses_separate_collection_and_rebuilds(self):
        self.document("sleep.md", "Sleep", "# Sleep\nSleep routines support rest.")
        constructor = Mock(return_value=FakeEmbedder())
        collections = {}

        def get_collection(name, **_kwargs):
            return collections.setdefault(name, FakeCollection())

        client = SimpleNamespace(get_or_create_collection=Mock(side_effect=get_collection))
        with patch.object(knowledge, "VECTOR_RAG_ENABLED", True), patch.dict("sys.modules", {
            "chromadb": SimpleNamespace(PersistentClient=Mock(return_value=client)),
            "sentence_transformers": SimpleNamespace(SentenceTransformer=constructor),
        }):
            knowledge.retrieve_knowledge("Normal", user_text="sleep")
            with patch.object(knowledge, "EMBEDDING_MODEL_NAME", "a-different-embedding-model"):
                results = knowledge.retrieve_knowledge("Normal", user_text="sleep")
                self.assertEqual(results[0]["retrieval_method"], "hybrid")
                self.assertEqual(knowledge.get_rag_status()["vector_status"], "ready")
        self.assertEqual(constructor.call_count, 2)
        self.assertEqual(len(collections), 2)
        self.assertTrue(all(collection.documents for collection in collections.values()))
        self.assertEqual(len({collection.metadata["embedding_model"] for collection in collections.values()}), 2)

    def test_project_corpus_prioritizes_specific_sleep_topic(self):
        project_kb = Path(knowledge.__file__).resolve().parent.parent / "knowledge_base"
        with patch.object(knowledge, "KB_DIR", project_kb):
            result = knowledge.retrieve_knowledge("Anxiety", top_k=1, user_text="I cannot sleep at night and wake up exhausted")
            self.assertEqual(result[0]["source"], "14_sleep_and_mental_health_nih.md")

    def test_project_hopelessness_and_loneliness_retrieve_clinical_support(self):
        project_kb = Path(knowledge.__file__).resolve().parent.parent / "knowledge_base"
        with patch.object(knowledge, "KB_DIR", project_kb):
            results = knowledge.retrieve_knowledge("Highly Depressed", user_text="I am feeling hopeless and lonely.")
            self.assertTrue(results)
            self.assertTrue({item["source"] for item in results} & {
                "05_depression_who.md", "11_when_to_seek_help_nimh.md",
            })
            self.assertTrue(all(item["modality"] == "general" for item in results))
            self.assertTrue(all(item["evidence_role"] not in knowledge._TECHNICAL_ROLES for item in results))
            lonely = knowledge.retrieve_knowledge("Normal", user_text="I feel lonely")
            self.assertEqual(lonely[0]["source"], "01_normal_wellbeing_and_screening.md")

    def test_project_sadness_after_bereavement_does_not_retrieve_architecture(self):
        project_kb = Path(knowledge.__file__).resolve().parent.parent / "knowledge_base"
        with patch.object(knowledge, "KB_DIR", project_kb):
            results = knowledge.retrieve_knowledge("Highly Depressed", user_text="I am sad after my friend died.")
            self.assertTrue(results)
            self.assertTrue(all(item["modality"] == "general" for item in results))
            self.assertTrue(all(item["evidence_role"] not in knowledge._TECHNICAL_ROLES for item in results))
            self.assertTrue({item["source"] for item in results} & {
                "01_normal_wellbeing_and_screening.md", "05_depression_who.md", "11_when_to_seek_help_nimh.md",
            })

    def test_hearing_voices_is_not_a_voice_pipeline_question(self):
        project_kb = Path(knowledge.__file__).resolve().parent.parent / "knowledge_base"
        with patch.object(knowledge, "KB_DIR", project_kb):
            for inputs in ({"user_text": "I hear voices that nobody else hears."},
                           {"voice_transcript": "I hear voices that nobody else hears."}):
                with self.subTest(inputs=inputs):
                    # The current corpus has no matching clinical evidence for this disclosure.
                    self.assertEqual(knowledge.retrieve_knowledge("Anxiety", **inputs), [])
            results = knowledge.retrieve_knowledge("Normal", user_text="How does the voice model use Whisper transcription?")
            self.assertIn("18_voice_whisper_semantic_role.md", {item["source"] for item in results})
            self.assertEqual(knowledge.get_rag_status()["documents"], 21)

    def test_role_and_modality_exclude_technical_documents_for_wellbeing(self):
        self.document("clinical.md", "Sadness", "# Sadness\nPersistent sadness warrants support.")
        self.document("implementation.md", "Sadness model", "# Sadness\nModel sadness classification after screening.",
                      evidence_role="implementation_constraint")
        self.document("face.md", "Sadness expression", "# Sadness\nFacial sadness interpretation.", modality="face")
        self.document("label.md", "Sadness project label", "# Sadness\nA sadness screening label.",
                      evidence_role="project_label_interpretation")
        index = knowledge._load_index()
        with patch.object(knowledge, "_vector_scores", return_value={chunk.key: 1.0 for chunk in index.chunks}):
            results = knowledge.retrieve_knowledge("Normal", user_text="I feel sad after work")
        self.assertEqual([item["source"] for item in results], ["clinical.md"])
        technical = knowledge.retrieve_knowledge("Normal", user_text="How does the face model interpret sadness?", top_k=5)
        self.assertIn("implementation.md", {item["source"] for item in technical})
        self.assertIn("face.md", {item["source"] for item in technical})

    def test_condition_fallback_does_not_implicitly_request_technical_evidence(self):
        self.document("wellbeing.md", "Wellbeing", "# Wellbeing\nMental wellbeing and supportive habits.")
        self.document("implementation.md", "Screening wellbeing model", "# Screening\nMental wellbeing screening model habits.",
                      evidence_role="implementation_constraint")
        results = knowledge.retrieve_knowledge("Normal")
        self.assertEqual([item["source"] for item in results], ["wellbeing.md"])


if __name__ == "__main__":
    unittest.main()
