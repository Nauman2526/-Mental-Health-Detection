"""Local evidence retrieval with optional, lazily initialized semantic reranking.

The lexical index is dependency-free and remains usable without model downloads,
provider credentials or a vector database. User text and transcripts drive search;
the screening label is only a small ranking prior or an empty-input fallback.
"""

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
from threading import RLock
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit


KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"
CHROMA_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
EMBEDDING_MODEL_NAME = os.getenv(
    "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
VECTOR_RAG_ENABLED = os.getenv("ENABLE_VECTOR_RAG", "false").strip().lower() in {
    "1", "true", "yes"
}
RAG_ALLOW_MODEL_DOWNLOAD = os.getenv("RAG_ALLOW_MODEL_DOWNLOAD", "false").strip().lower() in {
    "1", "true", "yes"
}
MAX_TOP_K = 5
MAX_CHUNK_CHARS = 1400
MAX_QUERY_CHARS = 6000
_COLLECTION_NAME = "mental_health_knowledge_base_v3"

CONDITION_QUERIES = {
    "Normal": "mental wellbeing screening supportive habits",
    "Stress": "stress coping relaxation",
    "Anxiety": "anxiety worry cognitive behavioural therapy",
    "Highly Depressed": "depression low mood hopelessness professional support",
    "Depression": "depression low mood professional support",
    "Bipolar": "bipolar episodes professional assessment",
    "Personality Disorder": "personality disorders psychotherapy support",
}

# Each supported prediction has an explicit educational reference. Personal
# context is retrieved separately so a classifier label cannot rewrite a disclosure.
CONDITION_SOURCES = {
    "Normal": "01_normal_wellbeing_and_screening.md",
    "Stress": "02_stress_who.md",
    "Anxiety": "03_anxiety_who.md",
    "Highly Depressed": "05_depression_who.md",
    "Bipolar": "07_bipolar_nimh.md",
    "Personality Disorder": "08_personality_disorders_medlineplus.md",
}

_STOP_WORDS = frozenset("""
    a an and are as at be been being but by can cannot cant could did do does
    doing dont for from get got had has have having he her here hers him his
    how i id if ill im in into is isnt it its ive just like me mine more most
    much my myself need of on one or our ours out please really s she should
    so some than that the their them then there these they this those through
    to too us very want was we were what when where which while who why will
    with would you your yours feel feeling felt help about all also any
    after before during each even every other another however although because
    until since still now today lately recently sometimes something anything
    usually often else nobody someone anyone day days
""".split())

# A small, explicit vocabulary bridge supports everyday wording without a model.
_ALIASES = {
    "anxious": "anxiety", "depressed": "depression", "depressive": "depression",
    "insomnia": "sleep", "sleepless": "sleep", "sleeping": "sleep",
    "asleep": "sleep", "sleeplessness": "sleep", "worried": "worry",
    "worries": "worry", "worrying": "worry", "stressed": "stress",
    "stressful": "stress", "overwhelmed": "stress", "exhausted": "fatigue",
    "tired": "fatigue", "tiredness": "fatigue", "sad": "sadness",
    "hopeless": "hopelessness", "lonely": "connection", "loneliness": "connection",
    "contact": "connection", "connected": "connection",
    "grieving": "grief", "bereavement": "grief", "bereaved": "grief",
    "angry": "anger", "counseling": "counselling", "counselor": "counselling",
    "counsellor": "counselling", "behavioural": "behavioral",
    "behaviour": "behavior", "exercising": "activity", "exercise": "activity",
    "okay": "wellbeing", "fine": "wellbeing", "happy": "wellbeing", "well": "wellbeing",
    "breathing": "breathing", "grounding": "grounding",
}
_TECHNICAL_ROLES = frozenset({
    "implementation_constraint", "modality_interpretation", "modality_quality",
    "project_label_interpretation",
})
_TECHNICAL_MODALITIES = frozenset({"face", "voice", "text", "fusion"})


def _allows_technical_evidence(query: str) -> bool:
    """Architecture notes answer questions about the tool, not symptom disclosures.

    In particular, hearing voices must never become a request for speech-model
    documentation merely because the same word appears in a modality name.
    """
    explicit = re.search(
        r"\b(?:models?|classifiers?|classification|algorithms?|architecture|rag|"
        r"roberta|whisper|multimodal|inference|fusion|screening|predictions?|"
        r"confidence\s+scores?|speech[ -]to[ -]text)\b",
        query, re.IGNORECASE,
    )
    if explicit:
        return True
    modality = re.search(r"\b(?:face|facial|voice|text|audio|transcription)\b", query, re.IGNORECASE)
    interpretation = re.search(
        r"\b(?:interpretation|interpret|reliability|reliable|accuracy|accurate|"
        r"quality|pipeline|outputs?|scores?|results?|analysis|analyze|analyse|"
        r"classification)\b", query, re.IGNORECASE,
    )
    return bool(modality and interpretation)


def _tokens(text: str) -> List[str]:
    result = []
    text = re.sub(r"\bheart\s+(?:(?:is|keeps|was)\s+)?(?:racing|pounding)\b", "palpitations", text, flags=re.I)
    for word in re.findall(r"[a-z]+(?:['\u2019][a-z]+)?", text.lower()):
        word = word.replace("'", "").replace("\u2019", "")
        if word in _STOP_WORDS or len(word) < 3:
            continue
        word = _ALIASES.get(word, word)
        if word.endswith("ies") and len(word) > 5:
            word = word[:-3] + "y"
        elif word.endswith("s") and len(word) > 4 and not word.endswith(("ss", "is", "ous")):
            word = word[:-1]
        result.append(word)
    return result


@dataclass(frozen=True)
class _Chunk:
    key: str
    source: str
    title: str
    section: str
    url: Optional[str]
    source_org: str
    evidence_role: str
    modality: str
    content: str
    heading_terms: frozenset
    counts: Counter
    length: int


@dataclass(frozen=True)
class _Index:
    fingerprint: str
    chunks: Tuple[_Chunk, ...]
    documents: int
    idf: Dict[str, float]
    average_length: float
    reason: Optional[str] = None


@dataclass(frozen=True)
class _VectorState:
    key: Tuple[str, str, str]
    collection: Any
    model: Any


_index: Optional[_Index] = None
_index_lock = RLock()
_vector_lock = RLock()
_vector_state: Optional[_VectorState] = None
_vector_failure_key: Optional[Tuple[str, str, str]] = None
_embedding_model = None
_embedding_model_name = None


def _safe_url(value: str) -> Optional[str]:
    value = value.strip().rstrip(".,;>")
    try:
        parsed = urlsplit(value)
        if (parsed.scheme == "https" and parsed.hostname and not parsed.username
                and not parsed.password and not any(char.isspace() for char in value)):
            return value
    except ValueError:
        pass
    return None


def _split_section(content: str) -> List[str]:
    """Keep paragraphs together where possible and split long ones at word bounds."""
    chunks = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", content.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if current and len(current) + len(paragraph) + 2 <= MAX_CHUNK_CHARS:
            current += "\n\n" + paragraph
            continue
        if current:
            chunks.append(current)
            current = ""
        while len(paragraph) > MAX_CHUNK_CHARS:
            split = paragraph.rfind(" ", 0, MAX_CHUNK_CHARS + 1)
            if split < MAX_CHUNK_CHARS // 2:
                split = MAX_CHUNK_CHARS
            chunks.append(paragraph[:split].strip())
            paragraph = paragraph[split:].strip()
        current = paragraph
    if current:
        chunks.append(current)
    return chunks


def _parse_document(filename: str, raw: str) -> List[_Chunk]:
    metadata = {}
    lines = raw.lstrip("\ufeff").splitlines()
    body_start = 0
    for index, line in enumerate(lines):
        match = re.match(r"^([A-Z][A-Z_]+):\s*(.*)$", line)
        if match:
            metadata[match.group(1)] = match.group(2).strip()
        elif line.strip():
            body_start = index
            break
    else:
        return []

    title = metadata.get("TITLE") or next(
        (line.lstrip("# ").strip() for line in lines[body_start:] if line.startswith("# ")),
        Path(filename).stem.replace("_", " "),
    )
    primary_url = metadata.get("SOURCE_URL", "")
    if not primary_url:
        match = re.search(r"https://[^\s<>)\]]+", raw)
        primary_url = match.group(0) if match else ""
    url = _safe_url(primary_url)

    sections = []
    headings = {}
    section_title = title
    section_lines = []
    for line in lines[body_start:]:
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if heading:
            if any(item.strip() for item in section_lines):
                sections.append((section_title, "\n".join(section_lines)))
            level = len(heading.group(1))
            headings = {depth: text for depth, text in headings.items() if depth < level}
            headings[level] = heading.group(2)
            section_title = " / ".join(headings[depth] for depth in sorted(headings))
            section_lines = []
        else:
            section_lines.append(line)
    if any(item.strip() for item in section_lines):
        sections.append((section_title, "\n".join(section_lines)))

    chunks = []
    for section, body in sections:
        for content in _split_section(body):
            # Titles and headings get additional weight, without returning metadata as evidence.
            words = _tokens(content) + _tokens(title) * 2 + _tokens(section) * 2
            words += _tokens(metadata.get("TOPIC", ""))
            if not words:
                continue
            key = hashlib.sha256(
                (filename + "\0" + section + "\0" + content).encode("utf-8")
            ).hexdigest()
            chunks.append(_Chunk(
                key=key, source=filename, title=title, section=section, url=url,
                source_org=metadata.get("SOURCE_ORG", ""),
                evidence_role=metadata.get("EVIDENCE_ROLE", "").casefold(),
                modality=metadata.get("MODALITY", "general").casefold(), content=content,
                heading_terms=frozenset(_tokens(title + " " + section)),
                counts=Counter(words), length=len(words),
            ))
    return chunks


def _load_index() -> _Index:
    """Content fingerprints detect additions, edits and removals, including same-size edits."""
    global _index
    with _index_lock:
        digest = hashlib.sha256(str(KB_DIR.resolve()).encode("utf-8"))
        documents = []
        read_error = False
        try:
            files = sorted(KB_DIR.glob("*.md"))
        except OSError:
            files = []
            read_error = True
        for path in files:
            try:
                data = path.read_bytes()
                raw = data.decode("utf-8-sig")
            except (OSError, UnicodeError):
                read_error = True
                continue
            digest.update(path.name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(data)
            documents.append((path.name, raw))
        digest.update(b"unreadable" if read_error else b"complete")
        fingerprint = digest.hexdigest()
        if _index is not None and _index.fingerprint == fingerprint:
            return _index

        chunks = []
        seen_keys = set()
        count = 0
        for filename, raw in documents:
            document_chunks = _parse_document(filename, raw)
            if document_chunks:
                for chunk in document_chunks:
                    if chunk.key not in seen_keys:
                        chunks.append(chunk)
                        seen_keys.add(chunk.key)
                count += 1
        frequency = Counter(token for chunk in chunks for token in chunk.counts)
        idf = {
            token: math.log(1 + (len(chunks) - total + 0.5) / (total + 0.5))
            for token, total in frequency.items()
        }
        reason = None
        if not chunks:
            reason = "The local knowledge base is empty or unavailable."
        elif read_error:
            reason = "Some local knowledge documents could not be read."
        _index = _Index(
            fingerprint=fingerprint, chunks=tuple(chunks), documents=count, idf=idf,
            average_length=sum(chunk.length for chunk in chunks) / max(len(chunks), 1),
            reason=reason,
        )
        return _index


def _bm25(chunk: _Chunk, query: set, index: _Index) -> float:
    score = 0.0
    normalization = 1.5 * (0.25 + 0.75 * chunk.length / max(index.average_length, 1))
    for term in query:
        frequency = chunk.counts.get(term, 0)
        if frequency:
            score += index.idf.get(term, 0.0) * frequency * 2.5 / (frequency + normalization)
    # A dedicated topic section should outrank a broad document that merely lists
    # several overlapping symptoms. BM25 term-frequency saturation alone loses that signal.
    score += 1.5 * sum(index.idf.get(term, 0.0) for term in query & chunk.heading_terms)
    return score


def _vector_key(index: _Index) -> Tuple[str, str, str]:
    return index.fingerprint, EMBEDDING_MODEL_NAME, str(CHROMA_DIR.resolve())


def _as_lists(embeddings: Any) -> List[List[float]]:
    return embeddings.tolist() if hasattr(embeddings, "tolist") else list(embeddings)


def _vector_scores(index: _Index, query: str, top_k: int) -> Optional[Dict[str, float]]:
    """Serialize model/index initialization; failure never disables lexical search."""
    global _vector_state, _vector_failure_key, _embedding_model, _embedding_model_name
    if not VECTOR_RAG_ENABLED or not index.chunks:
        return None
    key = _vector_key(index)
    with _vector_lock:
        if _vector_failure_key == key:
            return None
        try:
            if _vector_state is None or _vector_state.key != key:
                import chromadb
                from sentence_transformers import SentenceTransformer

                if _embedding_model is None or _embedding_model_name != EMBEDDING_MODEL_NAME:
                    _embedding_model = SentenceTransformer(
                        EMBEDDING_MODEL_NAME,
                        cache_folder=str(KB_DIR.parent / ".cache" / "embeddings"),
                        local_files_only=not RAG_ALLOW_MODEL_DOWNLOAD,
                    )
                    _embedding_model_name = EMBEDDING_MODEL_NAME
                CHROMA_DIR.mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(path=str(CHROMA_DIR))
                collection = client.get_or_create_collection(
                    name=_COLLECTION_NAME + "_" + hashlib.sha256(EMBEDDING_MODEL_NAME.encode("utf-8")).hexdigest()[:12],
                    metadata={"hnsw:space": "cosine", "description": "Curated screening education"},
                    embedding_function=None,
                )
                expected_ids = {chunk.key for chunk in index.chunks}
                existing_ids = set(collection.get().get("ids", []))
                metadata = collection.metadata or {}
                if (metadata.get("content_fingerprint") != index.fingerprint
                        or metadata.get("embedding_model") != EMBEDDING_MODEL_NAME
                        or expected_ids != existing_ids):
                    # Upsert changed content, remove deleted content, then mark the index current.
                    # No query can see a partially rebuilt collection inside this process.
                    batch_size = 64
                    for start in range(0, len(index.chunks), batch_size):
                        batch = index.chunks[start:start + batch_size]
                        embeddings = _as_lists(_embedding_model.encode(
                            [chunk.title + "\n" + chunk.section + "\n" + chunk.content for chunk in batch],
                            normalize_embeddings=True,
                        ))
                        collection.upsert(
                            ids=[chunk.key for chunk in batch],
                            documents=[chunk.content for chunk in batch],
                            embeddings=embeddings,
                            metadatas=[{"source": chunk.source, "section": chunk.section} for chunk in batch],
                        )
                    if existing_ids - expected_ids:
                        collection.delete(ids=sorted(existing_ids - expected_ids))
                    # Chroma rejects immutable HNSW settings even when their value is unchanged.
                    updated_metadata = {name: value for name, value in metadata.items() if not name.startswith("hnsw:")}
                    updated_metadata.update({"content_fingerprint": index.fingerprint, "embedding_model": EMBEDDING_MODEL_NAME})
                    collection.modify(metadata=updated_metadata)
                _vector_state = _VectorState(key, collection, _embedding_model)
                _vector_failure_key = None
            embeddings = _as_lists(_vector_state.model.encode([query], normalize_embeddings=True))
            result = _vector_state.collection.query(
                query_embeddings=embeddings,
                n_results=min(len(index.chunks), max(top_k * 4, 12)),
                include=["distances"],
            )
            ids = (result.get("ids") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
            return {
                chunk_id: max(0.0, min(1.0, 1.0 - float(distance)))
                for chunk_id, distance in zip(ids, distances)
                if distance is not None and math.isfinite(float(distance))
            }
        except Exception:
            # Never expose provider exceptions, user queries, paths or credentials in status/logs.
            _vector_failure_key = key
            return None


def _public_chunk(chunk: _Chunk, score: float, method: str, citation_id: str) -> dict:
    return {
        "id": citation_id, "source": chunk.source, "title": chunk.title,
        "section": chunk.section, "url": chunk.url, "organization": chunk.source_org,
        "evidence_role": chunk.evidence_role, "modality": chunk.modality,
        "content": chunk.content, "score": round(score, 6), "retrieval_method": method,
    }


def retrieve_condition_knowledge(condition: str) -> List[Dict[str, Any]]:
    """Explicitly scoped education for a supported label, never a diagnosis."""
    filename = CONDITION_SOURCES.get(condition)
    if not filename:
        return []
    chunks = [chunk for chunk in _load_index().chunks if chunk.source == filename]
    if not chunks:
        return []
    # The reviewed overview/steps/support guide is a single bounded section.
    result = _public_chunk(chunks[0], 1.0, "category", "S1")
    result["evidence_kind"] = "prediction_background"
    return [result]


def retrieve_knowledge(
    condition: str, top_k: int = 3, user_text: str = "", voice_transcript: str = ""
) -> List[Dict[str, Any]]:
    """Return bounded, source-diverse excerpts with citation IDs and provenance.

    Scores are relevance scores, not probabilities. Semantic results can rerank
    lexical matches; they cannot invent evidence for an unmatched request.
    """
    try:
        limit = max(0, min(MAX_TOP_K, int(top_k)))
    except (TypeError, ValueError, OverflowError):
        limit = 3
    if not limit:
        return []
    index = _load_index()
    if not index.chunks:
        return []
    text = str(user_text or "").strip()[:MAX_QUERY_CHARS]
    transcript = str(voice_transcript or "").strip()[:MAX_QUERY_CHARS]
    supplied_query = "\n".join(part for part in (text, transcript) if part)
    condition_query = CONDITION_QUERIES.get(condition, "")
    query = supplied_query or condition_query
    query_terms = set(_tokens(query)) & index.idf.keys()
    if not query_terms:
        return []
    prior_terms = set(_tokens(condition_query)) if supplied_query else set()
    allow_technical = _allows_technical_evidence(supplied_query)
    scored = []
    for chunk in index.chunks:
        if not allow_technical and (
            chunk.evidence_role in _TECHNICAL_ROLES or chunk.modality in _TECHNICAL_MODALITIES
        ):
            continue
        score = _bm25(chunk, query_terms, index)
        if score > 0:
            # The label never introduces a candidate without a user-query match.
            prior = _bm25(chunk, prior_terms, index)
            scored.append((score * (1 + 0.05 * prior / (1 + prior)), chunk))
    if not scored:
        return []
    vectors = _vector_scores(index, query, limit)
    if vectors is not None:
        scored = [(score * (1 + 0.15 * vectors.get(chunk.key, 0.0)), chunk) for score, chunk in scored]
    scored.sort(key=lambda item: (-item[0], item[1].source, item[1].key))
    results = []
    seen_sources = set()
    seen_content = set()
    for score, chunk in scored:
        normalized_content = " ".join(chunk.content.casefold().split())
        if chunk.source in seen_sources or normalized_content in seen_content:
            continue
        seen_sources.add(chunk.source)
        seen_content.add(normalized_content)
        results.append(_public_chunk(chunk, score, "hybrid" if vectors is not None else "lexical", f"S{len(results) + 1}"))
        if len(results) >= limit:
            break
    return results


def get_rag_status() -> Dict[str, Any]:
    """Read local readiness without importing vector libraries or downloading models."""
    index = _load_index()
    key = _vector_key(index)
    reason = index.reason
    vector_status = "disabled"
    if VECTOR_RAG_ENABLED:
        if _vector_failure_key == key:
            vector_status = "unavailable"
            reason = reason or "Semantic retrieval is unavailable; local search is active."
        elif _vector_state is not None and _vector_state.key == key:
            vector_status = "ready"
        elif _vector_state is not None:
            vector_status = "stale"
        else:
            vector_status = "not_initialized"
    return {
        "ready": bool(index.chunks),
        "mode": "unavailable" if not index.chunks else ("hybrid" if vector_status == "ready" else "lexical"),
        "documents": index.documents,
        "chunks": len(index.chunks),
        "vector_enabled": VECTOR_RAG_ENABLED,
        "vector_status": vector_status,
        "reason": reason,
    }
