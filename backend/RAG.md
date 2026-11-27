# RAG operations guide

The guidance pipeline combines a researched educational guide for the predicted category with relevant excerpts found using the written reflection and voice transcript. Category background and professional-support guidance stay faithful to the checked guide; Groq personalizes the practical steps with citations. The screening label is never treated as a diagnosis.

The six category guides were checked against the following publisher pages on **14 October 2026**. They contain paraphrased background, practical next steps, and when to seek support, plus explicit limits on interpreting this project's labels. This source check is not a clinical review or validation of the screening models.

| Prediction | Reference |
| --- | --- |
| Normal | [NIMH: Caring for Your Mental Health](https://www.nimh.nih.gov/health/topics/caring-for-your-mental-health) |
| Stress | [WHO: Stress](https://www.who.int/news-room/questions-and-answers/item/stress) |
| Anxiety | [WHO: Anxiety disorders](https://www.who.int/news-room/fact-sheets/detail/anxiety-disorders) |
| Highly Depressed | [WHO: Depression](https://www.who.int/news-room/fact-sheets/detail/depression) |
| Bipolar | [NIMH: Bipolar Disorder](https://www.nimh.nih.gov/health/publications/bipolar-disorder) |
| Personality Disorder | [MedlinePlus: Personality Disorders](https://medlineplus.gov/personalitydisorders.html) |

## Configuration

Set these values in `backend/.env` (never commit credentials):

```dotenv
GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-20b
GROQ_FALLBACK_MODEL=
RAG_TIMEOUT_SECONDS=20
ENABLE_VECTOR_RAG=false
RAG_ALLOW_MODEL_DOWNLOAD=false
```

- A blank key keeps guidance local. Whisper transcription still needs a key.
- `GROQ_MODEL` must be available to the configured Groq account. GPT-OSS 20B/120B use Groq's strict JSON schema mode; other configured models use JSON object mode. Both receive the same local structure and citation checks. See [Groq's structured output documentation](https://console.groq.com/docs/structured-outputs).
- An optional `GROQ_FALLBACK_MODEL` is attempted only for a model-specific error or an invalid generated response. Authentication, quota, network, and timeout failures immediately use local excerpts. SDK automatic retries are disabled. Model attempts share the configured request timeout budget, clamped to 3–45 seconds; network timeouts are not an absolute end-to-end deadline.
- `ENABLE_VECTOR_RAG=true` enables MiniLM semantic reranking with ChromaDB. Cached weights are used unless `RAG_ALLOW_MODEL_DOWNLOAD=true`. A missing cache or unavailable vector backend falls back to local search. Restart the backend after correcting a vector initialization failure.

The configuration is read at process startup. Restart the backend after editing `.env`. Health checks do not download or initialize embedding models.

## Retrieval and source maintenance

The local search index uses BM25, heading relevance, and a small vocabulary bridge for everyday terms. Personal-context sources must match the reflection/transcript. Technical model documents are excluded from ordinary wellbeing searches. Separately, each supported category receives its own educational reference, so every prediction has relevant background even when input matching is unsuccessful. Contextual ranking uses the label only as a small hint. With no written/spoken input, the label supplies a general educational query. This is an English-language library; unsupported wording or languages may not match personal-context sources.

Markdown is split at headings and paragraph boundaries into excerpts of at most 1,400 characters. Results are ranked, limited to the requested count (at most five), and deduplicated by source and content. Generation uses the category guide and up to two additional distinct sources, within a 6,000-character context budget. Search scores are relevance scores, not medical probabilities. Generated observations must cite the category reference.

Documents can use this metadata header:

```text
TITLE: A clear source title
SOURCE_ORG: Publisher or project author
SOURCE_URL: https://publisher.example/specific-source
TOPIC: topic

# Topic heading
Curated summary text.
```

Use original source URLs for references. External pages are linked for review, not fetched during an assessment. Changes to local content invalidate the cached index automatically; vector synchronization updates changed chunks and removes stale chunks from the current collection. Existing legacy collections are left intact. The six category guides were refreshed as documented above; other library documents retain their previous content and require separate review before clinical use.

## API and UI

`POST /api/analyze/multimodal` retains `ai_response` and adds `rag`:

```json
{
  "mode": "generated",
  "retrieval_mode": "hybrid",
  "generation_reason": null,
  "citations_validated": true,
  "context_matched": true,
  "model": "openai/gpt-oss-20b",
  "sources": [
    {
      "id": "S1",
      "source": "14_sleep_and_mental_health_nih.md",
      "title": "Sleep and mental-health support",
      "section": "Sleep",
      "organization": "National Heart, Lung, and Blood Institute (NIH)",
      "url": "https://www.nhlbi.nih.gov/health/sleep-deprivation/health-effects",
      "excerpt": "The actual library excerpt supplied as context."
    }
  ]
}
```

Modes are `generated`, `local`, `unavailable`, and `crisis`. Responses expose only sources actually cited. Local mode assembles the category guide's researched background, steps, and support advice, with additional contextual excerpts where available. These are not verbatim quotations from the linked publishers. If the specific concern is not covered, `context_matched=false` and the UI identifies the response as general category information. If neither a category guide nor contextual evidence exists, no provider call is made and guidance is explicitly unavailable. Crisis safeguards bypass both retrieval and generation in favor of immediate human support.

The UI links citations such as `[S1](#rag-source-S1)` to expandable source summaries. Publisher links are restricted to HTTPS. Model-created links are accepted only if they match a returned source; remote images and raw HTML are suppressed.

`GET /api/health` reports document/chunk counts, actual local retrieval readiness, vector status, and whether generation is configured. Configured credentials do not establish provider availability. A usable lexical fallback remains ready when vectors are unavailable.

## Verification

From `backend`:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use temporary knowledge libraries and mocked providers to cover input relevance, source bounds, index refresh, vector failures, structured responses, citation failures, provider fallback, and crisis bypass without external calls.

From `frontend`:

```powershell
npm.cmd run build
```

## Limits

Citation validation confirms that every generated item references an excerpt supplied to the model. It does **not** prove that a claim follows from that source or is clinically correct. Structured output and prompt isolation reduce failures but cannot guarantee resistance to prompt injection. The library and generated guidance require expert review before clinical use.

Reflections and transcripts are sent to Groq when live generation is enabled. They are not stored in the knowledge index or application logs by this pipeline. Source summaries and embeddings remain local. Logging reports sanitized failure types, without provider exception bodies, keys, or reflection text.
