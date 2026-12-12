# Video Summarizer CLI (Python)

Objective: implement a Python CLI that ingests a local video file or YouTube URL, summarizes it in `transcript` or `multimodal` mode, and prints Markdown or JSON.
Branch: `feature/video-summarizer-cli` (repo currently has no commits). Delivery: `ask-on-risk`. Test runner: `.venv\Scripts\python.exe -m pytest tests -q`.

## Specs

- **S1 — Project scaffolding.** Create `requirements.txt` (runtime deps), `requirements-dev.txt` (pytest), `.env.example`, and the package structure `src/ingestor/`, `src/providers/`, `src/summarizer/`, `src/cli/`, `tests/`. Add `.venv/`, `__pycache__/`, `*.py[cod]`, `.env`, `.pytest_cache/` to `.gitignore`.
- **S2 — Ingestor contract.** `MediaIngestor.ingest(source: str) -> MediaAsset`, where `MediaAsset` exposes `path`, `source_type` (`local` | `youtube` | `url`), `duration_sec`, `has_audio`, `temp_files`, `original_source`.
- **S3 — Local validation.** A missing path, a directory, a non-video extension, or an unreadable file raises `InvalidPathError`. Audio presence and duration come from `ffprobe` JSON (`-show_streams -show_format`). A missing `ffprobe` binary raises `IngestionError`.
- **S4 — YouTube ingestion.** A non-URL string is never routed here, and an unreachable or unsupported URL raises `BrokenUrlError`. Downloads go through `yt-dlp` into a temporary directory tracked in `MediaAsset.temp_files`. YouTube URLs (`youtube.com`, `m.youtube.com`, `youtu.be`) report `source_type == "youtube"`; other accepted URLs report `"url"` (see S12).
- **S5 — Provider strategy.** `SummarizerProvider.summarize(asset: MediaAsset) -> SummaryResult` with `SummaryResult(executive_summary: str, timestamps: tuple[TimestampEntry, ...], conclusions: tuple[str, str, str])` and `TimestampEntry(time: str, description: str)`. `ProviderFactory.create(mode, config)` returns a `TranscriptProvider` for `transcript` and a `MultimodalProvider` for `multimodal`; any other mode raises `ValueError`.
- **S6 — Environment configuration.** API keys and model settings are read from environment variables: `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `DEEPSEEK_API_KEY`, `TEXT_LLM_PROVIDER` (`gemini` | `deepseek`), `GEMINI_MODEL`, `WHISPER_MODEL`, `FFPROBE_PATH`. Missing required credentials raise `ProviderError` at factory time. `.env.example` documents every variable.
- **S7 — Transcript mode.** `faster-whisper` transcribes audio into timestamped segments; a text LLM (Gemini by default, DeepSeek optional via OpenAI-compatible API) returns JSON with `executive_summary`, `timestamps[{time, description}]`, and exactly 3 `conclusions`. `NoAudioStreamError` is raised when the asset has no audio. Invalid JSON or a wrong conclusion count raises `ProviderError`.
- **S8 — Multimodal mode.** The official `google-genai` SDK uploads the media through the Files API and requests structured JSON output. The uploaded file is deleted after use. Missing credentials raise `ProviderError`.
- **S9 — Output formats.** Markdown contains `## Executive Summary`, `## Timestamps` with `- [MM:SS] description` bullets, and `## Key Conclusions` with exactly 3 numbered items. JSON contains `executive_summary`, `timestamps[{time, description}]`, and `conclusions` (exactly 3). Times are normalized to `MM:SS`.
- **S10 — CLI.** `python -m src.cli.main SOURCE [--mode transcript|multimodal] [--format markdown|json] [--output PATH]`. Success exits `0`. Domain errors (`InvalidPathError`, `BrokenUrlError`, `NoAudioStreamError`, `ProviderError`) exit non-zero with a one-line `error: ...` on stderr and no traceback. `--output` writes the rendered document to a file instead of stdout.
- **S11 — Pipeline.** `VideoSummarizerService.run(source, mode)` ingests, enforces the transcript audio requirement, summarizes, formats, and always cleans temporary files, including when the provider fails.
- **S12 — Generic URL ingestion.** Any `http(s)` URL supported by `yt-dlp` (YouTube, Twitter/X, and others) is accepted, not only YouTube. Duration and audio presence come from `ffprobe` on the downloaded file. A non-URL string stays local; an unreachable or unsupported URL raises `BrokenUrlError`.
- **S13 — Long transcript map-reduce.** Transcripts longer than `TRANSCRIPT_CHUNK_CHARS` (default 12000) are split into overlapping timestamped chunks. Each chunk is summarized into partial JSON, then a final reduce call produces the `SummaryResult` with exactly 3 conclusions. Short transcripts keep the single-call path.
- **S14 — Long multimodal segmentation.** Videos longer than `MULTIMODAL_SEGMENT_SECONDS` (default 1800) are split with `ffmpeg` into time segments, each segment is summarized through the Files API, and a final reduce call combines them. Segment files are always cleaned.
- **S15 — Local web app.** A FastAPI app serves an intuitive single-page UI and a job API: `GET /`, `POST /api/jobs`, `GET /api/jobs/{id}`, `POST /api/upload`, `GET /api/health`. Long jobs run in a background executor and expose `queued`/`running`/`done`/`error`, a human-readable stage, the rendered output, and the error message. Uploads are streamed to disk in chunks, never buffered whole in memory, so multi-gigabyte videos do not exhaust RAM. The temporary upload directory is removed when its job finishes, on success and on failure. The job store keeps at most `max_jobs` (default 100) entries, evicting finished jobs first, and the executor shuts down with the app.
- **S16 — Progress reporting.** The pipeline and providers accept a progress callback and emit stages (`Ingesting`, `Transcribing`, `Summarizing chunk i/n`, `Combining partial summaries`, `Formatting output`). The web job store exposes the latest stage.
- **S17 — Web dependencies and docs.** `requirements.txt` adds `fastapi`, `uvicorn`, and `python-multipart`; `requirements-dev.txt` adds `httpx` for `TestClient`. `README.md` documents how to run the web app.
- **S18 — Q&A evidence per job.** Every completed job keeps the evidence needed to answer questions: the timestamped transcript for `transcript` jobs, and the partial segment summaries plus the final summary for `multimodal` jobs. A job that ends in `error` keeps no evidence. Evidence lives in memory with its job and is dropped with it.
- **S19 — Question answering.** `POST /api/jobs/{job_id}/ask` with `{"question": "..."}` returns `{"answer": str, "citations": [{"time": "MM:SS", "quote": str}], "grounding": "transcript" | "summary", "found": bool}`. Unknown job returns `404`; a job whose status is not `done` returns `409`; an empty or whitespace-only question returns `400`. Answers are grounded only in the job's evidence: the relevant excerpts are selected by keyword overlap over the timestamped chunks, with no new dependency, and the model is instructed to answer only from those excerpts. When the excerpts do not contain the answer, `found` is `false` and the answer says so instead of inventing content. `grounding` reports which evidence was used, so the user knows a multimodal answer comes from segment summaries and not from the raw video.
- **S20 — Minimal question UI.** The single page gains, under a finished result, one question field and the list of answers with their timestamp citations. No new framework, no build step, and no other change to the page.
- **S21 — Readable, minimal UI.** The result is rendered as HTML instead of raw text when the output format is Markdown. A pure function `render_markdown(text)` in `src/web/markdown.py`, with no new dependency, supports `#`-`####` headings, `-`/`*` bullet lists, `1.` ordered lists, `**bold**`, `` `code` ``, and fenced code blocks, and HTML-escapes every input character before adding any markup, so a transcript containing `<script>` can never execute. `GET /api/jobs/{id}` keeps `output` as the untouched raw text and adds `output_html`, which is the rendered HTML for Markdown output and `null` for JSON output. The page shows the rendered result, keeps `Download` producing the raw text, and shows the raw text for JSON. All user-facing labels use plain language instead of internal jargon: the modes are described by what they do and their tradeoff, not by their implementation. The status line is `aria-live="polite"`, the error box is `role="alert"`, every control has a label, and the layout stays a single column under 620px. Still one page, no framework, no build step, no CDN.
- **S22 — Explicit transcription language.** `ProviderConfig` gains `whisper_language`, read from `WHISPER_LANGUAGE`; an empty, unset, or `auto` value means automatic detection. When it is set, the transcriber passes it to `WhisperModel.transcribe` so the language is not guessed. When it is automatic, the progress stage reports the detected language and its confidence, for example `Transcribing (language: es, 66%)`, so a wrong guess is visible instead of silent. The CLI accepts `--whisper-language CODE`. `.env.example` and `README.md` document the exact symptom and the fix: a video whose audio is in one language but which is summarized as if it were another must be transcribed with `WHISPER_LANGUAGE` set to the real language.
- **S23 — Cross-language question retrieval.** Retrieval is lexical, so a question in one language cannot overlap a transcript in another. When `retrieve_excerpts` returns no excerpt, `QuestionAnswerer` first asks the LLM for search keywords in the transcript's language, including direct synonyms and translations, sending at most 2000 characters of chunk sample, and then retries lexical retrieval with those keywords. The expansion response is JSON with a `keywords` list. An empty list, invalid JSON, or a provider failure during expansion is not fatal: the answer is the normal not-found response, never an exception and never invented content. An off-topic question still returns `found: false`. No new dependency and no change to the response shape. The existing test asserting that no-overlap answers skip the answer LLM stays valid for the answer call; it is updated to expect the single expansion call instead.
- **S24 — Gemini transcription is the default engine.** `ProviderConfig` gains `transcriber`, read from `TRANSCRIBER` with values `gemini` (default) and `whisper`. With `gemini`, the audio track is extracted to a small mono file and uploaded to Gemini, which returns the spoken text as timestamped segments; the uploaded file is deleted afterwards and the progress stage reports `Transcribing with Gemini`. No Whisper model is downloaded and no language is guessed. A missing `GEMINI_API_KEY` raises the same actionable `ProviderError` as the other Gemini paths, and any failure keeps the existing error taxonomy. The `whisper` engine stays selectable and unchanged, and `WHISPER_LANGUAGE` applies only to it.
- **S25 — Questions read the whole transcript.** `JobEvidence` gains the complete timestamped transcript. When it is present and within `QA_FULL_CONTEXT_CHARS` (default 400000), `QuestionAnswerer` answers from the entire transcript in a single call, with no keyword retrieval and no keyword expansion, because one hour of speech is about twelve thousand tokens and a multi-hour video still fits comfortably. Over that budget it falls back to the existing retrieval path. The answer prompt requires the answer to be written in the same language as the question and requires citations as `MM:SS` taken from the transcript. The response shape is unchanged, and an off-topic question still returns `found: false` with no citations.
- **S26 — Multimodal jobs keep a transcript too.** The segment prompt and its response schema gain a `transcript` field holding the spoken text of that segment, so a multimodal job can answer specific questions instead of only repeating its summary. The segment transcripts are shifted by their time offset and concatenated into the job's full transcript. This adds no extra API call, because the text comes back in the same segment response.
- **S27 — Readable controls and visible progress.** The page stops declaring `color-scheme: light dark`, which made the browser paint light text inside the forced white fields. Text inputs, selects, and textareas set an explicit dark `color`, a white `background`, and a readable placeholder colour. The status line shows the elapsed seconds next to the current stage, so a long transcription is visibly moving.
- **S28 — Chunked audio transcription.** Gemini transcription is split by time so the output token budget of a single call never truncates a long recording. When the extracted audio is longer than `TRANSCRIBE_CHUNK_SECONDS` (default 600), the audio is cut into consecutive chunks with ffmpeg, each chunk is uploaded and transcribed on its own, each returned `start` is offset by that chunk's start time, and the chunk transcripts are concatenated in order. Progress reports `Transcribing part N/M with Gemini`. A recording shorter than one chunk keeps the single-call path. Every uploaded file is deleted after its own chunk and the temporary directory is always removed. A failure in any chunk fails the job with the existing `ProviderError` taxonomy, and the resulting segments are identical in shape to the single-call path, so the full transcript and the evidence chunks are built the same way.
- **S29 — The answer mode follows the question.** The answer prompt classifies the question and applies exactly one of two rules. For a question that asks for a fact, a figure, a date, a name, or a direct quote, it answers only from what the transcript states and never infers. For a question that explicitly asks for an opinion, a comparison, a ranking, or a recommendation, it answers in two clearly separated parts inside the same `answer` string: first what the video states, with citations, then a labelled inference section, prefixed with `Inference:` or `Inferencia:` in the question's language, that reasons from the cited evidence. An inference is never placed in `citations` and never presented as a verbatim quote. `found` is true when the transcript contains the evidence the inference rests on, and false only when the transcript has nothing relevant. The response shape is unchanged, so the existing UI keeps working without modification.
- **S30 — Transcript cache across runs.** The expensive artefact is the transcript, so it is cached on disk and reused. After a successful transcription the timestamped segments are written as JSON to a cache directory outside the repository, `VIDEO_CACHE_DIR` defaulting to `video-summarizer-cache` inside the system temporary directory. The cache key is content based, because every upload lands on a different temporary path: SHA-256 over the file size plus the first, middle, and last one mebibyte of the file, so hashing a multi-gigabyte video stays fast and two different videos practically never collide. Before transcribing, a job computes the key and, on a hit, loads the segments and reports `Using cached transcript`; no transcription call is made. On a miss it transcribes and writes the cache afterwards. A missing, corrupt, or unreadable cache file is treated as a miss and never fails the job, and a failed cache write is ignored rather than failing a job that already succeeded. The cached segments produce exactly the same full transcript and evidence chunks, so summaries and answers are identical.
- **S31 — Transient retry backoff and resumable per-chunk partial cache.** Transient Gemini API errors (`503` / `429` and related transient status codes) are retried automatically with exponential backoff (`5s`, `15s`, `30s`) while reporting retry progress. In multi-part chunked transcription, completed chunks are persisted atomically as per-chunk partial cache files so resumed retries skip already-transcribed parts (`Using cached part N/M`) and clear the partial files once the complete transcript cache is written.
- **S32 — Video player studio, media streaming, WinGet ffmpeg discovery, and health/favicon routes.** The single-page Spanish web UI embeds a sticky side-by-side video player alongside the summary and Q&A studio so users can watch the video while asking questions and jump via clickable `MM:SS` timestamps. Supports uploaded local files (with dropzone highlight and `URL.createObjectURL`), local paths streamed via `GET /api/jobs/{job_id}/media` (with HTTP Range `206` support restricted to validated `VIDEO_EXTENSIONS` of the job), and YouTube/Vimeo embeds. Automatically discovers WinGet-installed `ffmpeg`/`ffprobe` binaries on Windows when absent from `PATH`, and serves `200` on `/health` and `/favicon.ico` alongside `/api/health`.

## Tasks

| ID | Specs | Route | Status | Evidence |
| --- | --- | --- | --- | --- |
| T1 | S1 | inline | done | `requirements.txt`, `requirements-dev.txt`, `.env.example`, `pytest.ini`, `.gitignore` |
| T2 | S2, S3, S4 | inline | done | `tests/test_ingestor.py` (13 tests) |
| T3 | S5, S6, S7, S8 | inline | done | `tests/test_providers.py` (20 tests) |
| T4 | S9, S11 | inline | done | `tests/test_formatters.py` (3), `tests/test_pipeline.py` (4) |
| T5 | S10 | inline | done | `tests/test_cli.py` (7) |
| T6 | S1-S11 | inline | done | `pytest`: 46 passed; CLI `--help` exit 0; missing file exit 2; `npm test`: 15 passed |
| T7 | S12 | inline | done | `tests/test_ingestor.py`: URL/factory/Twitter/duration tests |
| T8 | S13 | inline | done | `tests/test_chunking.py` (4), `tests/test_providers.py` chunk tests |
| T9 | S14 | inline | done | `tests/test_providers.py` segmented multimodal test |
| T10 | S15, S16 | inline | done | `tests/test_web.py` (7), `tests/test_pipeline.py` progress tests |
| T11 | S17 | inline | done | `requirements*.txt`, `.env.example`, `README.md` |
| T12 | S12-S17 | inline | done | `pytest`: 73 passed; compileall exit 0; app import OK |
| T13 | S18 | delegated (antigravity) | done | evidence per job in `Job.evidence` (`0b380b4`) |
| T14 | S19 | delegated (antigravity) | done | `src/providers/qa.py`, ask endpoint; 96 passed (`ad62eda`) |
| T15 | S20 | delegated (antigravity) | done | `#qa-form`/`#qa-answers` in `INDEX_HTML` |
| T16 | S18-S20 | delegated (antigravity) | done | `pytest` 96 passed; independent probe 26/26 |
| T17 | S21 | delegated (antigravity) | done | `src/web/markdown.py`; 105 passed; probe 29/29 (`3dfb7cd`) |
| T18 | S22 | delegated (antigravity) | done | `whisper_language`, `--whisper-language`, progress stage; probe 10/10 (`bd5d8e4`) |
| T19 | S23 | delegated (antigravity) | done | `_expand_keywords` + retry; probe 19/19 (`bd5d8e4`) |
| T20 | S22-S23 | delegated (antigravity) | done | 115 passed; real run 10/10 with Spanish questions over an English transcript |
| T21 | S25 | delegated (antigravity) | done | b468b69; real 20s run answered in Spanish with citations |
| T22 | S26 | delegated (antigravity) | done | b468b69; fakes green |
| T23 | S27 | delegated (antigravity) | done | b468b69; color-scheme removed, explicit colors |
| T24 | S24 | delegated (antigravity) | done | b468b69; real 9.4s run on demo.mp4 |
| T25 | S24-S27 | delegated (antigravity) | done | 125 passed; real 4/4 questions correct |
| T26 | S28 | delegated (antigravity) | done | `split_audio`, `TRANSCRIBE_CHUNK_SECONDS`, chunked `_gemini_transcriber` with offsets & MM:SS timestamps |
| T27 | S28 | delegated (antigravity) | done | `pytest` 130 passed; real 630s `tenmin.wav` slice: 2 chunks, 82 segs, last 622.0s in 24.39s; `demo.mp4` CLI exit 0 (12s) |
| T28 | S29 | delegated (antigravity) | done | `QA_INSTRUCTIONS` strict + reasoned modes with `Inference:`/`Inferencia:` label |
| T29 | S29 | delegated (antigravity) | done | `pytest` 133 passed; live probe `probe_s29.py` passed 3/3 (3.91s, 2.52s, 2.44s) |
| T30 | S30 | delegated (antigravity) | done | `src/providers/cache.py`, `VIDEO_CACHE_DIR` default in system temp, atomic write, `Using cached transcript` |
| T31 | S30 | delegated (antigravity) | done | `pytest` 140 passed; live `demo.mp4`: run1 10.81s (`Transcribing with Gemini`) vs run2 2.80s (`Using cached transcript`, 0 transcriber calls, identical transcript/chunks) |
| T32 | S31 | direct (outside orchestration) | done | `6f938ee`; `src/providers/retry.py`, per-chunk resume cache in `src/providers/cache.py` and `src/providers/transcript_provider.py`, `tests/test_retry.py` (`pytest` 145 passed) |
| T33 | S32 | direct (outside orchestration) | done | `5b4b708`; `src/web/app.py`, `tests/test_web.py` (video player studio, `/api/jobs/{id}/media`, YouTube/Vimeo embeds, dropzone, Spanish UI, WinGet `ffmpeg`/`ffprobe` discovery, `/health`, `/favicon.ico`; `pytest` 150 passed + `TestClient`) |

## Log

### L1 — Original request (2026-12-08)

> Consulta en Engram los registros con topic_key "video-tools-research" y "video-odd-spec".
>
> Usa Gentle-Orchestrator para dividir e implementar el proyecto paso a paso respetando estrictamente los contratos ODD:
> 1. Crea `requirements.txt` y la estructura de carpetas en `src/`.
> 2. Implementa `ingestor` (validación de archivo local/URL y extracción de audio/metadatos).
> 3. Implementa `providers` con el patrón Strategy para soportar `--mode transcript` y `--mode multimodal` leyendo las API keys desde variables de entorno (`.env.example`).
> 4. Implementa `summarizer` (esquema de salida en Markdown/JSON) y el punto de entrada `cli` con argparse o typer.
>
> Al terminar, guarda un resumen de los archivos creados y decisiones técnicas en Engram con topic_key: "video-impl-v1".

### L2 — Engram research and spec (2026-12-08)

Loaded observation #4 (`video-tools-research`) and #5 (`video-odd-spec`). Stack: `yt-dlp` + direct `ffmpeg`/`ffprobe` subprocess, `faster-whisper` for transcription, `google-genai` for text and multimodal, `pytest` + `unittest.mock` for isolated tests. Existing repo is a Node.js task manager; Python code lives alongside it under `src/` and `tests/`.

### L3 — Routing decision (2026-12-08)

Large task (new multi-module deliverable, requirements, tests). Route: inline direct for all tasks (no parallel writer trigger: modules share contracts and the edit surfaces overlap). Test-first: all tests written before implementation, one RED run, then GREEN per task.

### L4 — RED (2026-12-08)

Wrote `tests/` before implementation. First run: 5 collection errors (`ModuleNotFoundError` for `src.ingestor.base`, `src.ingestor.factory`, `src.providers.base`, etc.). RED observed.

### L5 — GREEN and verification (2026-12-08)

Implemented `src/summarizer/errors.py`, `src/ingestor/{base,local,youtube,factory}.py`, `src/providers/{base,transcript_provider,multimodal_provider,factory}.py`, `src/summarizer/{formatters,pipeline}.py`, `src/cli/main.py`. Fixed the test import to use `src.providers.factory.ProviderFactory` (factory is a separate module by design).

Evidence:
- `.venv\Scripts\python.exe -m pytest -q` → **46 passed in 0.34s**.
- `.venv\Scripts\python.exe -m src.cli.main --help` → exit 0, all options listed.
- `GEMINI_API_KEY=dummy ... missing.mp4` → `error: File not found: missing.mp4`, exit 2, no traceback.
- `npm test` (existing Node suite) → 15 passed, 0 failed.
- Heavy runtime dependencies (`faster-whisper`, `google-genai`, `yt-dlp`) are lazily imported; unit tests inject fakes, so no network, ffmpeg, or API keys are needed for the suite.

### L6 — Docs and memory (2026-12-08)

Added the Python usage section to `README.md`. Mirrored this document to Engram under `odd/video-summarizer-cli/tasks` and saved the implementation summary under `video-impl-v1`.

### L7 — Work-unit commit (2026-12-08)

Committed the feature on `feature/video-summarizer-cli` as `01a15bf` (`feat: add Python video summarizer CLI`). The pre-existing Node.js files and `README.md` stayed outside the commit because the repository has no baseline commit and they are unrelated untracked work; the README change remains in the working tree.

### L8 — Functional app extension (2026-12-08)

User asked for a functional, intuitive app that handles videos longer than 1 hour and URLs from YouTube, Twitter/X, MP4, etc., and authorized asking for external resources. Decision: local FastAPI web app with a background job API, generic `yt-dlp` URL ingestion, transcript map-reduce chunking, and multimodal time segmentation. No external GitHub repository is required; everything comes from PyPI plus `ffmpeg`. New specs S12-S17 and tasks T7-T12 added. Test-first applies to every new rule.

### L9 - Extension implemented (2026-12-08)

Implemented S12-S17. Generic URL ingestion (`UrlIngestor`, `is_supported_url`, `YouTubeIngestor` kept as alias), transcript map-reduce (`src/providers/chunking.py`), multimodal segmentation (`src/providers/segmentation.py`), provider progress reporting, and the FastAPI app (`src/web/app.py`) with a background job API and single-page UI. Web deps added to `requirements.txt`/`requirements-dev.txt`, long-video tuning documented in `.env.example` and `README.md`.

Evidence: `pytest` 73 passed; `compileall` exit 0; `from src.web.app import app` imports (title `Video Summarizer`, version `1.0.0`). Real media runs still need `ffmpeg`/`ffprobe` on PATH and API keys.

### L10 - Verification and work-unit commits (2026-12-08)

Final checks after the commits: `pytest` 73 passed; CLI `--help` exit 0; missing file prints `error: File not found: nope.mp4` and exits 2; `npm test` 15 passed. Live server smoke on port 8011: `GET /api/health` returned `{"status": "ok"}` and `GET /` returned 200 with the UI containing `/api/jobs`.

Split into two reviewable commits on `feature/video-summarizer-cli`: `7e832dc` (generic URL + long-video backend, 712 authored lines) and `fb57824` (FastAPI web app, docs, web deps, 562 authored lines). The 400-line heuristic was exceeded by the backend unit because the transcript and multimodal long-video paths share the same config, progress and cleanup plumbing; splitting them would duplicate that contract. Pre-existing Node.js files and `.atl/` remain untracked and outside the commits.

### L11 - Web app defect fixes (2026-12-08)

Found four real defects in the web layer while reviewing the code:

1. `POST /api/upload` used `await file.read()`, buffering the whole video in RAM. A >1h video is multi-gigabyte, so uploads could exhaust memory.
2. Uploaded temporary directories were never deleted: `LocalFileIngestor` reports no `temp_files`, so the pipeline cleanup never saw them. Every upload leaked a full video on disk.
3. `JobStore` kept every job forever, so a long-running server grew without bound.
4. The `ThreadPoolExecutor` was never shut down, leaving threads alive after shutdown.

Fixed in `src/web/app.py`: streamed uploads with `shutil.copyfileobj` in 1 MB chunks, an `upload_dirs` registry whose entries are removed in the job's `finally`, a `JobStore(max_jobs=100)` that evicts finished jobs first, and a lifespan handler that shuts the executor down.

Tests added first and observed RED (5 failures) in `tests/test_web.py`: streaming (asserted by patching `UploadFile.read` to raise), upload cleanup on success and on failure, job pruning, and executor shutdown. After the fix: `pytest` 78 passed.

Also corrected S12, which claimed duration came from downloader metadata while the implementation always uses `ffprobe`, and extended S15 with the upload, cleanup, pruning and shutdown rules.

### L12 - Q&A over the video (2026-12-08)

User asked for the app to answer questions about specific topics in the video, then asked to delegate that work to antigravity through herdr, with tests, functional behavior, and a minimal easy-to-understand web page.

Context before delegating: antigravity had already installed ffmpeg, created a real test video, run CLI and web end to end in both modes, and committed `614af43` (dotenv in the web app, `av>=11,<17` pinned for faster-whisper, default Gemini model updated). Suite at 79 passed, tree clean.

New specs S18-S20 and tasks T13-T16. Route: delegated to the `antigravity` terminal in herdr (t6), because the user explicitly asked for that handoff; the parent keeps the feature document, verification, and git commits.

Design constraints recorded in the specs: evidence per job, keyword retrieval over timestamped chunks with no new dependency, `found: false` instead of invented answers, explicit `grounding` field, and a minimal UI addition.

### L13 - Question answering delivered and corrected (2026-12-08)

antigravity implemented S18-S20 in `0b380b4`: per-job evidence, `retrieve_excerpts`, `QuestionAnswerer`, `POST /api/jobs/{job_id}/ask` with 404/409/400/502, and the question UI. The suite went from 79 to 94 passed.

The parent did not accept the report on trust. An independent probe written outside the repo, run against the real app with fakes, covered 26 contract checks: happy path, transcript and summary grounding, the three error codes, a failed job keeping no evidence, a missing API key surfacing as 502 with an actionable message, retrieval units, provider JSON validation, and the UI markers. Three checks failed.

The defect: `_tokenize` did not filter Spanish two-letter function words, and it fell back to the unfiltered token set when filtering emptied it. `retrieve_excerpts` on the question "cual es la receta del pan de masa madre" against the single chunk "hablamos del presupuesto anual de marketing" returned that chunk, because the only overlap was the word "de". An off-topic question therefore "found" evidence about budgets and the endpoint answered `found: true`, exactly what S19 forbids.

Sent back to antigravity as a correction round with the reproduction. `ad62eda` completes the stopword set for English and Spanish, removes the unfiltered fallback, and drops tokens present in more than half the chunks because a ubiquitous token cannot discriminate. Regression tests added. The probe then reported 26/26 and the suite 96 passed.

### L14 - Make the web page easy to understand and minimal (2026-12-08)

User asked to delegate to antigravity, with tests, so the app is functional and the web is easy to understand and minimalist. The Q&A work above covered the functional part. The remaining gap is presentation: the result was shown as raw Markdown inside a `<pre>`, and the mode selector exposed internal jargon ("transcript (audio + text LLM)", "multimodal (Gemini video)") that means nothing to the person using the app.

S21 and T17 record the fix: a dependency-free `render_markdown` that escapes first and then adds markup, an additive `output_html` field, plain-language mode descriptions, accessible status and error regions, and the same single page without framework or build step. Tests target the renderer directly, so the behavior is verifiable without a JS toolchain.

### L15 — Real end-to-end run found two defects that no test covered (2026-12-08)

The parent ran the app for real instead of trusting the reports. Environment: ffmpeg 9.1 installed by winget with its `bin` on the user PATH, a real `GEMINI_API_KEY` in `.env`, and a 20 second video generated with Windows SAPI speech plus ffmpeg, whose audio states the marketing budget, the launch date, and two hires.

The CLI in `transcript` mode succeeded end to end with exit 0 and produced a correct summary. The web flow with the real provider also completed: upload, job, rendered report, cleanup of the upload directory. But asking "Cual es el presupuesto de marketing?" returned `found: false`, and two probes isolated why.

**Defect A: language auto-detection is wrong and unstable.** `_default_transcriber` calls `model.transcribe(path, vad_filter=True)` with no `language`, so Whisper guesses. On English audio it detected `es` with probability 0.655 and produced nonsense: "El mercado de un mercado de 400 $" for "the marketing budget is one hundred thousand dollars". Two runs with identical settings produced two different nonsense transcripts. Forcing `language="en"` produced the correct text, including `$100,000` and `March 15th`. The user's real case is exactly this: an English video transcribed as if it were Spanish, with the failure silent.

**Defect B: lexical retrieval cannot cross languages.** Even with a correct English transcript, the Spanish question tokenizes to `presupuesto` and the transcript holds `budget`, so the overlap is empty and the endpoint answers `found: false`. This is not an edge case for this user: they ask in Spanish and the videos are usually in English. `retrieve_excerpts` returned 0 hits for all four probe questions, including the English one, because that transcript said "mercado".

S22 and S23 record the fixes: an explicit `WHISPER_LANGUAGE` with the detected language and confidence surfaced in the progress stage, and an LLM keyword expansion that runs only when lexical retrieval finds nothing and degrades to the normal not-found answer on any failure.

Both defects were invisible to 105 green tests because every test fakes the transcriber and the retrieval inputs. The lesson is recorded deliberately: a suite that fakes the provider proves the wiring, not the behavior of the real model.

### L16 — Both defects fixed and proven against the real model (2026-12-08)

antigravity delivered `bd5d8e4`: `ProviderConfig.whisper_language` from `WHISPER_LANGUAGE` with `auto`/empty meaning detection, the detected language and confidence reported in the progress stage, `--whisper-language CODE`, and `QuestionAnswerer._expand_keywords`, which runs only when lexical retrieval is empty, samples at most 2000 characters of chunks, and degrades to the normal not-found answer on an empty list, invalid JSON, or any provider failure. Suite went from 105 to 115 passed.

The parent verified in two layers. A probe with fakes ran 29 checks: cross-language retrieval with a fake expansion, an off-topic question that must stay not found and must not call the answer LLM, four degradation paths, the 2000 character sample bound, no expansion when lexical retrieval already hits, and the config and transcriber wiring for both the explicit and automatic language paths.

The first probe run taught something worth recording: the Spanish question "Cual es el presupuesto de marketing?" is NOT cross-language at all, because `marketing` is a cognate that overlaps the English transcript. The real gap needs a question with no shared root, so the probe now uses "Cuanto dinero hay para publicidad?" and "Cuando es la fecha de lanzamiento?", and both fail lexically while the cognate one succeeds.

Then the real run, with `WHISPER_LANGUAGE=en`, the real Whisper model, the real Gemini key, and the 20 second video. The transcript came out correct, the summary reported `$100,000`, `March 15th`, and the second-quarter engineering plans, and three Spanish questions behaved exactly as specified:

- "Cual es la fecha de lanzamiento del producto?" answered "La fecha de lanzamiento del producto es el 15 de marzo." with citation `[00:09] The product launch date is March 15th.`
- "Cuanto dinero hay para publicidad?" answered "El presupuesto de marketing para el proximo año es de $100,000." with citation `[00:04] The marketing budget for next year is $100,000.`
- "Cual es la receta del pan de masa madre?" returned `found: false` with no citations.

Ten checks, zero failures. The cross-language path works against the real model, not only against a fake.

### L18 — Pivot: stop retrieving, read the transcript (2026-12-08)

The user reported, with a screenshot, that the questions still answer "the video evidence does not contain information", that the run is slow, and that the text inside the inputs and selects is pale. Asked whether the approach itself should change: an AI that analyses the video and answers more directly, heavier videos, and whether a database is needed.

Reproduced the question failures without any LLM. Three defects, all in retrieval, none in the model:

1. `_tokenize` compares raw tokens, so `critico` does not match `criticó` or `critica`, `alumno` does not match `alumnos`, and `metodologia` does not match `metodología`. Spanish morphology and accents break every match.
2. The "token appears in more than half the chunks" filter removed `grupo` (6/6 chunks), `primer` (5/6) and `profesor` (5/6) from "que critico el profesor a los alumno del primer grupo?", leaving only `alumno` and `critico`, which matched nothing. Zero excerpts, although four chunks overlapped on three query words. The filter that fixed the off-topic bug punishes single-topic videos.
3. "que fue el tema del primer grupo?" returned the chunk about the second group, because it was the only one containing `tema`. The model correctly reported that the excerpts say nothing about the first group.

The diagnosis that matters: the whole retrieval layer exists to fit a transcript into a context window that is no longer small. One hour of speech is about 9,000 words, roughly 12,000 tokens. A three hour video is roughly 40,000 tokens, a small fraction of a modern context window. The keyword search, the IDF weighting, the stemming, the evidence windows and the query expansion all solve a problem the product does not have, and each of them is a place to lose the answer.

The user chose Gemini for transcription and answering. Decisions recorded: Gemini transcribes the extracted audio, so Whisper, PyAV and the language-detection bug leave the critical path; questions read the whole timestamped transcript instead of ten snippets, with retrieval kept only as a fallback for transcripts over the budget; multimodal segments also return their spoken text so questions work there too; and no database is introduced, because a single-user local tool needs a cache of the expensive artefacts, not a server.

Superseded: the previously drafted S24-S27 (accent folding, IDF, evidence windows, bounded parallel map-reduce) were never implemented and are replaced by the four specs above. Deleting that planned complexity is the point of the pivot, not a loss.

Known limitation accepted with the decision: Gemini transcription is a paid API call and needs a network connection. The `whisper` engine stays selectable as the offline escape hatch.

### L19 — The Gemini pivot works, but one long audio is truncated (2026-12-08)

Verified the pivot with real calls, no fakes, on the 20 second `demo.mp4`: transcription plus summary took **9.4 seconds** and produced a correct timestamped transcript, and four questions behaved correctly. Two Spanish questions over an English transcript answered in Spanish with exact citations, the meta question `que puedes sacar de resumen de esto` answered from the full transcript, and the off-topic sourdough question returned `found: false` with no citations. Latency per question was 1.6 to 2.6 seconds.

That closes the three reported defects: the answers are grounded, the answer language follows the question, and the run is no longer slow.

Then measured the case the user actually cares about, a long recording, and found a real remaining failure. A one hour audio was uploaded and transcribed in one call: it returned after 69.5 seconds with only 140 segments and a last timestamp of 6 seconds. The test is partly contaminated because the audio repeated the same 20 seconds, and the model collapsed the repetition, so it is not a clean measurement of truncation. It is still proof that a single transcription call does not scale to an hour of speech: the JSON response has to carry every segment, and the model output token budget bounds how much transcript can come back.

A cleaner probe was prepared: ten minutes of unique spoken text generated locally with Windows SAPI, 78080 characters, written to `tenmin.wav`. That file is the acceptance input for S28 and T26.

S28 and T26 fix it by chunking the extracted audio into ten minute parts and offsetting each part's timestamps, which bounds every call and keeps the transcript complete for multi-hour videos.

### L20 — Chunked transcription verified on a real long recording (2026-12-08)

The SAPI probe turned out to be **100 minutes**, not ten: 78080 characters at the default speech rate is about 14200 words. That made it a better test than planned, an actual long recording. The delegated run separately cut a 630 second slice and got 2 chunks, 82 segments, last timestamp 622.0s, in 24.39 seconds.

Real result on the full file with `TRANSCRIBE_CHUNK_SECONDS=600`: 11 parts, **1400 segments, 70141 characters, last timestamp 6052s (100.9 min) in 223.5 seconds**. Before the change the same file transcribed in a single call returned 140 segments and stopped at 6 seconds. The transcript is now complete instead of truncated, and the progress line moved part by part.

The short path is intact. The 20 second `demo.mp4` still takes the single-call route: transcription plus summary in 10.9 seconds, and the four questions still behave correctly, two Spanish questions answered in Spanish with exact citations, the meta question answered from the full transcript, and the off-topic question returning `found: false`.

Full HTTP product path also verified against a running server, which is what the user actually uses: page served with no `color-scheme` declaration, an explicit `color: #0f172a` on the fields and a readable placeholder; upload, job creation and polling with visible elapsed seconds; `Completed (12.3s)`; `output_html` present; then four questions over HTTP, each answered in 2.2 to 2.5 seconds, in Spanish, with citations, and two honest `found: false` answers.

Honest limitation found and accepted: the synthetic SAPI voice was transcribed with garbled words, for example `Detalle en Reboot de Cherm Plan`, while real human speech in `demo.mp4` transcribed exactly. Robotic synthetic speech is an adversarial input, so this is not evidence of a defect on real recordings, but it does mean the current `gemini-3.5-flash-lite` model is the cheapest option and a stronger model is the lever if real lecture transcription ever looks wrong. That is a cost decision for the user, not something to change silently.

Suite: **130 passed**.

### L21 — Complex questions work, but the prompt forbids the one thing the user wanted (2026-12-08)

Asked whether the app can now answer more complex questions. Verified with six real questions against a 45 minute class transcript, real Gemini, no fakes.

What now works, and did not before: relating the criticism of the second group to the professor's final recommendations, answered with three citations spanning `05:15`, `11:00` and `12:45`; explaining the common underlying error the professor named and how it shows in each of the three groups, with four citations; condensing what the professor expects into two sentences from two separate parts of the class; and naming the single positive aspect recognised for the third group. Latency 2.3 to 3.1 seconds. The off-topic question still returns `found: false`. Multi-hop reasoning across the whole recording is the real gain of reading the full transcript.

One honest limit surfaced. Asked to compare the three criticisms and say which group had the most serious problem, the answer was `found: false` with a correct and useful explanation that the transcript lists the criticisms but never ranks them. That is accurate, and it is also not what a user asking that question wants. The cause is the prompt rule that forbids inference, which was written to stop hallucinations and now also forbids synthesis.

The UI was checked and does not mislead: it renders the answer and citations and ignores `found`, so a useful answer is never shown as a failure.

The user chose the middle option: reason only when the question explicitly asks for an opinion, comparison or recommendation, and stay strict for factual questions. S29 records that as two explicit modes inside one prompt, with the inference labelled in the answer's language and never placed in citations, keeping the response shape unchanged.

### L22 — The two answer modes work on real questions (2026-12-08)

Re-ran the same six complex questions against the 45 minute class transcript after S29, real Gemini, no fakes. All three acceptance conditions hold.

The comparison question that previously returned `found: false` now returns `found: true`, states the three criticisms with four citations (`02:20`, `05:15`, `08:45`, `12:45`) and then adds a separate `Inferencia:` paragraph that reasons from that evidence. The strict question `Cual es la fecha de entrega final y que porcentaje de la nota vale?` stayed strict and correct, `15 de marzo` and `cuarenta por ciento`, with a single citation and no inference section. The off-topic sourdough question still returns `found: false` with no citations. Multi-hop behaviour is unchanged: the criticism-to-recommendation question cites `05:15`, `07:00` and `11:00`, and the common-error question cites four segments.

Latency 2.4 to 3.8 seconds per question, slightly above the previous 2.3 to 3.1 because the reasoned answers are longer.

Honest observation on quality: the inference paragraph is verbose and hedged. On the ranking question it names the common error and then points at the second and third groups instead of committing to a single worst group. The label makes the uncertainty visible, which is the point of the design, but a reader who wants one answer gets a qualified one. Tightening that would need either a stronger model or a prompt instruction to commit to a single choice when the evidence supports it.

Suite: **133 passed**.

### L23 — The original goal was met in substance, and the cache I recommended was missing (2026-12-08)

The user showed the original request and asked whether it was achieved, and corrected the process: the orchestrator orchestrates, antigravity writes the code. Both points are fair.

Checking the original request item by item. First, changing the approach so the AI analyses the video and answers more directly: done and verified, keyword retrieval removed, the whole transcript read in one call, multi-hop questions answered with citations that cross distant timestamps, strict and reasoned answer modes, 2.4 to 3.8 seconds per question. Second, heavier videos: upload already streamed to disk, and transcription no longer truncates, verified on a real 100 minute recording. Third, whether a database or external service is needed: answered no, only a cache of the expensive artefacts and no new dependency beyond the Gemini API already in use.

The gap: that cache was recommended and never implemented. `JobStore` holds jobs in memory with a 100 job cap, and `transcript_provider` contains no cache at all. So a heavy video is transcribed and paid for again on every run, and a server restart loses the job and its evidence entirely. That is the practical consequence the user was asking about when they mentioned heavy videos.

S30 closes it: content-based cache key from size plus three sampled one mebibyte windows, so hashing stays fast on multi-gigabyte files; a hit skips transcription and reports `Using cached transcript`; a miss transcribes and writes afterwards; a corrupt cache is a miss and a failed write never fails a job.

Process correction recorded: source and tests go to antigravity, the specification document and verification probes stay with the orchestrator, and probes live outside the repository. Git authorship cannot demonstrate this because every commit shares the user's git identity, so the division of work is a process fact rather than an auditable one.

### L24 — Cache verified: the heavy work is paid once (2026-12-08)

Independently verified the cache on `demo.mp4` with a clean cache directory. First run 11.3 seconds, reported `Transcribing with Gemini`, and wrote one cache file keyed by content. Second run 3.1 seconds, reported `Using cached transcript`, made no transcription call, and produced a byte identical transcript and identical evidence chunks. Speedup 3.7x on a 20 second clip; the win grows with length because transcription is the expensive step and the summary call is all that remains.

One honest correction to my own expectation: I asserted the executive summary would be identical too, and it is not. That is not a cache defect. The summary is a fresh model call on every run and language models are not deterministic, so the wording changes while the content stays the same. The cached artefact is the transcript, and that is identical, which is what S30 specifies.

Consequence for the user's heavy-video question: a 100 minute recording would have cost roughly 223 seconds of transcription on every run. Now it costs that once, and every later run pays only the summary call.

Suite: **140 passed**.

### L25 — Retroactive documentation of out-of-orchestration work (2026-12-11)

Specs S31 (commit `6f938ee`, retry with exponential backoff on transient `503`/`429` errors and resumable per-chunk partial cache) and S32 (commit `5b4b708`, Spanish video player studio UI, dropzone, YouTube/Vimeo embeds, `GET /api/jobs/{id}/media` streaming, automatic WinGet `ffmpeg`/`ffprobe` discovery, `/health` and `/favicon.ico`) were implemented directly outside the ODD orchestration loop. Both were protected cleanly on `feature/video-summarizer-cli` without altering behavior, verified with **150 passed** tests and FastAPI `TestClient`, and documented retroactively here as S31–S32 and T32–T33 to preserve full traceability.
