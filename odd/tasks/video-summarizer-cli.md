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
| T13 | S18 | delegated (antigravity) | pending | evidence kept per job |
| T14 | S19 | delegated (antigravity) | pending | ask endpoint + retrieval tests |
| T15 | S20 | delegated (antigravity) | pending | minimal question UI |
| T16 | S18-S20 | delegated (antigravity) | pending | full pytest green + manual smoke |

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
