# Video Summarizer CLI (Python)

Objective: implement a Python CLI that ingests a local video file or YouTube URL, summarizes it in `transcript` or `multimodal` mode, and prints Markdown or JSON.
Branch: `feature/video-summarizer-cli` (repo currently has no commits). Delivery: `ask-on-risk`. Test runner: `.venv\Scripts\python.exe -m pytest tests -q`.

## Specs

- **S1 — Project scaffolding.** Create `requirements.txt` (runtime deps), `requirements-dev.txt` (pytest), `.env.example`, and the package structure `src/ingestor/`, `src/providers/`, `src/summarizer/`, `src/cli/`, `tests/`. Add `.venv/`, `__pycache__/`, `*.py[cod]`, `.env`, `.pytest_cache/` to `.gitignore`.
- **S2 — Ingestor contract.** `MediaIngestor.ingest(source: str) -> MediaAsset`, where `MediaAsset` exposes `path`, `source_type` (`local` | `youtube`), `duration_sec`, `has_audio`, `temp_files`, `original_source`.
- **S3 — Local validation.** A missing path, a directory, a non-video extension, or an unreadable file raises `InvalidPathError`. Audio presence and duration come from `ffprobe` JSON (`-show_streams -show_format`). A missing `ffprobe` binary raises `IngestionError`.
- **S4 — YouTube ingestion.** A non-YouTube or unreachable URL raises `BrokenUrlError`. Downloads go through `yt-dlp` into a temporary directory tracked in `MediaAsset.temp_files`. Only YouTube URLs (`youtube.com`, `m.youtube.com`, `youtu.be`) are accepted.
- **S5 — Provider strategy.** `SummarizerProvider.summarize(asset: MediaAsset) -> SummaryResult` with `SummaryResult(executive_summary: str, timestamps: tuple[TimestampEntry, ...], conclusions: tuple[str, str, str])` and `TimestampEntry(time: str, description: str)`. `ProviderFactory.create(mode, config)` returns a `TranscriptProvider` for `transcript` and a `MultimodalProvider` for `multimodal`; any other mode raises `ValueError`.
- **S6 — Environment configuration.** API keys and model settings are read from environment variables: `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), `DEEPSEEK_API_KEY`, `TEXT_LLM_PROVIDER` (`gemini` | `deepseek`), `GEMINI_MODEL`, `WHISPER_MODEL`, `FFPROBE_PATH`. Missing required credentials raise `ProviderError` at factory time. `.env.example` documents every variable.
- **S7 — Transcript mode.** `faster-whisper` transcribes audio into timestamped segments; a text LLM (Gemini by default, DeepSeek optional via OpenAI-compatible API) returns JSON with `executive_summary`, `timestamps[{time, description}]`, and exactly 3 `conclusions`. `NoAudioStreamError` is raised when the asset has no audio. Invalid JSON or a wrong conclusion count raises `ProviderError`.
- **S8 — Multimodal mode.** The official `google-genai` SDK uploads the media through the Files API and requests structured JSON output. The uploaded file is deleted after use. Missing credentials raise `ProviderError`.
- **S9 — Output formats.** Markdown contains `## Executive Summary`, `## Timestamps` with `- [MM:SS] description` bullets, and `## Key Conclusions` with exactly 3 numbered items. JSON contains `executive_summary`, `timestamps[{time, description}]`, and `conclusions` (exactly 3). Times are normalized to `MM:SS`.
- **S10 — CLI.** `python -m src.cli.main SOURCE [--mode transcript|multimodal] [--format markdown|json] [--output PATH]`. Success exits `0`. Domain errors (`InvalidPathError`, `BrokenUrlError`, `NoAudioStreamError`, `ProviderError`) exit non-zero with a one-line `error: ...` on stderr and no traceback. `--output` writes the rendered document to a file instead of stdout.
- **S11 — Pipeline.** `VideoSummarizerService.run(source, mode)` ingests, enforces the transcript audio requirement, summarizes, formats, and always cleans temporary files, including when the provider fails.

## Tasks

| ID | Specs | Route | Status | Evidence |
| --- | --- | --- | --- | --- |
| T1 | S1 | inline | done | `requirements.txt`, `requirements-dev.txt`, `.env.example`, `pytest.ini`, `.gitignore` |
| T2 | S2, S3, S4 | inline | done | `tests/test_ingestor.py` (13 tests) |
| T3 | S5, S6, S7, S8 | inline | done | `tests/test_providers.py` (20 tests) |
| T4 | S9, S11 | inline | done | `tests/test_formatters.py` (3), `tests/test_pipeline.py` (4) |
| T5 | S10 | inline | done | `tests/test_cli.py` (7) |
| T6 | S1-S11 | inline | done | `pytest`: 46 passed; CLI `--help` exit 0; missing file exit 2; `npm test`: 15 passed |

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
