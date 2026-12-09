# Console Task Manager

A zero-dependency Node.js (ESM) console task management system with atomic JSON persistence, strict domain validations, interactive mode, and unit tests using `node:test`.

## Requirements

- Node.js `>= 20.0.0`

## Architecture

- `src/domain/task.js` — Task entity creation/updates, status & priority enums, calendar date validation, tag normalization, and domain errors (`ValidationError`, `NotFoundError`).
- `src/storage/jsonTaskStore.js` — Atomic JSON file persistence (temp file + rename) with corruption handling (`StorageError`).
- `src/application/taskService.js` — CRUD operations, filtering (status, priority, tag, search), status transitions, and statistics.
- `src/cli/parser.js` & `src/cli/cli.js` — Command-line parser, subcommands, JSON output mode, and interactive menu.
- `bin/tasks.js` — CLI executable entry point.

## Usage

### Interactive mode
```bash
node bin/tasks.js
# or
npm start
```

### CLI commands
```bash
# Add a task
node bin/tasks.js add "Implement API" --priority high --due 2026-12-31 --tags backend,api

# List and filter tasks
node bin/tasks.js list
node bin/tasks.js list --status pending --priority high
node bin/tasks.js list --tag backend --search api

# Show, update, transition, and delete
node bin/tasks.js show <id>
node bin/tasks.js update <id> --title "Implement REST API" --due 2027-01-15
node bin/tasks.js start <id>
node bin/tasks.js done <id>
node bin/tasks.js reopen <id>
node bin/tasks.js delete <id>

# Summary stats
node bin/tasks.js stats

# Custom JSON file or machine-readable output
node bin/tasks.js list --file ./my-tasks.json --json
```

## Running Tests

```bash
npm test
```

## Video Summarizer (Python)

A Python CLI and local web app that summarizes a video in `transcript` (faster-whisper + text LLM) or `multimodal` (google-genai) mode. Sources: a local video file or any `yt-dlp`-supported URL (YouTube, Twitter/X, and others). Videos longer than one hour are handled with chunked map-reduce (transcript) or time segmentation (multimodal). After a summary, the web app also answers questions about the video.

### Setup

```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
# fill GEMINI_API_KEY (or GOOGLE_API_KEY) and optionally DEEPSEEK_API_KEY
```

`ffmpeg`/`ffprobe` must be installed and on `PATH` (or set `FFPROBE_PATH`).

### Usage

```bash
.venv\Scripts\python.exe -m src.cli.main video.mp4
.venv\Scripts\python.exe -m src.cli.main "https://youtu.be/VIDEO_ID" --mode multimodal --format json
.venv\Scripts\python.exe -m src.cli.main video.mp4 --output summary.md
```

Options: `--mode transcript|multimodal`, `--format markdown|json`, `--output PATH`, `--model`, `--text-llm gemini|deepseek`, `--whisper-model`, `--whisper-language CODE`.

Transcription engine: `TRANSCRIBER=gemini` (default) extracts a small mono audio track and transcribes with Gemini (no Whisper model download or language guessing). Set `TRANSCRIBER=whisper` to use local `faster-whisper`; `WHISPER_LANGUAGE` (empty/`auto`, or an ISO code like `en`/`es`) and `--whisper-language CODE` apply only to `whisper` (if local Whisper misdetects a video's language and produces garbled text, set `WHISPER_LANGUAGE` to the real language).

Long-video and Q&A tuning lives in `.env`: `TRANSCRIBE_CHUNK_SECONDS` (default `600`, audio chunk duration for Gemini transcription), `TRANSCRIPT_CHUNK_CHARS` (default `12000`), `MULTIMODAL_SEGMENT_SECONDS` (default `1800`), `QA_FULL_CONTEXT_CHARS` (default `400000`, answering from the full transcript in a single call before falling back to retrieval), and `VIDEO_CACHE_DIR` (default `<system temp>/video-summarizer-cache`, caches transcripts by content hash across runs).

### Web app

```bash
.venv\Scripts\python.exe -m src.web.app
```

Open <http://127.0.0.1:8000>, paste a link or upload a file, choose mode and format, and download the result. Jobs run in the background and report their current stage. A Markdown result is rendered as a readable report; a JSON result is shown as raw text.

Once a job finishes, the same page answers questions about that video. Answers come only from the job's own evidence: the timestamped transcript in `transcript` mode, or the segment summaries in `multimodal` mode. The response reports which of the two was used, so a multimodal answer is understood as coming from the summaries rather than the raw frames. When the evidence does not contain the answer, the answer says so instead of inventing content.

API: `GET /api/health`, `POST /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/ask`, `POST /api/upload`.

`POST /api/jobs/{id}/ask` takes `{"question": "..."}` and returns `{"answer", "citations": [{"time", "quote"}], "grounding": "transcript" | "summary", "found": bool}`. An unknown job returns `404`, a job that has not finished returns `409`, an empty question returns `400`, and a provider failure returns `502`. `GET /api/jobs/{id}` keeps `output` as the untouched text and adds `output_html`, which is the rendered report for Markdown output and `null` for JSON.

### Python tests

```bash
.venv\Scripts\python.exe -m pytest -q
```

Architecture: `src/ingestor/` (local/YouTube strategies), `src/providers/` (Strategy pattern per mode), `src/summarizer/` (pipeline, formatters, errors), `src/cli/main.py` (argparse entry point).
