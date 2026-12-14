"""Local FastAPI web app with a background job API."""

import mimetypes
import os
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

from src.ingestor.factory import create_ingestor
from src.ingestor.local import VIDEO_EXTENSIONS
from src.ingestor.youtube import is_supported_url
from src.providers.base import ProviderConfig
from src.providers.factory import ProviderFactory
from src.providers.qa import JobEvidence, QuestionAnswerer
from src.summarizer.errors import AppError
from src.summarizer.formatters import JsonFormatter, MarkdownFormatter
from src.summarizer.pipeline import VideoSummarizerService
from src.web.markdown import render_markdown


class SummarizeRequest(BaseModel):
    source: str
    mode: str = "transcript"
    output_format: str = "markdown"


class AskRequest(BaseModel):
    question: str


@dataclass
class Job:
    id: str
    status: str = "queued"
    stage: str = "Queued"
    output: str | None = None
    output_html: str | None = None
    error: str | None = None
    evidence: JobEvidence | None = None
    source: str | None = None
    media_path: Path | None = None
    created_at: float = field(default_factory=time.time)


class JobStore:
    def __init__(self, max_jobs: int = 100):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._max_jobs = max_jobs

    def create(
        self, source: str | None = None, media_path: Path | None = None
    ) -> Job:
        job = Job(id=uuid.uuid4().hex, source=source, media_path=media_path)
        with self._lock:
            self._prune_locked()
            self._jobs[job.id] = job
        return job

    def _prune_locked(self) -> None:
        while len(self._jobs) >= self._max_jobs:
            removable = next(
                (
                    job_id
                    for job_id, job in self._jobs.items()
                    if job.status in ("done", "error")
                ),
                None,
            )
            if removable is None:
                removable = next(iter(self._jobs), None)
            if removable is None:
                return
            self._jobs.pop(removable, None)

    def update(self, job_id: str, **changes) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for key, value in changes.items():
                setattr(job, key, value)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    @staticmethod
    def as_dict(job: Job) -> dict:
        return {
            "job_id": job.id,
            "status": job.status,
            "stage": job.stage,
            "output": job.output,
            "output_html": job.output_html,
            "error": job.error,
            "media_url": f"/api/jobs/{job.id}/media"
            if job.media_path is not None
            else None,
        }


def _resolve_local_media(
    source: str, upload_dirs: dict[str, Path]
) -> Path | None:
    cleaned = (source or "").strip()
    if not cleaned or cleaned in upload_dirs or is_supported_url(cleaned):
        return None
    try:
        resolved = Path(cleaned).expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not resolved.is_file() or resolved.suffix.lower() not in VIDEO_EXTENSIONS:
        return None
    return resolved


FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#142621"/>'
    '<rect x="5.5" y="7.5" width="21" height="17" rx="3.5" fill="none" stroke="#8ee0cb" stroke-width="2.2"/>'
    '<polygon points="13.5,12 20.5,16 13.5,20" fill="#8ee0cb"/>'
    "</svg>"
)


def _find_media_bin_dir(local_app_data: Path | None = None) -> Path | None:
    """Locate a Windows directory containing ffprobe/ffmpeg (e.g. WinGet)."""
    base = local_app_data
    if base is None:
        raw = os.environ.get("LOCALAPPDATA")
        if not raw:
            return None
        base = Path(raw)

    links_dir = base / "Microsoft" / "WinGet" / "Links"
    if (links_dir / "ffprobe.exe").is_file() or (links_dir / "ffmpeg.exe").is_file():
        return links_dir

    packages_dir = base / "Microsoft" / "WinGet" / "Packages"
    if packages_dir.is_dir():
        for pattern in ("*FFmpeg*/*/bin/ffprobe.exe", "*FFmpeg*/bin/ffprobe.exe"):
            matches = sorted(packages_dir.glob(pattern))
            if matches:
                return matches[-1].parent
    return None


def _ensure_media_tools_on_path() -> None:
    """Ensure WinGet-installed ffmpeg/ffprobe are discoverable on PATH."""
    if shutil.which("ffprobe") and shutil.which("ffmpeg"):
        return
    media_dir = _find_media_bin_dir()
    if media_dir is None:
        return
    current_path = os.environ.get("PATH", "")
    parts = current_path.split(os.pathsep) if current_path else []
    media_str = str(media_dir)
    if media_str.lower() not in {p.lower() for p in parts}:
        os.environ["PATH"] = (
            f"{media_str}{os.pathsep}{current_path}" if current_path else media_str
        )


def _load_dotenv() -> None:
    _ensure_media_tools_on_path()
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def default_service_factory(source, mode, output_format, progress):
    _load_dotenv()
    config = ProviderConfig.from_env()
    ingestor = create_ingestor(source, ffprobe_path=config.ffprobe_path)
    provider_factory = lambda: ProviderFactory.create(mode, config)
    formatter = JsonFormatter() if output_format == "json" else MarkdownFormatter()
    return VideoSummarizerService(ingestor, provider_factory, formatter)


def default_qa_factory() -> QuestionAnswerer:
    _load_dotenv()
    config = ProviderConfig.from_env()
    return QuestionAnswerer(config)


def create_app(service_factory=None, qa_factory=None) -> FastAPI:
    _ensure_media_tools_on_path()
    service_factory = service_factory or default_service_factory
    qa_factory = qa_factory or default_qa_factory
    store = JobStore()
    executor = ThreadPoolExecutor(max_workers=2)
    upload_dirs: dict[str, Path] = {}

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Video Summarizer", version="1.0.0", lifespan=lifespan)
    app.state.store = store
    app.state.executor = executor

    def run_job(job_id, source, mode, output_format):
        store.update(job_id, status="running", stage="Ingesting source")

        def report(message):
            store.update(job_id, stage=message)

        try:
            service = service_factory(source, mode, output_format, report)
            output = service.run(source, mode=mode, progress=report)
            evidence = getattr(service, "last_evidence", None)
            output_html = (
                render_markdown(output) if output_format == "markdown" else None
            )
            store.update(
                job_id,
                status="done",
                stage="Completed",
                output=output,
                output_html=output_html,
                evidence=evidence,
            )
        except AppError as exc:
            store.update(
                job_id,
                status="error",
                stage="Failed",
                error=str(exc),
                output_html=None,
                evidence=None,
            )
        except Exception as exc:
            store.update(
                job_id,
                status="error",
                stage="Failed",
                error=f"Unexpected error: {exc}",
                output_html=None,
                evidence=None,
            )
        finally:
            uploaded_dir = upload_dirs.pop(source, None)
            if uploaded_dir is not None:
                shutil.rmtree(uploaded_dir, ignore_errors=True)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return INDEX_HTML

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(content=FAVICON_SVG, media_type="image/svg+xml")

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/health", include_in_schema=False)
    def health_alias():
        return {"status": "ok"}

    @app.post("/api/jobs")
    def create_job(request: SummarizeRequest):
        if request.mode not in ("transcript", "multimodal"):
            raise HTTPException(400, "mode must be transcript or multimodal")
        if request.output_format not in ("markdown", "json"):
            raise HTTPException(400, "output_format must be markdown or json")
        media_path = _resolve_local_media(request.source, upload_dirs)
        job = store.create(source=request.source, media_path=media_path)
        executor.submit(
            run_job,
            job.id,
            request.source,
            request.mode,
            request.output_format,
        )
        return store.as_dict(job)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return store.as_dict(job)

    @app.get("/api/jobs/{job_id}/media")
    def get_job_media(job_id: str):
        job = store.get(job_id)
        if job is None or job.media_path is None:
            raise HTTPException(404, "media not available")
        media_path = job.media_path
        if (
            not media_path.is_file()
            or media_path.suffix.lower() not in VIDEO_EXTENSIONS
        ):
            raise HTTPException(404, "media not available")
        media_type, _ = mimetypes.guess_type(str(media_path))
        return FileResponse(
            path=media_path,
            media_type=media_type or "application/octet-stream",
        )

    @app.post("/api/jobs/{job_id}/ask")
    def ask_job(job_id: str, request: AskRequest):
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        if job.status != "done":
            raise HTTPException(409, f"job is not completed (status: {job.status})")
        question = (request.question or "").strip()
        if not question:
            raise HTTPException(400, "question must not be empty")
        if job.evidence is None:
            return {
                "answer": "No evidence is available for this job.",
                "citations": [],
                "grounding": "summary",
                "found": False,
            }
        try:
            answerer = qa_factory()
            result = answerer.answer(question, job.evidence)
        except AppError as exc:
            raise HTTPException(502, str(exc))
        return {
            "answer": result.answer,
            "citations": [
                {"time": c.time, "quote": c.quote} for c in result.citations
            ],
            "grounding": result.grounding,
            "found": result.found,
        }

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...)):
        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
        target_dir = Path(tempfile.mkdtemp(prefix="video-upload-"))
        target = target_dir / f"upload{suffix}"
        with target.open("wb") as sink:
            shutil.copyfileobj(file.file, sink, length=1024 * 1024)
        upload_dirs[str(target)] = target_dir
        return {"path": str(target), "filename": file.filename}

    return app


INDEX_HTML = r"""<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Video Summarizer</title>
  <link rel="icon" type="image/svg+xml" href="/favicon.ico" />
  <style>
    :root {
      --shell-bg: #142621;
      --shell-border: #233c35;
      --shell-ink: #f4f7f5;
      --shell-muted: #bfd0c8;
      --surface-canvas: #f4f5f2;
      --surface-paper: #ffffff;
      --surface-subtle: #eaede7;
      --surface-hover: #e2e7df;
      --cinema-bg: #0e1413;
      --cinema-ink: #e8efec;
      --cinema-muted: #a9bbb4;
      --border: #d5dbd3;
      --border-strong: #9fb0a7;
      --ink: #0f172a;
      --ink-muted: #42524c;
      --placeholder: #53635d;
      --accent: #0f6b5a;
      --accent-hover: #0b5346;
      --accent-active: #083f35;
      --accent-soft: #e2f2ee;
      --accent-ink: #094a3e;
      --warn-bg: #fef3db;
      --warn-border: #e7c580;
      --warn-ink: #7c3f00;
      --error-bg: #fef2f2;
      --error-border: #efb6b6;
      --error-ink: #991b1b;
      --success-bg: #e6f6ec;
      --success-border: #a7dbba;
      --success-ink: #166534;
      --shadow-sm: 0 1px 2px rgba(20, 38, 33, 0.06);
      --shadow-md: 0 1px 2px rgba(20, 38, 33, 0.05), 0 10px 28px -14px rgba(20, 38, 33, 0.16);
      --radius-sm: 6px;
      --radius-md: 10px;
      --radius-lg: 14px;
      --ease-out: cubic-bezier(0.22, 1, 0.36, 1);
      --font-sans: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, "Helvetica Neue", sans-serif;
      --font-mono: ui-monospace, "Cascadia Code", "SFMono-Regular", Menlo, Consolas, monospace;
    }

    *, *::before, *::after { box-sizing: border-box; }
    [hidden] { display: none !important; }

    ::selection {
      background: #ccebe3;
      color: #0f172a;
    }

    html {
      background: var(--surface-canvas);
      scrollbar-color: #aebcb5 transparent;
    }

    body {
      margin: 0;
      min-block-size: 100dvh;
      font-family: var(--font-sans);
      font-size: 1rem;
      line-height: 1.55;
      background: var(--surface-canvas);
      color: #0f172a;
      accent-color: var(--accent);
      caret-color: var(--accent);
    }

    :where(a, button, input, select, textarea, [tabindex]):focus-visible {
      outline: 3px solid var(--accent);
      outline-offset: 2px;
    }

    .skip-link {
      position: absolute;
      inset-inline-start: 1rem;
      inset-block-start: 0.75rem;
      z-index: 100;
      padding: 0.6rem 1rem;
      border-radius: var(--radius-sm);
      background: var(--surface-paper);
      color: #0f172a;
      font-weight: 600;
      text-decoration: none;
      box-shadow: var(--shadow-md);
    }

    .visually-hidden:where(:not(:focus-within, :active)) {
      position: absolute !important;
      clip-path: inset(50%) !important;
      overflow: hidden !important;
      inline-size: 1px !important;
      block-size: 1px !important;
      margin: -1px !important;
      padding: 0 !important;
      border: 0 !important;
      white-space: nowrap !important;
    }

    /* Top architectural shell */
    .app-header {
      background: var(--shell-bg);
      color: var(--shell-ink);
      border-block-end: 1px solid var(--shell-border);
    }

    .header-inner {
      max-inline-size: 1380px;
      margin-inline: auto;
      padding: 0.9rem 1.5rem;
      display: flex;
      align-items: safe center;
      justify-content: space-between;
      gap: 1rem;
      flex-wrap: wrap;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      min-inline-size: 0;
    }

    .brand-mark {
      inline-size: 36px;
      block-size: 36px;
      border-radius: var(--radius-sm);
      background: #1f3c34;
      border: 1px solid #30574c;
      color: #8ee0cb;
      display: grid;
      place-items: center;
      flex: 0 0 auto;
    }

    .brand-copy {
      min-inline-size: 0;
    }

    .brand h1 {
      margin: 0;
      font-size: 1.25rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      line-height: 1.2;
      color: var(--shell-ink);
      text-wrap: balance;
    }

    .brand .sub {
      margin: 0.15rem 0 0;
      font-size: 0.875rem;
      color: var(--shell-muted);
      line-height: 1.35;
    }

    .header-actions {
      display: flex;
      align-items: center;
      gap: 0.6rem;
    }

    .btn-shell {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      min-block-size: 40px;
      padding: 0.45rem 0.9rem;
      border: 1px solid #355d52;
      border-radius: var(--radius-sm);
      background: #1d362f;
      color: var(--shell-ink);
      font: inherit;
      font-size: 0.875rem;
      font-weight: 600;
      cursor: pointer;
      transition: background-color 160ms var(--ease-out), border-color 160ms var(--ease-out);
    }

    .btn-shell:hover {
      background: #27483f;
      border-color: #4a7c6e;
    }

    .btn-shell:focus-visible {
      outline-color: #8ee0cb;
    }

    /* Main layout container */
    main {
      max-inline-size: 1380px;
      margin-inline: auto;
      padding: 1.5rem 1.5rem 3.5rem;
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 1.25rem;
    }

    /* Intake panel */
    .intake-panel {
      max-inline-size: 940px;
      inline-size: 100%;
      margin-inline: auto;
      transition: max-inline-size 200ms var(--ease-out);
    }

    .intake-panel.is-studio-open {
      max-inline-size: 100%;
    }

    form#form {
      background: var(--surface-paper);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 1.5rem;
      box-shadow: var(--shadow-sm);
      display: grid;
      gap: 1.15rem;
    }

    .intake-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr);
      gap: 1.15rem;
      align-items: start;
    }

    .field {
      display: flex;
      flex-direction: column;
      gap: 0.35rem;
      min-inline-size: 0;
    }

    label {
      font-weight: 600;
      font-size: 0.9rem;
      color: #0f172a;
      line-height: 1.3;
    }

    .hint {
      margin: 0;
      color: var(--ink-muted);
      font-size: 0.825rem;
      line-height: 1.4;
    }

    input[type="text"],
    input[type="file"],
    select,
    textarea {
      inline-size: 100%;
      min-block-size: 44px;
      padding: 0.6rem 0.8rem;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      font: inherit;
      font-size: max(1rem, 1em);
      color: #0f172a;
      background: #ffffff;
      transition: border-color 150ms var(--ease-out), box-shadow 150ms var(--ease-out);
    }

    input[type="text"]:hover,
    select:hover,
    textarea:hover {
      border-color: #6b8177;
    }

    input[type="text"]:focus,
    select:focus,
    textarea:focus {
      border-color: var(--accent);
    }

    input[type="text"]::placeholder,
    textarea::placeholder {
      color: var(--placeholder);
      opacity: 1;
    }

    input[aria-invalid="true"],
    textarea[aria-invalid="true"] {
      border-color: var(--error-ink);
      background: #fffafa;
    }

    /* Styled file dropzone wrapper preserving native file input */
    .file-box {
      position: relative;
      display: grid;
      gap: 0.35rem;
    }

    input[type="file"] {
      padding: 0.42rem 0.6rem;
      font-size: 0.92rem;
      background: var(--surface-subtle);
      border: 1px dashed var(--border-strong);
      cursor: pointer;
    }

    input[type="file"]:hover,
    input[type="file"].is-dragover {
      background: var(--accent-soft);
      border-color: var(--accent);
    }

    input[type="file"]::file-selector-button {
      margin-inline-end: 0.65rem;
      padding: 0.4rem 0.7rem;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      background: var(--surface-paper);
      color: #0f172a;
      font: inherit;
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
    }

    .file-meta {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
      font-size: 0.825rem;
      color: var(--accent-ink);
      background: var(--accent-soft);
      border: 1px solid #b5ded3;
      border-radius: var(--radius-sm);
      padding: 0.35rem 0.65rem;
    }

    .file-meta[hidden] { display: none; }

    .file-meta-name {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 600;
    }

    .btn-link {
      border: 0;
      background: transparent;
      color: var(--accent-ink);
      font: inherit;
      font-size: 0.825rem;
      font-weight: 600;
      text-decoration: underline;
      text-underline-offset: 2px;
      padding: 0.2rem 0.35rem;
      min-block-size: 28px;
      cursor: pointer;
    }

    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1rem;
    }

    .form-footer {
      display: flex;
      align-items: safe center;
      justify-content: space-between;
      gap: 1rem;
      flex-wrap: wrap;
      padding-block-start: 0.25rem;
    }

    /* Buttons */
    button {
      font: inherit;
    }

    .btn-primary {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 0.5rem;
      min-block-size: 44px;
      padding: 0.65rem 1.25rem;
      border: 1px solid transparent;
      border-radius: var(--radius-sm);
      background: var(--accent);
      color: #ffffff;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      transition: background-color 150ms var(--ease-out), transform 100ms var(--ease-out);
    }

    .btn-primary:hover:not(:disabled) { background: var(--accent-hover); }
    .btn-primary:active:not(:disabled) { background: var(--accent-active); transform: translateY(1px); }
    .btn-primary:disabled { opacity: 0.6; cursor: wait; }

    .btn-secondary {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 0.4rem;
      min-block-size: 38px;
      padding: 0.45rem 0.85rem;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      background: var(--surface-paper);
      color: #0f172a;
      font-size: 0.875rem;
      font-weight: 600;
      cursor: pointer;
      transition: background-color 150ms var(--ease-out), border-color 150ms var(--ease-out);
    }

    .btn-secondary:hover:not(:disabled) {
      background: var(--surface-subtle);
      border-color: #6b8177;
    }

    .btn-secondary:disabled { opacity: 0.55; cursor: not-allowed; }

    /* Status & Error feedback */
    .feedback-stack {
      display: grid;
      gap: 0.65rem;
      max-inline-size: 920px;
      inline-size: 100%;
      margin-inline: auto;
    }

    .feedback-stack.is-studio-open {
      max-inline-size: 100%;
    }

    .status-wrap {
      display: flex;
      align-items: center;
      gap: 0.65rem;
      min-block-size: 0;
    }

    #status {
      display: flex;
      align-items: center;
      gap: 0.6rem;
      min-block-size: 0;
      font-size: 0.9rem;
      font-weight: 600;
      color: var(--accent-ink);
      font-variant-numeric: tabular-nums;
    }

    #status:empty { display: none; }

    #status.is-running {
      inline-size: 100%;
      padding: 0.7rem 1rem;
      border-radius: var(--radius-md);
      background: var(--accent-soft);
      border: 1px solid #b5ded3;
    }

    #status.is-done {
      inline-size: 100%;
      padding: 0.55rem 0.95rem;
      border-radius: var(--radius-md);
      background: var(--success-bg);
      border: 1px solid var(--success-border);
      color: var(--success-ink);
    }

    .status-dot {
      inline-size: 9px;
      block-size: 9px;
      border-radius: 50%;
      background: currentColor;
      flex: 0 0 auto;
    }

    #status.is-running .status-dot {
      animation: pulse-dot 1.3s ease-in-out infinite;
    }

    @keyframes pulse-dot {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.4; transform: scale(0.8); }
    }

    #error {
      display: none;
      padding: 0.85rem 1rem;
      border-radius: var(--radius-md);
      background: var(--error-bg);
      border: 1px solid var(--error-border);
      color: var(--error-ink);
      font-size: 0.925rem;
      line-height: 1.45;
      white-space: pre-wrap;
    }

    /* Two-column Study Studio */
    .studio {
      display: grid;
      grid-template-columns: minmax(0, 1.18fr) minmax(380px, 0.92fr);
      gap: 1.25rem;
      align-items: start;
    }

    .studio[hidden] { display: none; }

    /* Left Sticky Video Screening Monitor */
    #video-stage {
      position: sticky;
      inset-block-start: 1rem;
      background: var(--surface-paper);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-md);
      overflow: clip;
      min-inline-size: 0;
    }

    .video-frame {
      position: relative;
      inline-size: 100%;
      aspect-ratio: 16 / 9;
      background: var(--cinema-bg);
      display: grid;
      place-items: center;
    }

    .video-frame video,
    .video-frame iframe {
      display: block;
      inline-size: 100%;
      block-size: 100%;
      border: 0;
      background: #000000;
    }

    .video-frame [hidden] { display: none; }

    .video-fallback {
      padding: 1.75rem;
      text-align: center;
      color: var(--cinema-ink);
      display: grid;
      gap: 0.75rem;
      justify-items: center;
      max-inline-size: 46ch;
    }

    .video-fallback[hidden] { display: none; }

    .video-fallback p {
      margin: 0;
      font-size: 0.925rem;
      color: var(--cinema-muted);
      line-height: 1.5;
    }

    .video-fallback .fallback-title {
      color: var(--cinema-ink);
      font-weight: 600;
      font-size: 1rem;
    }

    .video-external-link {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      min-block-size: 40px;
      padding: 0.5rem 0.95rem;
      border-radius: var(--radius-sm);
      background: var(--accent);
      color: #ffffff;
      text-decoration: none;
      font-size: 0.875rem;
      font-weight: 600;
    }

    .video-external-link:hover { background: var(--accent-hover); }

    .video-toolbar {
      padding: 0.85rem 1.05rem;
      background: var(--surface-subtle);
      border-block-start: 1px solid var(--border);
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 0.65rem;
    }

    .video-meta-row {
      display: flex;
      align-items: safe center;
      justify-content: space-between;
      gap: 0.65rem;
      flex-wrap: wrap;
      min-inline-size: 0;
    }

    .video-source-info {
      display: flex;
      align-items: center;
      gap: 0.55rem;
      min-inline-size: 0;
      flex: 1 1 0;
      overflow: hidden;
    }

    .video-toolbar-actions {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      flex: 0 0 auto;
    }

    .toolbar-ext-link {
      display: inline-flex;
      align-items: center;
      gap: 0.3rem;
      padding: 0.22rem 0.55rem;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      background: var(--surface-paper);
      color: #0f172a;
      font-size: 0.78rem;
      font-weight: 600;
      text-decoration: none;
      white-space: nowrap;
      transition: background-color 140ms var(--ease-out), border-color 140ms var(--ease-out);
    }

    .toolbar-ext-link:hover {
      background: var(--surface-hover);
      border-color: var(--accent);
      color: var(--accent-ink);
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 0.3rem;
      padding: 0.2rem 0.55rem;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 600;
      line-height: 1.2;
      white-space: nowrap;
      border: 1px solid transparent;
    }

    .badge-source {
      background: var(--surface-paper);
      border-color: var(--border-strong);
      color: #0f172a;
    }

    .badge-transcript {
      background: var(--accent-soft);
      border-color: #b5ded3;
      color: var(--accent-ink);
    }

    .badge-summary {
      background: var(--warn-bg);
      border-color: var(--warn-border);
      color: var(--warn-ink);
    }

    .badge-missing {
      background: var(--surface-subtle);
      border-color: var(--border-strong);
      color: var(--ink-muted);
    }

    .video-source-label {
      font-size: 0.875rem;
      font-weight: 600;
      color: #0f172a;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      min-inline-size: 0;
    }

    .seek-feedback {
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--accent-ink);
      background: var(--accent-soft);
      border: 1px solid #b5ded3;
      border-radius: 999px;
      padding: 0.18rem 0.6rem;
      font-variant-numeric: tabular-nums;
    }

    .seek-feedback:empty { display: none; }

    .native-controls {
      display: flex;
      align-items: safe center;
      justify-content: space-between;
      gap: 0.65rem;
      flex-wrap: wrap;
      padding-block-start: 0.55rem;
      border-block-start: 1px solid var(--border);
    }

    .native-controls[hidden] { display: none; }

    .speed-group {
      display: flex;
      align-items: center;
      gap: 0.3rem;
      flex-wrap: wrap;
    }

    .speed-label {
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--ink-muted);
      margin-inline-end: 0.2rem;
    }

    .speed-btn {
      min-block-size: 30px;
      min-inline-size: 40px;
      padding: 0.2rem 0.45rem;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      background: var(--surface-paper);
      color: #0f172a;
      font-size: 0.78rem;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      cursor: pointer;
      transition: background-color 140ms var(--ease-out), border-color 140ms var(--ease-out);
    }

    .speed-btn:hover { background: var(--surface-hover); }

    .speed-btn[aria-pressed="true"] {
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }

    .time-actions {
      display: flex;
      align-items: center;
      gap: 0.6rem;
      flex-wrap: wrap;
    }

    .video-time {
      font-family: var(--font-mono);
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--ink-muted);
      font-variant-numeric: tabular-nums;
    }

    .btn-cite-time {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      min-block-size: 32px;
      padding: 0.25rem 0.65rem;
      border: 1px solid #9dc9bd;
      border-radius: var(--radius-sm);
      background: var(--accent-soft);
      color: var(--accent-ink);
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      transition: background-color 140ms var(--ease-out);
    }

    .btn-cite-time:hover { background: #d0ebe4; }

    .skip-group {
      display: inline-flex;
      align-items: center;
      gap: 0.25rem;
    }

    .skip-btn {
      min-block-size: 30px;
      padding: 0.2rem 0.48rem;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      background: var(--surface-paper);
      color: #0f172a;
      font-size: 0.78rem;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      cursor: pointer;
      transition: background-color 140ms var(--ease-out), border-color 140ms var(--ease-out);
    }

    .skip-btn:hover {
      background: var(--surface-hover);
      border-color: var(--accent);
      color: var(--accent-ink);
    }

    /* Quick-jump chapters rail directly below video player */
    .video-chapters {
      padding: 0.75rem 1.05rem 0.9rem;
      background: var(--surface-paper);
      border-block-start: 1px solid var(--border);
      display: grid;
      gap: 0.5rem;
    }

    .chapters-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
    }

    .chapters-title {
      font-size: 0.8rem;
      font-weight: 700;
      color: var(--ink-muted);
    }

    .chapters-list {
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      max-block-size: 96px;
      overflow-y: auto;
      scrollbar-gutter: stable;
    }

    .chapter-chip {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      max-inline-size: 100%;
      min-block-size: 30px;
      padding: 0.22rem 0.55rem;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      background: var(--surface-subtle);
      color: #0f172a;
      font-size: 0.8rem;
      cursor: pointer;
      transition: background-color 140ms var(--ease-out), border-color 140ms var(--ease-out);
    }

    .chapter-chip:hover {
      background: var(--accent-soft);
      border-color: var(--accent);
    }

    .chapter-chip-time {
      font-family: var(--font-mono);
      font-weight: 700;
      color: var(--accent-ink);
      font-variant-numeric: tabular-nums;
      flex: 0 0 auto;
    }

    .chapter-chip-desc {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      color: var(--ink-muted);
    }

    /* Right Study Column */
    .study-column {
      min-inline-size: 0;
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 1rem;
    }

    .state-card {
      background: var(--surface-paper);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 1.5rem;
      display: grid;
      gap: 1rem;
      box-shadow: var(--shadow-sm);
    }

    .state-card h2 {
      margin: 0;
      font-size: 1.08rem;
      color: #0f172a;
      text-wrap: balance;
    }

    .state-card p {
      margin: 0;
      font-size: 0.92rem;
      color: var(--ink-muted);
      line-height: 1.55;
    }

    .state-card-error {
      border-color: var(--error-border);
      background: #fffcfc;
    }

    .error-detail-box {
      padding: 0.75rem 0.9rem;
      border-radius: var(--radius-sm);
      background: var(--error-bg);
      border: 1px solid var(--error-border);
      color: var(--error-ink);
      font-family: var(--font-mono);
      font-size: 0.84rem;
      line-height: 1.5;
      white-space: pre-wrap;
      word-break: break-word;
    }

    .state-actions {
      display: flex;
      align-items: center;
      gap: 0.6rem;
      flex-wrap: wrap;
    }

    .stage-steps {
      list-style: none;
      margin: 0;
      padding: 0;
      display: grid;
      gap: 0.5rem;
    }

    .stage-step {
      display: flex;
      align-items: center;
      gap: 0.6rem;
      font-size: 0.875rem;
      color: var(--ink-muted);
    }

    .stage-step-dot {
      inline-size: 10px;
      block-size: 10px;
      border-radius: 50%;
      border: 2px solid var(--border-strong);
      background: transparent;
      flex: 0 0 auto;
    }

    .stage-step.is-active {
      color: var(--accent-ink);
      font-weight: 600;
    }

    .stage-step.is-active .stage-step-dot {
      border-color: var(--accent);
      background: var(--accent);
    }

    .stage-step.is-done {
      color: var(--success-ink);
    }

    .stage-step.is-done .stage-step-dot {
      border-color: var(--success-ink);
      background: var(--success-ink);
    }

    .processing-placeholder {
      background: var(--surface-paper);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      padding: 1.5rem;
      display: grid;
      gap: 1rem;
      box-shadow: var(--shadow-sm);
    }

    .processing-placeholder[hidden] { display: none; }

    .processing-placeholder h2 {
      margin: 0;
      font-size: 1.05rem;
      color: #0f172a;
    }

    .processing-placeholder p {
      margin: 0;
      font-size: 0.92rem;
      color: var(--ink-muted);
    }

    .skeleton-lines {
      display: grid;
      gap: 0.6rem;
    }

    .skeleton-bar {
      block-size: 12px;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--surface-subtle) 25%, #dfe5dd 50%, var(--surface-subtle) 75%);
      background-size: 200% 100%;
      animation: shimmer 1.6s linear infinite;
    }

    .skeleton-bar.w-60 { inline-size: 60%; }
    .skeleton-bar.w-90 { inline-size: 92%; }
    .skeleton-bar.w-80 { inline-size: 78%; }

    @keyframes shimmer {
      from { background-position: 200% 0; }
      to { background-position: -200% 0; }
    }

    /* Result & Q&A Studio Panel */
    #result-card {
      display: none;
      background: var(--surface-paper);
      border: 1px solid var(--border);
      border-radius: var(--radius-lg);
      box-shadow: var(--shadow-md);
      overflow: clip;
      min-inline-size: 0;
    }

    #result-card.is-visible {
      display: flex;
      flex-direction: column;
    }

    .studio-panel-header {
      padding: 0.75rem 1rem;
      background: var(--surface-subtle);
      border-block-end: 1px solid var(--border);
      display: flex;
      align-items: safe center;
      justify-content: space-between;
      gap: 0.75rem;
      flex-wrap: wrap;
    }

    .tablist {
      display: inline-flex;
      align-items: center;
      gap: 0.25rem;
      padding: 0.22rem;
      background: #dce2da;
      border-radius: var(--radius-md);
    }

    .tab-btn {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      min-block-size: 36px;
      padding: 0.35rem 0.85rem;
      border: 0;
      border-radius: var(--radius-sm);
      background: transparent;
      color: var(--ink-muted);
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
      transition: background-color 150ms var(--ease-out), color 150ms var(--ease-out);
    }

    .tab-btn:hover { color: #0f172a; }

    .tab-btn[aria-selected="true"] {
      background: var(--surface-paper);
      color: #0f172a;
      box-shadow: var(--shadow-sm);
    }

    .tab-count {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-inline-size: 20px;
      block-size: 20px;
      padding-inline: 0.35rem;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent-ink);
      font-size: 0.75rem;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }

    .actions {
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }

    .panel-scroll {
      padding: 1.25rem 1.35rem 1.4rem;
      max-block-size: min(60dvh, 620px);
      overflow-y: auto;
      scrollbar-gutter: stable;
      overscroll-behavior: contain;
    }

    .panel-scroll [hidden] { display: none; }

    .seek-tip {
      margin: 0 0 1rem;
      padding: 0.55rem 0.75rem;
      border-radius: var(--radius-sm);
      background: var(--surface-subtle);
      color: var(--ink-muted);
      font-size: 0.825rem;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }

    .seek-tip[hidden] { display: none; }

    /* Summary typography (Read mode rigor inside Operate shell) */
    .markdown-body {
      max-inline-size: 68ch;
      line-height: 1.65;
      color: #0f172a;
      font-size: 0.96rem;
    }

    .markdown-body h1,
    .markdown-body h2,
    .markdown-body h3,
    .markdown-body h4 {
      margin: 1.5rem 0 0.55rem;
      line-height: 1.3;
      color: #0f172a;
      letter-spacing: -0.015em;
      text-wrap: balance;
    }

    .markdown-body h1 { font-size: 1.28rem; }
    .markdown-body h2 {
      font-size: 1.08rem;
      padding-block-end: 0.35rem;
      border-block-end: 1px solid var(--surface-subtle);
    }
    .markdown-body h3 { font-size: 0.98rem; }
    .markdown-body h4 { font-size: 0.94rem; }

    .markdown-body h1:first-child,
    .markdown-body h2:first-child { margin-block-start: 0; }

    .markdown-body p { margin: 0 0 0.85rem; }

    .markdown-body ul {
      margin: 0 0 1rem;
      padding-inline-start: 1.35rem;
    }

    .markdown-body ol {
      margin: 0 0 1rem;
      padding-inline-start: 0;
      list-style: none;
      counter-reset: conclusion-item;
      display: grid;
      gap: 0.55rem;
    }

    .markdown-body ol > li {
      counter-increment: conclusion-item;
      display: grid;
      grid-template-columns: 1.65rem minmax(0, 1fr);
      gap: 0.55rem;
      align-items: start;
      margin: 0;
    }

    .markdown-body ol > li::before {
      content: counter(conclusion-item);
      display: inline-grid;
      place-items: center;
      inline-size: 1.55rem;
      block-size: 1.55rem;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent-ink);
      font-size: 0.78rem;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      margin-block-start: 0.1rem;
    }

    .markdown-body ul li { margin: 0.4rem 0; }

    .markdown-body code {
      font-family: var(--font-mono);
      font-size: 0.87em;
      background: var(--surface-subtle);
      padding: 0.12rem 0.35rem;
      border-radius: 4px;
      white-space: nowrap;
    }

    pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: var(--font-mono);
      font-size: 0.86rem;
      line-height: 1.5;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      padding: 0.95rem;
      border-radius: var(--radius-md);
      overflow-x: auto;
    }

    .markdown-body pre code {
      background: transparent;
      padding: 0;
      white-space: pre-wrap;
    }

    /* Interactive timestamp chips */
    .ts-chip {
      display: inline-flex;
      align-items: center;
      gap: 0.25rem;
      padding: 0.1rem 0.45rem;
      margin-inline: 0.1rem;
      border: 1px solid #9dc9bd;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent-ink);
      font-family: var(--font-mono);
      font-size: 0.82em;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      line-height: 1.35;
      cursor: pointer;
      vertical-align: baseline;
      transition: background-color 140ms var(--ease-out), border-color 140ms var(--ease-out), color 140ms var(--ease-out);
    }

    .ts-chip:hover {
      background: var(--accent);
      border-color: var(--accent);
      color: #ffffff;
    }

    .ts-chip.is-active {
      background: var(--accent-active);
      border-color: var(--accent-active);
      color: #ffffff;
    }

    /* Q&A Thread & Empty State */
    .qa-empty {
      padding: 1.15rem 0.5rem;
      display: grid;
      gap: 0.85rem;
    }

    .qa-empty[hidden] { display: none; }

    .qa-empty h3 {
      margin: 0;
      font-size: 1rem;
      color: #0f172a;
    }

    .qa-empty p {
      margin: 0;
      font-size: 0.9rem;
      color: var(--ink-muted);
      max-inline-size: 52ch;
    }

    .starter-list {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
    }

    .starter-chip {
      min-block-size: 36px;
      padding: 0.4rem 0.75rem;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      background: var(--surface-subtle);
      color: #0f172a;
      font-size: 0.84rem;
      font-weight: 500;
      text-align: start;
      cursor: pointer;
      transition: background-color 150ms var(--ease-out), border-color 150ms var(--ease-out);
    }

    .starter-chip:hover {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent-ink);
    }

    /* Q&A Notes Export Bar */
    .qa-notes-bar {
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      gap: 0.55rem;
      padding-block-end: 0.8rem;
      margin-block-end: 0.8rem;
      border-block-end: 1px solid var(--border);
    }

    .btn-notes-export {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 0.45rem;
      min-block-size: 38px;
      padding: 0.45rem 0.9rem;
      border: 1px solid #9dc9bd;
      border-radius: var(--radius-sm);
      background: var(--accent-soft);
      color: var(--accent-ink);
      font-size: 0.875rem;
      font-weight: 600;
      cursor: pointer;
      transition: background-color 150ms var(--ease-out), border-color 150ms var(--ease-out);
    }

    .btn-notes-export:hover {
      background: #d0ebe4;
      border-color: var(--accent);
    }

    .btn-notes-export:active {
      background: #bfe3da;
    }

    .qa-notes-status {
      inline-size: 100%;
      padding: 0.5rem 0.75rem;
      border-radius: var(--radius-sm);
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      color: var(--warn-ink);
      font-size: 0.84rem;
      font-weight: 600;
      line-height: 1.4;
    }

    .qa-notes-status:empty { display: none; }

    #qa-answers {
      list-style: none;
      padding: 0;
      margin: 0;
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 0;
    }

    .qa-item {
      padding: 1rem 0;
      border-block-end: 1px solid var(--border);
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 0.55rem;
      min-inline-size: 0;
    }

    .qa-item:first-child { padding-block-start: 0.15rem; }
    .qa-item:last-child { border-block-end: 0; padding-block-end: 0.25rem; }

    .qa-item-pending .qa-a {
      color: var(--ink-muted);
      font-style: italic;
    }

    .qa-item-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 0.65rem;
      flex-wrap: wrap;
    }

    .qa-q {
      margin: 0;
      font-size: 0.94rem;
      font-weight: 700;
      color: #0f172a;
      line-height: 1.4;
    }

    .qa-a {
      margin: 0;
      font-size: 0.93rem;
      line-height: 1.6;
      color: #0f172a;
      white-space: pre-wrap;
    }

    .qa-cites {
      display: grid;
      gap: 0.45rem;
      padding-block-start: 0.55rem;
      border-block-start: 1px solid var(--border);
    }

    .qa-cites-label {
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--ink-muted);
    }

    .qa-cite-row {
      display: flex;
      align-items: flex-start;
      gap: 0.5rem;
      font-size: 0.85rem;
      line-height: 1.45;
      color: var(--ink-muted);
    }

    .qa-cite-quote {
      margin: 0;
      flex: 1 1 auto;
      min-inline-size: 0;
    }

    /* Always-visible Q&A Dock inside result-card */
    #qa-section {
      padding: 0.95rem 1.15rem 1.05rem;
      background: var(--surface-subtle);
      border-block-start: 1px solid var(--border);
      display: grid;
      gap: 0.5rem;
    }

    #qa-section label {
      display: block;
      font-size: 0.875rem;
      font-weight: 600;
      color: #0f172a;
    }

    #qa-form {
      display: flex;
      align-items: stretch;
      gap: 0.55rem;
      padding: 0;
      margin: 0;
      border: 0;
      background: transparent;
      box-shadow: none;
    }

    #qa-question {
      flex: 1 1 auto;
      min-inline-size: 0;
    }

    #qa-submit {
      flex: 0 0 auto;
      white-space: nowrap;
    }

    #qa-error {
      margin: 0;
      color: var(--error-ink);
      font-size: 0.84rem;
      font-weight: 600;
    }

    #qa-error:empty { display: none; }

    /* Responsive Breakpoints */
    @media (max-width: 1020px) {
      .studio {
        grid-template-columns: minmax(0, 1fr);
      }

      #video-stage {
        position: static;
      }

      .panel-scroll {
        max-block-size: none;
        overflow-y: visible;
      }
    }

    @media (max-width: 760px) {
      .intake-grid {
        grid-template-columns: minmax(0, 1fr);
      }
    }

    @media (max-width: 620px) {
      .header-inner { padding: 0.8rem 1rem; }
      main { padding: 1rem 1rem 2.5rem; }
      form#form { padding: 1.1rem; }
      .row { grid-template-columns: minmax(0, 1fr); }
      #qa-form { flex-direction: column; }
      .panel-scroll { padding: 1rem; }
    }

    @media (pointer: coarse) {
      input[type="text"],
      input[type="file"],
      select,
      textarea,
      .btn-primary,
      .btn-secondary,
      .btn-notes-export,
      .tab-btn {
        min-block-size: 48px;
      }
    }

    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
      }
    }

    @media (forced-colors: active) {
      .btn-primary,
      .btn-notes-export,
      .tab-btn[aria-selected="true"],
      .speed-btn[aria-pressed="true"],
      .ts-chip {
        border: 1px solid ButtonText;
      }
    }
  </style>
</head>
<body>
  <a href="#main-content" class="skip-link visually-hidden">Ir al contenido principal</a>

  <header class="app-header">
    <div class="header-inner">
      <div class="brand">
        <span class="brand-mark" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round">
            <rect x="2.5" y="4" width="19" height="16" rx="3"></rect>
            <polygon points="10 9 15.5 12 10 15 10 9" fill="currentColor" stroke="none"></polygon>
          </svg>
        </span>
        <div class="brand-copy">
          <h1>Video Summarizer</h1>
          <p class="sub">Resume clases y videos largos, reproduce el video y haz preguntas con citas exactas.</p>
        </div>
      </div>
      <div class="header-actions">
        <button id="toggle-intake" class="btn-shell" type="button" aria-expanded="true" aria-controls="intake-panel" hidden>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <line x1="12" y1="5" x2="12" y2="19"></line>
            <line x1="5" y1="12" x2="19" y2="12"></line>
          </svg>
          <span id="toggle-intake-label">Cambiar video</span>
        </button>
      </div>
    </div>
  </header>

  <main id="main-content" tabindex="-1">
    <section id="intake-panel" class="intake-panel">
      <form id="form" aria-label="Configurar video para resumir">
        <div class="intake-grid">
          <div class="field">
            <label for="source">Enlace del video o ruta local</label>
            <input
              id="source"
              name="source"
              type="text"
              placeholder="https://youtu.be/... o ruta local del video"
              aria-describedby="source-hint"
              autocorrect="off"
              autocapitalize="none"
              spellcheck="false"
              enterkeyhint="go"
            />
            <p id="source-hint" class="hint">Compatible con YouTube, Vimeo, X/Twitter, enlaces directos o archivos en tu equipo.</p>
          </div>

          <div class="field">
            <label for="file">O sube un archivo de video</label>
            <div class="file-box">
              <input
                id="file"
                name="file"
                type="file"
                accept="video/*,.mkv,.webm,.mov"
                aria-describedby="file-hint"
              />
              <div id="file-meta" class="file-meta" hidden>
                <span id="file-meta-name" class="file-meta-name"></span>
                <button id="file-clear" class="btn-link" type="button">Quitar</button>
              </div>
            </div>
            <p id="file-hint" class="hint">Si seleccionas un archivo, se reproducirá directo en tu navegador sin subir copias extra.</p>
          </div>
        </div>

        <div class="row">
          <div class="field">
            <label for="mode">Nivel de análisis</label>
            <select id="mode" name="mode">
              <option value="transcript">Solo audio (más rápido y económico)</option>
              <option value="multimodal">Video y audio (analiza diapositivas y visuales, mayor costo)</option>
            </select>
          </div>
          <div class="field">
            <label for="format">Formato del resultado</label>
            <select id="format" name="format">
              <option value="markdown">Reporte legible (Markdown)</option>
              <option value="json">Datos estructurados (JSON)</option>
            </select>
          </div>
        </div>

        <div class="form-footer">
          <p class="hint">Mientras ves el video podrás consultar el resumen, saltar a cada minuto y hacer preguntas específicas.</p>
          <button id="submit" class="btn-primary" type="submit">
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <polygon points="6 4 20 12 6 20 6 4"></polygon>
            </svg>
            <span id="submit-label">Generar resumen</span>
          </button>
        </div>
      </form>
    </section>

    <div id="feedback-stack" class="feedback-stack">
      <div id="status" aria-live="polite"></div>
      <div id="error" role="alert"></div>
    </div>

    <section id="studio" class="studio" hidden>
      <div id="video-stage">
        <div class="video-frame">
          <video id="video-player" controls playsinline preload="metadata" hidden></video>
          <iframe
            id="video-embed"
            title="Reproductor de video"
            referrerpolicy="strict-origin-when-cross-origin"
            allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
            allowfullscreen
            hidden
          ></iframe>
          <div id="video-fallback" class="video-fallback" hidden>
            <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <rect x="2.5" y="4" width="19" height="16" rx="3"></rect>
              <line x1="2.5" y1="9" x2="21.5" y2="9"></line>
              <polygon points="10.5 12 15 14.5 10.5 17 10.5 12" fill="currentColor" stroke="none"></polygon>
            </svg>
            <p class="fallback-title" id="video-fallback-title">Vista previa no disponible para este enlace</p>
            <p id="video-fallback-text">Este sitio no permite incrustar el reproductor directamente. Puedes abrir el video original mientras revisas el resumen y haces preguntas.</p>
            <a id="video-external-link" class="video-external-link" href="#" target="_blank" rel="noopener noreferrer" hidden>Abrir video original</a>
          </div>
        </div>

        <div class="video-toolbar">
          <div class="video-meta-row">
            <div class="video-source-info">
              <span id="video-source-badge" class="badge badge-source">Video</span>
              <span id="video-source-label" class="video-source-label">Sin fuente activa</span>
            </div>
            <div class="video-toolbar-actions">
              <span id="seek-feedback" class="seek-feedback" aria-live="polite"></span>
              <a id="toolbar-ext-link" class="toolbar-ext-link" href="#" target="_blank" rel="noopener noreferrer" hidden>Abrir enlace</a>
            </div>
          </div>

          <div id="native-controls" class="native-controls" hidden>
            <div class="speed-group" role="group" aria-label="Velocidad y saltos de reproducción">
              <div class="skip-group">
                <button id="skip-back" type="button" class="skip-btn" aria-label="Retroceder 10 segundos">-10s</button>
                <button id="skip-forward" type="button" class="skip-btn" aria-label="Adelantar 10 segundos">+10s</button>
              </div>
              <span class="speed-label">Velocidad</span>
              <button type="button" class="speed-btn" data-speed="0.75" aria-pressed="false">0.75x</button>
              <button type="button" class="speed-btn" data-speed="1" aria-pressed="true">1x</button>
              <button type="button" class="speed-btn" data-speed="1.25" aria-pressed="false">1.25x</button>
              <button type="button" class="speed-btn" data-speed="1.5" aria-pressed="false">1.5x</button>
              <button type="button" class="speed-btn" data-speed="2" aria-pressed="false">2x</button>
            </div>
            <div class="time-actions">
              <span id="video-time" class="video-time">00:00 / 00:00</span>
              <button id="ask-current-time" type="button" class="btn-cite-time">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                  <circle cx="12" cy="12" r="9"></circle>
                  <polyline points="12 7 12 12 15.5 14"></polyline>
                </svg>
                <span>Preguntar sobre este minuto</span>
              </button>
            </div>
          </div>
        </div>

        <div id="video-chapters" class="video-chapters" hidden>
          <div class="chapters-head">
            <span class="chapters-title">Momentos clave del video</span>
          </div>
          <div id="chapters-list" class="chapters-list"></div>
        </div>
      </div>

      <div class="study-column">
        <div id="preview-ready-panel" class="state-card" hidden>
          <h2>Video listo para analizar</h2>
          <p>Ya puedes reproducir y explorar el video a la izquierda. Cuando quieras obtener el resumen con marcas de tiempo y habilitar las preguntas, inicia el análisis.</p>
          <div class="state-actions">
            <button id="preview-start-btn" class="btn-primary" type="button">Generar resumen ahora</button>
          </div>
        </div>

        <div id="processing-placeholder" class="processing-placeholder" hidden>
          <h2>Preparando tu resumen y transcripción</h2>
          <p>Puedes reproducir y adelantar el video a la izquierda mientras procesamos el contenido. Al terminar se abrirán automáticamente el resumen y el panel de preguntas.</p>
          <ol class="stage-steps" aria-label="Progreso del análisis">
            <li id="step-ingest" class="stage-step is-active"><span class="stage-step-dot" aria-hidden="true"></span><span>Preparar video y pista de audio</span></li>
            <li id="step-transcribe" class="stage-step"><span class="stage-step-dot" aria-hidden="true"></span><span>Transcribir contenido con marcas de tiempo</span></li>
            <li id="step-summarize" class="stage-step"><span class="stage-step-dot" aria-hidden="true"></span><span>Generar resumen y habilitar preguntas</span></li>
          </ol>
          <div class="skeleton-lines" aria-hidden="true">
            <div class="skeleton-bar w-60"></div>
            <div class="skeleton-bar w-90"></div>
            <div class="skeleton-bar w-80"></div>
          </div>
        </div>

        <div id="error-panel" class="state-card state-card-error" hidden>
          <h2>No se pudo completar el análisis</h2>
          <p>El video sigue disponible a la izquierda, pero ocurrió un problema al generar el resumen y las preguntas:</p>
          <div id="error-panel-detail" class="error-detail-box"></div>
          <div class="state-actions">
            <button id="retry-job-btn" class="btn-primary" type="button">Reintentar análisis</button>
            <button id="change-source-btn" class="btn-secondary" type="button">Cambiar video</button>
          </div>
        </div>

        <section id="result-card">
          <div class="studio-panel-header">
            <div class="tablist" role="tablist" aria-label="Secciones de estudio">
              <button
                id="tab-summary"
                class="tab-btn"
                type="button"
                role="tab"
                aria-selected="true"
                aria-controls="panel-summary"
                tabindex="0"
              >Resumen</button>
              <button
                id="tab-qa"
                class="tab-btn"
                type="button"
                role="tab"
                aria-selected="false"
                aria-controls="panel-qa"
                tabindex="-1"
              >
                <span>Preguntas</span>
                <span id="qa-count" class="tab-count">0</span>
              </button>
            </div>
            <div class="actions">
              <button id="download" class="btn-secondary" type="button">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                  <polyline points="7 10 12 15 17 10"></polyline>
                  <line x1="12" y1="15" x2="12" y2="3"></line>
                </svg>
                <span id="download-label">Descargar</span>
              </button>
            </div>
          </div>

          <div class="panel-scroll">
            <div id="panel-summary" role="tabpanel" aria-labelledby="tab-summary">
              <p id="seek-tip" class="seek-tip" hidden>
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                  <circle cx="12" cy="12" r="9"></circle>
                  <polyline points="12 7 12 12 15 14"></polyline>
                </svg>
                <span>Haz clic en cualquier marca de tiempo para saltar directamente a ese momento del video.</span>
              </p>
              <div id="result-rendered" class="markdown-body" style="display:none;"></div>
              <pre id="result" style="display:none;"></pre>
            </div>

            <div id="panel-qa" role="tabpanel" aria-labelledby="tab-qa" hidden>
              <div class="qa-notes-bar">
                <button id="download-notes" class="btn-notes-export" type="button">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                    <polyline points="14 2 14 8 20 8"></polyline>
                    <line x1="8" y1="13" x2="16" y2="13"></line>
                    <line x1="8" y1="17" x2="13" y2="17"></line>
                  </svg>
                  <span>Descargar notas de preguntas (.md)</span>
                </button>
                <div id="download-notes-status" class="qa-notes-status" role="status" aria-live="polite"></div>
              </div>
              <div id="qa-empty" class="qa-empty">
                <h3>Haz preguntas mientras ves el video</h3>
                <p>Cada respuesta se apoya en la transcripción real con citas textuales y marcas de tiempo en las que puedes hacer clic para ver el instante exacto.</p>
                <div class="starter-list">
                  <button type="button" class="starter-chip" data-prompt="¿Cuáles son las ideas principales de este video?">¿Cuáles son las ideas principales?</button>
                  <button type="button" class="starter-chip" data-prompt="¿Qué ejemplos prácticos o demostraciones se muestran?">¿Qué ejemplos prácticos se muestran?</button>
                  <button type="button" class="starter-chip" data-prompt="¿Qué conclusiones o recomendaciones finales menciona?">¿Qué conclusiones finales menciona?</button>
                </div>
              </div>
              <ul id="qa-answers" role="list"></ul>
            </div>
          </div>

          <div id="qa-section">
            <label for="qa-question">Pregunta sobre este video</label>
            <form id="qa-form">
              <input
                id="qa-question"
                name="question"
                type="text"
                placeholder="Escribe tu pregunta sobre el video mientras lo ves..."
                enterkeyhint="send"
              />
              <button id="qa-submit" class="btn-primary" type="submit">Preguntar</button>
            </form>
            <div id="qa-error" role="alert"></div>
          </div>
        </section>
      </div>
    </section>
  </main>

  <script>
    /* __NOTES_FORMATTER_JS__ */
    const form = document.getElementById('form');
    const sourceInputEl = document.getElementById('source');
    const fileInputEl = document.getElementById('file');
    const fileMetaEl = document.getElementById('file-meta');
    const fileMetaNameEl = document.getElementById('file-meta-name');
    const fileClearBtn = document.getElementById('file-clear');
    const intakePanelEl = document.getElementById('intake-panel');
    const feedbackStackEl = document.getElementById('feedback-stack');
    const toggleIntakeBtn = document.getElementById('toggle-intake');
    const toggleIntakeLabel = document.getElementById('toggle-intake-label');
    const statusEl = document.getElementById('status');
    const errorEl = document.getElementById('error');
    const studioEl = document.getElementById('studio');
    const previewReadyPanelEl = document.getElementById('preview-ready-panel');
    const previewStartBtn = document.getElementById('preview-start-btn');
    const processingPlaceholderEl = document.getElementById('processing-placeholder');
    const stepIngestEl = document.getElementById('step-ingest');
    const stepTranscribeEl = document.getElementById('step-transcribe');
    const stepSummarizeEl = document.getElementById('step-summarize');
    const errorPanelEl = document.getElementById('error-panel');
    const errorPanelDetailEl = document.getElementById('error-panel-detail');
    const retryJobBtn = document.getElementById('retry-job-btn');
    const changeSourceBtn = document.getElementById('change-source-btn');
    const resultCard = document.getElementById('result-card');
    const resultRenderedEl = document.getElementById('result-rendered');
    const resultEl = document.getElementById('result');
    const seekTipEl = document.getElementById('seek-tip');
    const submit = document.getElementById('submit');
    const submitLabel = document.getElementById('submit-label');
    const downloadBtn = document.getElementById('download');
    const downloadLabel = document.getElementById('download-label');

    const videoPlayerEl = document.getElementById('video-player');
    const videoEmbedEl = document.getElementById('video-embed');
    const videoFallbackEl = document.getElementById('video-fallback');
    const videoFallbackTitleEl = document.getElementById('video-fallback-title');
    const videoFallbackTextEl = document.getElementById('video-fallback-text');
    const videoExternalLinkEl = document.getElementById('video-external-link');
    const videoSourceBadgeEl = document.getElementById('video-source-badge');
    const videoSourceLabelEl = document.getElementById('video-source-label');
    const toolbarExtLinkEl = document.getElementById('toolbar-ext-link');
    const seekFeedbackEl = document.getElementById('seek-feedback');
    const nativeControlsEl = document.getElementById('native-controls');
    const videoTimeEl = document.getElementById('video-time');
    const skipBackBtn = document.getElementById('skip-back');
    const skipForwardBtn = document.getElementById('skip-forward');
    const askCurrentTimeBtn = document.getElementById('ask-current-time');
    const speedBtns = Array.from(document.querySelectorAll('.speed-btn'));
    const videoChaptersEl = document.getElementById('video-chapters');
    const chaptersListEl = document.getElementById('chapters-list');

    const tabSummary = document.getElementById('tab-summary');
    const tabQa = document.getElementById('tab-qa');
    const panelSummary = document.getElementById('panel-summary');
    const panelQa = document.getElementById('panel-qa');
    const qaCountEl = document.getElementById('qa-count');
    const qaEmptyEl = document.getElementById('qa-empty');
    const downloadNotesBtn = document.getElementById('download-notes');
    const downloadNotesStatusEl = document.getElementById('download-notes-status');
    const qaForm = document.getElementById('qa-form');
    const qaQuestion = document.getElementById('qa-question');
    const qaSubmit = document.getElementById('qa-submit');
    const qaError = document.getElementById('qa-error');
    const qaAnswers = document.getElementById('qa-answers');

    let currentOutput = '';
    let currentFormat = 'markdown';
    let currentJobId = null;
    let currentStage = '';
    let jobStartedAt = null;
    let elapsedTimer = null;
    let activeObjectUrl = null;
    let activePlayerKind = 'none'; // 'native' | 'youtube' | 'vimeo' | 'fallback' | 'none'
    let activeYoutubeId = null;
    let seekFeedbackTimer = null;
    let qaAnswerCount = 0;
    let qaNotes = [];

    const STAGE_LABELS = {
      'Uploading file': 'Subiendo archivo de video',
      'Queued': 'En cola',
      'Ingesting source': 'Preparando fuente de video',
      'Completed': 'Resumen completado',
      'Failed': 'Error al procesar',
    };

    function translateStage(stage) {
      if (!stage) return '';
      return STAGE_LABELS[stage] || stage;
    }

    function formatClock(totalSeconds) {
      if (!Number.isFinite(totalSeconds) || totalSeconds < 0) return '00:00';
      const sec = Math.floor(totalSeconds);
      const h = Math.floor(sec / 3600);
      const m = Math.floor((sec % 3600) / 60);
      const s = sec % 60;
      const mm = String(m).padStart(2, '0');
      const ss = String(s).padStart(2, '0');
      return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
    }

    function parseTimestamp(label) {
      const parts = String(label || '').trim().split(':').map(Number);
      if (parts.some((n) => !Number.isFinite(n) || n < 0)) return null;
      if (parts.length === 2) return parts[0] * 60 + parts[1];
      if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
      return null;
    }

    function renderStatusContent(text, stateClass) {
      statusEl.textContent = '';
      statusEl.className = stateClass || '';
      if (!text) return;
      const dot = document.createElement('span');
      dot.className = 'status-dot';
      dot.setAttribute('aria-hidden', 'true');
      const span = document.createElement('span');
      span.textContent = text;
      statusEl.append(dot, span);
    }

    function updateStageSteps(stageText) {
      const lower = String(stageText || '').toLowerCase();
      let stepIndex = 0;
      if (lower.includes('summar') || lower.includes('resum') || lower.includes('format')) {
        stepIndex = 2;
      } else if (lower.includes('transcrib') || lower.includes('chunk') || lower.includes('segment') || lower.includes('audio')) {
        stepIndex = 1;
      }
      const steps = [stepIngestEl, stepTranscribeEl, stepSummarizeEl];
      steps.forEach((el, idx) => {
        el.classList.toggle('is-done', idx < stepIndex);
        el.classList.toggle('is-active', idx === stepIndex);
      });
    }

    function setStudyState(mode, errorDetail) {
      previewReadyPanelEl.hidden = mode !== 'preview';
      processingPlaceholderEl.hidden = mode !== 'processing';
      errorPanelEl.hidden = mode !== 'error';
      if (mode === 'error') {
        errorPanelDetailEl.textContent = errorDetail || 'Ocurrió un error al procesar el video.';
      }
      if (mode === 'ready') {
        resultCard.style.display = 'flex';
        resultCard.classList.add('is-visible');
      } else {
        resultCard.classList.remove('is-visible');
        resultCard.style.display = 'none';
      }
    }

    function renderActiveStatus() {
      if (!currentStage) { renderStatusContent('', ''); return; }
      const elapsed = jobStartedAt ? Math.max(0, Math.floor((Date.now() - jobStartedAt) / 1000)) : 0;
      renderStatusContent(`${translateStage(currentStage)} (${elapsed}s)`, 'is-running');
      updateStageSteps(currentStage);
    }

    function startElapsedTimer(stage) {
      currentStage = stage;
      if (!jobStartedAt) jobStartedAt = Date.now();
      renderActiveStatus();
      if (!elapsedTimer) {
        elapsedTimer = setInterval(renderActiveStatus, 1000);
      }
    }

    function stopElapsedTimer(finalText, stateClass) {
      if (elapsedTimer) {
        clearInterval(elapsedTimer);
        elapsedTimer = null;
      }
      jobStartedAt = null;
      currentStage = '';
      renderStatusContent(finalText || '', stateClass || '');
    }

    function showError(text) {
      errorEl.textContent = text;
      errorEl.style.display = 'block';
    }

    function clearError() {
      errorEl.textContent = '';
      errorEl.style.display = 'none';
      sourceInputEl.removeAttribute('aria-invalid');
    }

    function setIntakeExpanded(expanded) {
      intakePanelEl.hidden = !expanded;
      toggleIntakeBtn.setAttribute('aria-expanded', String(expanded));
      toggleIntakeLabel.textContent = expanded ? 'Ocultar formulario' : 'Cambiar video';
    }

    toggleIntakeBtn.addEventListener('click', () => {
      setIntakeExpanded(intakePanelEl.hidden);
    });

    function openStudioMode() {
      studioEl.hidden = false;
      intakePanelEl.classList.add('is-studio-open');
      feedbackStackEl.classList.add('is-studio-open');
      toggleIntakeBtn.hidden = false;
    }

    function extractYoutubeId(rawUrl) {
      try {
        const url = new URL(rawUrl);
        const host = url.hostname.replace(/^www\./, '').replace(/^m\./, '');
        let id = null;
        if (host === 'youtu.be') {
          id = url.pathname.split('/').filter(Boolean)[0] || null;
        } else if (host === 'youtube.com' || host === 'youtube-nocookie.com') {
          if (url.pathname === '/watch') {
            id = url.searchParams.get('v');
          } else {
            const parts = url.pathname.split('/').filter(Boolean);
            if (['embed', 'shorts', 'live', 'v'].includes(parts[0])) {
              id = parts[1] || null;
            }
          }
        }
        return id && /^[a-zA-Z0-9_-]{11}$/.test(id) ? id : null;
      } catch {
        return null;
      }
    }

    function extractVimeoId(rawUrl) {
      try {
        const url = new URL(rawUrl);
        const host = url.hostname.replace(/^www\./, '');
        if (host !== 'vimeo.com' && host !== 'player.vimeo.com') return null;
        const parts = url.pathname.split('/').filter(Boolean);
        const candidate = parts[parts.length - 1];
        return candidate && /^\d{5,15}$/.test(candidate) ? candidate : null;
      } catch {
        return null;
      }
    }

    function isDirectVideoUrl(rawUrl) {
      try {
        const url = new URL(rawUrl);
        if (!['https:', 'http:'].includes(url.protocol)) return false;
        return /\.(mp4|webm|mov|m4v|ogg|ogv)(\?.*)?$/i.test(url.pathname);
      } catch {
        return false;
      }
    }

    function revokeActiveObjectUrl() {
      if (activeObjectUrl) {
        URL.revokeObjectURL(activeObjectUrl);
        activeObjectUrl = null;
      }
    }

    function resetPlayerViews() {
      videoPlayerEl.pause();
      videoPlayerEl.removeAttribute('src');
      videoPlayerEl.load();
      videoPlayerEl.hidden = true;
      videoEmbedEl.removeAttribute('src');
      videoEmbedEl.hidden = true;
      videoFallbackEl.hidden = true;
      videoExternalLinkEl.hidden = true;
      toolbarExtLinkEl.hidden = true;
      nativeControlsEl.hidden = true;
      videoChaptersEl.hidden = true;
      chaptersListEl.textContent = '';
      seekFeedbackEl.textContent = '';
      activePlayerKind = 'none';
      activeYoutubeId = null;
      seekTipEl.hidden = true;
    }

    function showNativeVideo(srcUrl, label, badgeText) {
      resetPlayerViews();
      activePlayerKind = 'native';
      videoPlayerEl.src = srcUrl;
      videoPlayerEl.hidden = false;
      nativeControlsEl.hidden = false;
      videoSourceBadgeEl.textContent = badgeText || 'Video local';
      videoSourceLabelEl.textContent = label || 'Archivo de video';
      videoSourceLabelEl.title = label || '';
      videoTimeEl.textContent = '00:00 / 00:00';
      seekTipEl.hidden = false;
      setPlaybackSpeed(1);
    }

    function setToolbarExternalUrl(rawUrl, label) {
      try {
        const parsed = new URL(rawUrl);
        if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
          toolbarExtLinkEl.href = parsed.href;
          toolbarExtLinkEl.textContent = label || 'Abrir enlace';
          toolbarExtLinkEl.hidden = false;
          return;
        }
      } catch {}
      toolbarExtLinkEl.hidden = true;
    }

    function showYoutubeVideo(videoId, rawUrl) {
      resetPlayerViews();
      activePlayerKind = 'youtube';
      activeYoutubeId = videoId;
      const origin = encodeURIComponent(window.location.origin);
      videoEmbedEl.src = `https://www.youtube-nocookie.com/embed/${videoId}?enablejsapi=1&rel=0&origin=${origin}`;
      videoEmbedEl.hidden = false;
      videoSourceBadgeEl.textContent = 'YouTube';
      videoSourceLabelEl.textContent = rawUrl;
      videoSourceLabelEl.title = rawUrl;
      setToolbarExternalUrl(rawUrl, 'Abrir en YouTube');
      seekTipEl.hidden = false;
    }

    function showVimeoVideo(videoId, rawUrl) {
      resetPlayerViews();
      activePlayerKind = 'vimeo';
      videoEmbedEl.src = `https://player.vimeo.com/video/${videoId}`;
      videoEmbedEl.hidden = false;
      videoSourceBadgeEl.textContent = 'Vimeo';
      videoSourceLabelEl.textContent = rawUrl;
      videoSourceLabelEl.title = rawUrl;
      setToolbarExternalUrl(rawUrl, 'Abrir en Vimeo');
      seekTipEl.hidden = true;
    }

    function showFallbackVideo(rawUrl, title, description) {
      resetPlayerViews();
      activePlayerKind = 'fallback';
      videoFallbackEl.hidden = false;
      videoFallbackTitleEl.textContent = title || 'Reproducción externa';
      videoFallbackTextEl.textContent = description || 'Este enlace no admite reproductor incrustado.';
      videoSourceBadgeEl.textContent = 'Enlace externo';
      videoSourceLabelEl.textContent = rawUrl || 'Fuente de video';
      videoSourceLabelEl.title = rawUrl || '';
      try {
        const parsed = new URL(rawUrl);
        if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
          videoExternalLinkEl.href = parsed.href;
          videoExternalLinkEl.hidden = false;
        }
      } catch {
        videoExternalLinkEl.hidden = true;
      }
    }

    function setupVideoPreview({ file, sourceText, mediaUrl }) {
      if (file) {
        revokeActiveObjectUrl();
        activeObjectUrl = URL.createObjectURL(file);
        showNativeVideo(activeObjectUrl, file.name, 'Archivo local');
        return true;
      }
      if (mediaUrl) {
        revokeActiveObjectUrl();
        const name = (sourceText || '').split(/[\\/]/).pop() || 'Video local';
        showNativeVideo(mediaUrl, name, 'Archivo local');
        return true;
      }
      const trimmed = (sourceText || '').trim();
      if (!trimmed) return false;

      const ytId = extractYoutubeId(trimmed);
      if (ytId) {
        revokeActiveObjectUrl();
        showYoutubeVideo(ytId, trimmed);
        return true;
      }
      const vimeoId = extractVimeoId(trimmed);
      if (vimeoId) {
        revokeActiveObjectUrl();
        showVimeoVideo(vimeoId, trimmed);
        return true;
      }
      if (isDirectVideoUrl(trimmed)) {
        revokeActiveObjectUrl();
        showNativeVideo(trimmed, trimmed, 'Video directo');
        return true;
      }
      revokeActiveObjectUrl();
      showFallbackVideo(
        trimmed,
        'Vista previa no incrustable',
        'Puedes abrir el enlace original en otra pestaña mientras consultas el resumen y haces preguntas aquí.'
      );
      return true;
    }

    function setPlaybackSpeed(rate) {
      if (activePlayerKind === 'native') {
        videoPlayerEl.playbackRate = rate;
      }
      for (const btn of speedBtns) {
        const isCurrent = Number(btn.dataset.speed) === rate;
        btn.setAttribute('aria-pressed', String(isCurrent));
      }
    }

    for (const btn of speedBtns) {
      btn.addEventListener('click', () => {
        setPlaybackSpeed(Number(btn.dataset.speed) || 1);
      });
    }

    function updateNativeTimeDisplay() {
      const current = formatClock(videoPlayerEl.currentTime || 0);
      const duration = formatClock(videoPlayerEl.duration || 0);
      videoTimeEl.textContent = `${current} / ${duration}`;
    }

    videoPlayerEl.addEventListener('timeupdate', updateNativeTimeDisplay);
    videoPlayerEl.addEventListener('loadedmetadata', updateNativeTimeDisplay);

    function showSeekBadge(label) {
      seekFeedbackEl.textContent = `Saltando a ${label}`;
      if (seekFeedbackTimer) clearTimeout(seekFeedbackTimer);
      seekFeedbackTimer = setTimeout(() => {
        seekFeedbackEl.textContent = '';
      }, 2400);
    }

    function seekVideo(seconds, triggerButton) {
      if (!Number.isFinite(seconds) || seconds < 0) return;
      const label = formatClock(seconds);
      if (triggerButton) {
        document.querySelectorAll('.ts-chip.is-active').forEach((el) => el.classList.remove('is-active'));
        triggerButton.classList.add('is-active');
      }

      if (activePlayerKind === 'native') {
        videoPlayerEl.currentTime = seconds;
        videoPlayerEl.play().catch(() => {});
        showSeekBadge(label);
        return;
      }

      if (activePlayerKind === 'youtube' && videoEmbedEl.contentWindow) {
        videoEmbedEl.contentWindow.postMessage(
          JSON.stringify({ event: 'command', func: 'seekTo', args: [seconds, true] }),
          'https://www.youtube-nocookie.com'
        );
        videoEmbedEl.contentWindow.postMessage(
          JSON.stringify({ event: 'command', func: 'playVideo', args: [] }),
          'https://www.youtube-nocookie.com'
        );
        showSeekBadge(label);
      }
    }

    skipBackBtn.addEventListener('click', () => {
      if (activePlayerKind !== 'native') return;
      seekVideo(Math.max(0, (videoPlayerEl.currentTime || 0) - 10));
    });

    skipForwardBtn.addEventListener('click', () => {
      if (activePlayerKind !== 'native') return;
      const maxT = Number.isFinite(videoPlayerEl.duration) ? videoPlayerEl.duration : (videoPlayerEl.currentTime || 0) + 10;
      seekVideo(Math.min(maxT, (videoPlayerEl.currentTime || 0) + 10));
    });

    askCurrentTimeBtn.addEventListener('click', () => {
      const stamp = formatClock(videoPlayerEl.currentTime || 0);
      activateTab('qa');
      const prefix = `Sobre el minuto ${stamp}: `;
      if (!qaQuestion.value.trim()) {
        qaQuestion.value = prefix;
      } else if (!qaQuestion.value.includes(stamp)) {
        qaQuestion.value = `${qaQuestion.value.trim()} (minuto ${stamp})`;
      }
      qaQuestion.focus();
    });

    previewStartBtn.addEventListener('click', () => {
      form.requestSubmit();
    });

    retryJobBtn.addEventListener('click', () => {
      form.requestSubmit();
    });

    changeSourceBtn.addEventListener('click', () => {
      setIntakeExpanded(true);
      sourceInputEl.focus();
    });

    function formatBytes(bytes) {
      if (!Number.isFinite(bytes) || bytes <= 0) return '';
      if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
      return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    }

    function syncSelectedFileMeta() {
      if (fileInputEl.files.length > 0) {
        const chosen = fileInputEl.files[0];
        const sizeLabel = formatBytes(chosen.size);
        fileMetaNameEl.textContent = sizeLabel ? `${chosen.name} (${sizeLabel})` : chosen.name;
        fileMetaEl.hidden = false;
      } else {
        fileMetaNameEl.textContent = '';
        fileMetaEl.hidden = true;
      }
    }

    fileInputEl.addEventListener('change', () => {
      clearError();
      syncSelectedFileMeta();
      if (fileInputEl.files.length > 0) {
        openStudioMode();
        setupVideoPreview({ file: fileInputEl.files[0] });
        if (!currentJobId) {
          setStudyState('preview');
        }
      }
    });

    fileInputEl.addEventListener('dragenter', () => fileInputEl.classList.add('is-dragover'));
    fileInputEl.addEventListener('dragleave', () => fileInputEl.classList.remove('is-dragover'));
    fileInputEl.addEventListener('drop', () => fileInputEl.classList.remove('is-dragover'));

    fileClearBtn.addEventListener('click', () => {
      fileInputEl.value = '';
      syncSelectedFileMeta();
    });

    sourceInputEl.addEventListener('input', () => {
      if (sourceInputEl.getAttribute('aria-invalid') === 'true') {
        clearError();
      }
    });

    /* Accessible tabs */
    const tabs = [tabSummary, tabQa];

    function activateTab(name, moveFocus) {
      const isSummary = name === 'summary';
      tabSummary.setAttribute('aria-selected', String(isSummary));
      tabSummary.tabIndex = isSummary ? 0 : -1;
      panelSummary.hidden = !isSummary;

      tabQa.setAttribute('aria-selected', String(!isSummary));
      tabQa.tabIndex = isSummary ? -1 : 0;
      panelQa.hidden = isSummary;

      if (moveFocus) {
        (isSummary ? tabSummary : tabQa).focus();
      }
    }

    tabSummary.addEventListener('click', () => activateTab('summary', false));
    tabQa.addEventListener('click', () => activateTab('qa', false));

    tabs.forEach((tab, idx) => {
      tab.addEventListener('keydown', (event) => {
        if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
          event.preventDefault();
          const next = tabs[(idx + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length];
          activateTab(next === tabSummary ? 'summary' : 'qa', true);
        } else if (event.key === 'Home') {
          event.preventDefault();
          activateTab('summary', true);
        } else if (event.key === 'End') {
          event.preventDefault();
          activateTab('qa', true);
        }
      });
    });

    /* Starter question chips */
    document.querySelectorAll('.starter-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        qaQuestion.value = chip.dataset.prompt || '';
        qaQuestion.focus();
      });
    });

    /* Safe DOM enhancement of MM:SS / HH:MM:SS timestamps inside rendered Markdown */
    const TIMESTAMP_RE = /\b(\d{1,2}:\d{2}(?::\d{2})?)\b/g;

    function enhanceTimestamps(rootEl) {
      const walker = document.createTreeWalker(rootEl, NodeFilter.SHOW_TEXT);
      const textNodes = [];
      let current;
      while ((current = walker.nextNode())) {
        const parentTag = current.parentElement ? current.parentElement.tagName : '';
        if (parentTag === 'CODE' || parentTag === 'PRE' || parentTag === 'BUTTON') continue;
        if (TIMESTAMP_RE.test(current.nodeValue || '')) {
          textNodes.push(current);
        }
        TIMESTAMP_RE.lastIndex = 0;
      }

      for (const node of textNodes) {
        const text = node.nodeValue || '';
        const frag = document.createDocumentFragment();
        let lastIndex = 0;
        TIMESTAMP_RE.lastIndex = 0;
        let match;
        while ((match = TIMESTAMP_RE.exec(text)) !== null) {
          if (match.index > lastIndex) {
            frag.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
          }
          const stamp = match[1];
          const seconds = parseTimestamp(stamp);
          if (seconds !== null) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'ts-chip';
            btn.textContent = stamp;
            btn.setAttribute('aria-label', `Ir al minuto ${stamp}`);
            btn.addEventListener('click', () => seekVideo(seconds, btn));
            frag.appendChild(btn);
          } else {
            frag.appendChild(document.createTextNode(stamp));
          }
          lastIndex = match.index + stamp.length;
        }
        if (lastIndex < text.length) {
          frag.appendChild(document.createTextNode(text.slice(lastIndex)));
        }
        node.parentNode.replaceChild(frag, node);
      }
      if (activePlayerKind === 'native' || activePlayerKind === 'youtube') {
        populateChaptersFromRendered(rootEl);
      }
    }

    function populateChaptersFromRendered(rootEl) {
      chaptersListEl.textContent = '';
      const seen = new Set();
      const items = [];
      rootEl.querySelectorAll('li, p').forEach((container) => {
        const chip = container.querySelector('.ts-chip');
        if (!chip) return;
        const stamp = chip.textContent.trim();
        const seconds = parseTimestamp(stamp);
        if (seconds === null || seen.has(stamp)) return;
        seen.add(stamp);
        const fullText = (container.textContent || '').replace(stamp, '').replace(/^[\s—–\-:]+/, '').trim();
        items.push({ stamp, seconds, desc: fullText });
      });

      if (items.length === 0) {
        videoChaptersEl.hidden = true;
        return;
      }

      for (const item of items.slice(0, 12)) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'chapter-chip';
        btn.title = item.desc ? `${item.stamp} — ${item.desc}` : `Ir a ${item.stamp}`;

        const timeSpan = document.createElement('span');
        timeSpan.className = 'chapter-chip-time';
        timeSpan.textContent = item.stamp;
        btn.appendChild(timeSpan);

        if (item.desc) {
          const descSpan = document.createElement('span');
          descSpan.className = 'chapter-chip-desc';
          descSpan.textContent = item.desc.length > 36 ? item.desc.slice(0, 36) + '…' : item.desc;
          btn.appendChild(descSpan);
        }

        btn.addEventListener('click', () => seekVideo(item.seconds));
        chaptersListEl.appendChild(btn);
      }
      videoChaptersEl.hidden = false;
    }

    function buildQaItem(question, data) {
      const li = document.createElement('li');
      li.className = 'qa-item';

      const head = document.createElement('div');
      head.className = 'qa-item-head';

      const qEl = document.createElement('p');
      qEl.className = 'qa-q';
      qEl.textContent = question;

      const badge = document.createElement('span');
      if (data.found === false) {
        badge.className = 'badge badge-missing';
        badge.textContent = 'No aparece en el video';
      } else if (data.grounding === 'transcript') {
        badge.className = 'badge badge-transcript';
        badge.textContent = 'Transcripción verificada';
      } else {
        badge.className = 'badge badge-summary';
        badge.textContent = 'Basado en el resumen';
      }

      head.append(qEl, badge);

      const aEl = document.createElement('p');
      aEl.className = 'qa-a';
      aEl.textContent = data.answer || '';

      li.append(head, aEl);

      const citations = Array.isArray(data.citations) ? data.citations : [];
      if (citations.length > 0) {
        const citesWrap = document.createElement('div');
        citesWrap.className = 'qa-cites';

        const citesLabel = document.createElement('span');
        citesLabel.className = 'qa-cites-label';
        citesLabel.textContent = citations.length === 1 ? 'Cita en el video' : 'Citas en el video';
        citesWrap.appendChild(citesLabel);

        for (const cite of citations) {
          const row = document.createElement('div');
          row.className = 'qa-cite-row';

          const stampText = String(cite.time || '').trim();
          const seconds = parseTimestamp(stampText);
          if (stampText && seconds !== null) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'ts-chip';
            btn.textContent = stampText;
            btn.setAttribute('aria-label', `Ver cita en el minuto ${stampText}`);
            btn.addEventListener('click', () => seekVideo(seconds, btn));
            row.appendChild(btn);
          } else if (stampText) {
            const span = document.createElement('span');
            span.className = 'badge badge-source';
            span.textContent = stampText;
            row.appendChild(span);
          }

          const quote = document.createElement('p');
          quote.className = 'qa-cite-quote';
          quote.textContent = cite.quote ? `«${cite.quote}»` : '';
          row.appendChild(quote);

          citesWrap.appendChild(row);
        }
        li.appendChild(citesWrap);
      }

      return li;
    }

    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      clearError();
      videoChaptersEl.hidden = true;
      chaptersListEl.textContent = '';
      submit.disabled = true;
      submitLabel.textContent = 'Procesando...';
      jobStartedAt = Date.now();

      const sourceText = sourceInputEl.value.trim();
      const chosenFile = fileInputEl.files.length > 0 ? fileInputEl.files[0] : null;
      const mode = document.getElementById('mode').value;
      currentFormat = document.getElementById('format').value;
      let source = sourceText;

      try {
        if (!chosenFile && !source) {
          sourceInputEl.setAttribute('aria-invalid', 'true');
          sourceInputEl.focus();
          throw new Error('Ingresa un enlace de video o selecciona un archivo local para comenzar.');
        }

        openStudioMode();
        setStudyState('processing');

        if (chosenFile) {
          setupVideoPreview({ file: chosenFile });
          startElapsedTimer('Uploading file');
          const data = new FormData();
          data.append('file', chosenFile);
          const upload = await fetch('/api/upload', { method: 'POST', body: data });
          if (!upload.ok) throw new Error(await upload.text());
          source = (await upload.json()).path;
        } else {
          setupVideoPreview({ sourceText });
        }

        startElapsedTimer('Queued');
        const response = await fetch('/api/jobs', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ source, mode, output_format: currentFormat }),
        });
        if (!response.ok) throw new Error(await response.text());
        const job = await response.json();

        if (!chosenFile && job.media_url) {
          setupVideoPreview({ sourceText, mediaUrl: job.media_url });
        }

        setIntakeExpanded(false);
        poll(job.job_id);
      } catch (error) {
        submit.disabled = false;
        submitLabel.textContent = 'Generar resumen';
        stopElapsedTimer('', '');
        showError(error.message);
        if (!studioEl.hidden) {
          setStudyState('error', error.message);
        }
      }
    });

    async function poll(jobId) {
      try {
        const response = await fetch('/api/jobs/' + jobId);
        if (!response.ok) throw new Error(await response.text());
        const job = await response.json();

        if (job.status === 'done') {
          currentJobId = job.job_id;
          currentOutput = job.output || '';
          if (job.output_html) {
            resultRenderedEl.innerHTML = job.output_html;
            enhanceTimestamps(resultRenderedEl);
            resultRenderedEl.style.display = 'block';
            resultEl.style.display = 'none';
          } else {
            resultEl.textContent = currentOutput;
            resultEl.style.display = 'block';
            resultRenderedEl.style.display = 'none';
          }

          downloadLabel.textContent = currentFormat === 'json' ? 'Descargar .json' : 'Descargar .md';
          qaAnswers.textContent = '';
          qaAnswerCount = 0;
          qaNotes = [];
          qaCountEl.textContent = '0';
          qaEmptyEl.hidden = false;
          qaError.textContent = '';
          downloadNotesStatusEl.textContent = '';
          setStudyState('ready');
          activateTab('summary', false);

          const totalSec = jobStartedAt ? Math.max(0, Math.floor((Date.now() - jobStartedAt) / 1000)) : 0;
          stopElapsedTimer(`Resumen completado (${totalSec}s)`, 'is-done');
          submit.disabled = false;
          submitLabel.textContent = 'Generar resumen';
          return;
        }

        if (job.status === 'error') {
          const msg = job.error || 'No se pudo procesar el video.';
          showError(msg);
          setStudyState('error', msg);
          stopElapsedTimer('', '');
          submit.disabled = false;
          submitLabel.textContent = 'Generar resumen';
          return;
        }

        startElapsedTimer(job.stage);
        setTimeout(() => poll(jobId), 1500);
      } catch (error) {
        showError(error.message);
        setStudyState('error', error.message);
        stopElapsedTimer('', '');
        submit.disabled = false;
        submitLabel.textContent = 'Generar resumen';
      }
    }

    downloadBtn.addEventListener('click', () => {
      const extension = currentFormat === 'json' ? 'json' : 'md';
      const blob = new Blob([currentOutput], { type: 'text/plain;charset=utf-8' });
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = 'summary.' + extension;
      link.click();
      URL.revokeObjectURL(link.href);
    });

    downloadNotesBtn.addEventListener('click', () => {
      const markdown = formatQaNotesMarkdown(qaNotes);
      if (!markdown) {
        downloadNotesStatusEl.textContent = 'Aún no hay notas para descargar. Haz una pregunta para generarlas.';
        return;
      }
      downloadNotesStatusEl.textContent = '';
      const blob = new Blob([markdown], { type: 'text/markdown;charset=utf-8' });
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = 'notas-preguntas.md';
      link.click();
      URL.revokeObjectURL(link.href);
    });

    qaQuestion.addEventListener('input', () => {
      if (qaError.textContent) {
        qaError.textContent = '';
        qaQuestion.removeAttribute('aria-invalid');
      }
    });

    qaQuestion.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && event.isComposing) {
        event.preventDefault();
      }
    });

    qaForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      qaError.textContent = '';
      qaQuestion.removeAttribute('aria-invalid');
      const question = qaQuestion.value.trim();
      if (!question || !currentJobId) {
        if (!question) {
          qaQuestion.setAttribute('aria-invalid', 'true');
          qaError.textContent = 'Escribe una pregunta antes de enviar.';
          qaQuestion.focus();
        }
        return;
      }

      qaSubmit.disabled = true;
      qaSubmit.textContent = 'Consultando...';
      activateTab('qa', false);
      qaEmptyEl.hidden = true;

      const pendingLi = document.createElement('li');
      pendingLi.className = 'qa-item qa-item-pending';
      const pendingQ = document.createElement('p');
      pendingQ.className = 'qa-q';
      pendingQ.textContent = question;
      const pendingA = document.createElement('p');
      pendingA.className = 'qa-a';
      pendingA.textContent = 'Buscando en la transcripción del video...';
      pendingLi.append(pendingQ, pendingA);
      qaAnswers.prepend(pendingLi);

      try {
        const res = await fetch('/api/jobs/' + currentJobId + '/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question }),
        });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        const item = buildQaItem(question, data);
        pendingLi.replaceWith(item);
        qaNotes.push({
          question,
          answer: data.answer || '',
          citations: Array.isArray(data.citations)
            ? data.citations.map((c) => ({ time: c.time || '', quote: c.quote || '' }))
            : [],
          grounding: data.grounding,
          found: data.found,
        });
        qaAnswerCount += 1;
        qaCountEl.textContent = String(qaAnswerCount);
        downloadNotesStatusEl.textContent = '';
        qaQuestion.value = '';
      } catch (err) {
        pendingLi.remove();
        if (qaAnswerCount === 0) qaEmptyEl.hidden = false;
        qaError.textContent = err.message;
      } finally {
        qaSubmit.disabled = false;
        qaSubmit.textContent = 'Preguntar';
      }
    });

    window.addEventListener('beforeunload', revokeActiveObjectUrl);
  </script>
</body>
</html>
""".replace(
    "/* __NOTES_FORMATTER_JS__ */",
    (Path(__file__).resolve().parent / "notes.js").read_text(encoding="utf-8"),
)


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
