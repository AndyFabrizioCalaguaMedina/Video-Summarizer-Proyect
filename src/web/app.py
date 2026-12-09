"""Local FastAPI web app with a background job API."""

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
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.ingestor.factory import create_ingestor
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
    created_at: float = field(default_factory=time.time)


class JobStore:
    def __init__(self, max_jobs: int = 100):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._max_jobs = max_jobs

    def create(self) -> Job:
        job = Job(id=uuid.uuid4().hex)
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
        }


def _load_dotenv() -> None:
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

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/jobs")
    def create_job(request: SummarizeRequest):
        if request.mode not in ("transcript", "multimodal"):
            raise HTTPException(400, "mode must be transcript or multimodal")
        if request.output_format not in ("markdown", "json"):
            raise HTTPException(400, "output_format must be markdown or json")
        job = store.create()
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


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Video Summarizer</title>
  <style>
    :root { --accent: #2563eb; --bg: #0f172a; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: #f8fafc; color: #0f172a; }
    main { max-width: 860px; margin: 0 auto; padding: 32px 20px 64px; }
    h1 { margin: 0 0 8px; font-size: 2rem; }
    p.sub { margin: 0 0 24px; color: #475569; }
    form { background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 20px; display: grid; gap: 14px; }
    label { font-weight: 600; font-size: 0.9rem; color: #0f172a; }
    input[type=text], input[type=file], select, textarea { width: 100%; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 1rem; color: #0f172a; background: #ffffff; }
    input[type=text]::placeholder, textarea::placeholder { color: #64748b; opacity: 1; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    button { padding: 11px 18px; border: 0; border-radius: 8px; background: var(--accent); color: #fff; font-size: 1rem; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: wait; }
    #status { min-height: 24px; margin-top: 18px; font-weight: 600; color: #1d4ed8; }
    #error { margin-top: 12px; padding: 12px; border-radius: 8px; background: #fef2f2; color: #b91c1c; display: none; white-space: pre-wrap; }
    #result-card { margin-top: 24px; background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 20px; display: none; }
    pre { margin: 0; white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9rem; background: #f8fafc; padding: 12px; border-radius: 8px; overflow-x: auto; }
    .markdown-body { line-height: 1.6; }
    .markdown-body h1, .markdown-body h2, .markdown-body h3, .markdown-body h4 { margin: 18px 0 8px; line-height: 1.3; }
    .markdown-body h2:first-child, .markdown-body h1:first-child { margin-top: 0; }
    .markdown-body p { margin: 0 0 12px; }
    .markdown-body ul, .markdown-body ol { margin: 0 0 12px; padding-left: 22px; }
    .markdown-body li { margin: 4px 0; }
    .markdown-body code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9em; background: #f1f5f9; padding: 2px 5px; border-radius: 4px; }
    .markdown-body pre code { background: transparent; padding: 0; }
    .actions { margin-top: 14px; display: flex; gap: 10px; }
    .hint { color: #64748b; font-size: 0.85rem; }
    @media (max-width: 620px) { .row { grid-template-columns: 1fr; } #qa-form { flex-direction: column; } }
  </style>
</head>
<body>
  <main>
    <h1>Video Summarizer</h1>
    <p class="sub">Paste a video link or upload a video file to get a clear summary with timestamps.</p>
    <form id="form">
      <div>
        <label for="source">Video link</label>
        <input id="source" type="text" placeholder="https://youtu.be/... or any supported video link" />
      </div>
      <div>
        <label for="file">Or upload a video file</label>
        <input id="file" type="file" accept="video/*,.mkv,.webm,.mov" />
        <p class="hint">Used when no video link is entered.</p>
      </div>
      <div class="row">
        <div>
          <label for="mode">Summary style</label>
          <select id="mode">
            <option value="transcript">Audio only (faster, lower cost)</option>
            <option value="multimodal">Video + audio (sees visuals, higher cost)</option>
          </select>
        </div>
        <div>
          <label for="format">Output format</label>
          <select id="format">
            <option value="markdown">Readable report (Markdown)</option>
            <option value="json">Structured data (JSON)</option>
          </select>
        </div>
      </div>
      <button id="submit" type="submit">Summarize</button>
    </form>
    <div id="status" aria-live="polite"></div>
    <div id="error" role="alert"></div>
    <section id="result-card">
      <h2>Summary</h2>
      <div id="result-rendered" class="markdown-body" style="display:none;"></div>
      <pre id="result" style="display:none;"></pre>
      <div class="actions"><button id="download" type="button">Download</button></div>
      <div id="qa-section" style="margin-top:20px; padding-top:16px; border-top:1px solid #e2e8f0;">
        <label for="qa-question" style="display:block; margin-bottom:8px;">Ask about this video</label>
        <form id="qa-form" style="padding:0; border:0; display:flex; gap:8px;">
          <input id="qa-question" type="text" placeholder="Ask a specific question about the video..." />
          <button id="qa-submit" type="submit">Ask</button>
        </form>
        <div id="qa-error" class="hint" role="alert" style="color:#b91c1c; margin-top:8px;"></div>
        <ul id="qa-answers" style="list-style:none; padding:0; margin:14px 0 0; display:grid; gap:10px;"></ul>
      </div>
    </section>
  </main>
  <script>
    const form = document.getElementById('form');
    const statusEl = document.getElementById('status');
    const errorEl = document.getElementById('error');
    const resultCard = document.getElementById('result-card');
    const resultRenderedEl = document.getElementById('result-rendered');
    const resultEl = document.getElementById('result');
    const submit = document.getElementById('submit');
    let currentOutput = '';
    let currentFormat = 'markdown';
    let currentJobId = null;
    let currentStage = '';
    let jobStartedAt = null;
    let elapsedTimer = null;
    const qaForm = document.getElementById('qa-form');
    const qaQuestion = document.getElementById('qa-question');
    const qaSubmit = document.getElementById('qa-submit');
    const qaError = document.getElementById('qa-error');
    const qaAnswers = document.getElementById('qa-answers');

    function renderActiveStatus() {
      if (!currentStage) { statusEl.textContent = ''; return; }
      const elapsed = jobStartedAt ? Math.max(0, Math.floor((Date.now() - jobStartedAt) / 1000)) : 0;
      statusEl.textContent = `${currentStage} (${elapsed}s)`;
    }
    function startElapsedTimer(stage) {
      currentStage = stage;
      if (!jobStartedAt) jobStartedAt = Date.now();
      renderActiveStatus();
      if (!elapsedTimer) {
        elapsedTimer = setInterval(renderActiveStatus, 1000);
      }
    }
    function stopElapsedTimer(finalText) {
      if (elapsedTimer) {
        clearInterval(elapsedTimer);
        elapsedTimer = null;
      }
      jobStartedAt = null;
      currentStage = '';
      statusEl.textContent = finalText || '';
    }
    function setStatus(text) {
      if (!text) { stopElapsedTimer(''); return; }
      currentStage = text;
      renderActiveStatus();
    }
    function showError(text) {
      errorEl.textContent = text;
      errorEl.style.display = 'block';
    }
    function clearError() {
      errorEl.textContent = '';
      errorEl.style.display = 'none';
    }

    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      clearError();
      resultCard.style.display = 'none';
      submit.disabled = true;
      jobStartedAt = Date.now();
      const sourceInput = document.getElementById('source').value.trim();
      const fileInput = document.getElementById('file');
      const mode = document.getElementById('mode').value;
      currentFormat = document.getElementById('format').value;
      let source = sourceInput;

      try {
        if (fileInput.files.length > 0) {
          startElapsedTimer('Uploading file');
          const data = new FormData();
          data.append('file', fileInput.files[0]);
          const upload = await fetch('/api/upload', { method: 'POST', body: data });
          if (!upload.ok) throw new Error(await upload.text());
          source = (await upload.json()).path;
        }
        if (!source) throw new Error('Provide a URL or choose a file.');

        startElapsedTimer('Queued');
        const response = await fetch('/api/jobs', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ source, mode, output_format: currentFormat }),
        });
        if (!response.ok) throw new Error(await response.text());
        const job = await response.json();
        poll(job.job_id);
      } catch (error) {
        submit.disabled = false;
        stopElapsedTimer('');
        showError(error.message);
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
            resultRenderedEl.style.display = 'block';
            resultEl.style.display = 'none';
          } else {
            resultEl.textContent = currentOutput;
            resultEl.style.display = 'block';
            resultRenderedEl.style.display = 'none';
          }
          qaAnswers.innerHTML = '';
          qaError.textContent = '';
          resultCard.style.display = 'block';
          const totalSec = jobStartedAt ? Math.max(0, Math.floor((Date.now() - jobStartedAt) / 1000)) : 0;
          stopElapsedTimer(`Completed (${totalSec}s)`);
          submit.disabled = false;
          return;
        }
        if (job.status === 'error') {
          showError(job.error || 'The job failed.');
          stopElapsedTimer('');
          submit.disabled = false;
          return;
        }
        startElapsedTimer(job.stage);
        setTimeout(() => poll(jobId), 1500);
      } catch (error) {
        showError(error.message);
        stopElapsedTimer('');
        submit.disabled = false;
      }
    }

    document.getElementById('download').addEventListener('click', () => {
      const extension = currentFormat === 'json' ? 'json' : 'md';
      const blob = new Blob([currentOutput], { type: 'text/plain;charset=utf-8' });
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = 'summary.' + extension;
      link.click();
      URL.revokeObjectURL(link.href);
    });

    qaForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      qaError.textContent = '';
      const question = qaQuestion.value.trim();
      if (!question || !currentJobId) return;
      qaSubmit.disabled = true;
      try {
        const res = await fetch('/api/jobs/' + currentJobId + '/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question }),
        });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        const li = document.createElement('li');
        li.style.cssText = 'border:1px solid #e2e8f0; border-radius:8px; padding:10px 12px;';
        const cites = (data.citations || []).map(c => `[${c.time}] ${c.quote}`).join(' | ');
        li.textContent = `Q: ${question}\nA (${data.grounding}): ${data.answer}` + (cites ? `\nCitations: ${cites}` : '');
        li.style.whiteSpace = 'pre-wrap';
        qaAnswers.prepend(li);
        qaQuestion.value = '';
      } catch (err) {
        qaError.textContent = err.message;
      } finally {
        qaSubmit.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
