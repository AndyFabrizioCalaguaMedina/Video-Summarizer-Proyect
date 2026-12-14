import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.summarizer.errors import InvalidPathError
from src.web.app import create_app


class FakeService:
    def __init__(self, output="RESULT", error=None):
        self.output = output
        self.error = error

    def run(self, source, mode="transcript", progress=None):
        if progress is not None:
            progress("Fake stage")
        if self.error is not None:
            raise self.error
        return self.output


def service_factory(output="RESULT", error=None):
    def factory(source, mode, output_format, progress):
        return FakeService(output=output, error=error)

    return factory


def wait_for_job(client, job_id, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        data = response.json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.02)
    raise AssertionError("job did not finish in time")


def test_health():
    client = TestClient(create_app())
    assert client.get("/api/health").json() == {"status": "ok"}


def test_index_serves_ui():
    client = TestClient(create_app())
    response = client.get("/")
    assert response.status_code == 200
    assert "Video Summarizer" in response.text
    assert "/api/jobs" in response.text


def test_create_job_and_read_result():
    client = TestClient(create_app(service_factory=service_factory(output="SUMMARY")))
    response = client.post(
        "/api/jobs",
        json={"source": "video.mp4", "mode": "transcript", "output_format": "markdown"},
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    data = wait_for_job(client, job_id)
    assert data["status"] == "done"
    assert data["stage"] == "Completed"
    assert data["output"] == "SUMMARY"


def test_job_error_is_reported():
    client = TestClient(
        create_app(service_factory=service_factory(error=InvalidPathError("File not found: x")))
    )
    response = client.post(
        "/api/jobs",
        json={"source": "x.mp4", "mode": "transcript", "output_format": "markdown"},
    )
    data = wait_for_job(client, response.json()["job_id"])

    assert data["status"] == "error"
    assert data["error"] == "File not found: x"


def test_invalid_mode_is_rejected():
    client = TestClient(create_app())
    response = client.post(
        "/api/jobs",
        json={"source": "video.mp4", "mode": "audio", "output_format": "markdown"},
    )
    assert response.status_code == 400


def test_unknown_job_returns_404():
    client = TestClient(create_app())
    assert client.get("/api/jobs/missing").status_code == 404


def test_upload_saves_file(tmp_path):
    client = TestClient(create_app())
    response = client.post(
        "/api/upload",
        files={"file": ("clip.mp4", b"video-bytes", "video/mp4")},
    )
    assert response.status_code == 200
    data = response.json()
    try:
        assert data["filename"] == "clip.mp4"
        assert Path(data["path"]).read_bytes() == b"video-bytes"
    finally:
        shutil.rmtree(Path(data["path"]).parent, ignore_errors=True)


def test_upload_streams_instead_of_buffering(monkeypatch):
    from starlette.datastructures import UploadFile as StarletteUploadFile

    def fail_read(self, *args, **kwargs):
        raise AssertionError("upload must stream, not read() the whole file")

    monkeypatch.setattr(StarletteUploadFile, "read", fail_read)
    client = TestClient(create_app())
    payload = b"x" * (2 * 1024 * 1024)
    response = client.post(
        "/api/upload", files={"file": ("big.mp4", payload, "video/mp4")}
    )

    assert response.status_code == 200
    data = response.json()
    try:
        assert Path(data["path"]).stat().st_size == len(payload)
    finally:
        shutil.rmtree(Path(data["path"]).parent, ignore_errors=True)


def test_upload_dir_is_removed_after_job():
    client = TestClient(create_app(service_factory=service_factory(output="X")))
    uploaded = client.post(
        "/api/upload", files={"file": ("c.mp4", b"data", "video/mp4")}
    ).json()
    response = client.post(
        "/api/jobs",
        json={"source": uploaded["path"], "mode": "transcript"},
    )
    wait_for_job(client, response.json()["job_id"])

    assert not Path(uploaded["path"]).parent.exists()


def test_upload_dir_is_removed_when_job_fails():
    client = TestClient(
        create_app(service_factory=service_factory(error=InvalidPathError("boom")))
    )
    uploaded = client.post(
        "/api/upload", files={"file": ("c.mp4", b"data", "video/mp4")}
    ).json()
    response = client.post(
        "/api/jobs",
        json={"source": uploaded["path"], "mode": "transcript"},
    )
    wait_for_job(client, response.json()["job_id"])

    assert not Path(uploaded["path"]).parent.exists()


def test_job_store_prunes_oldest_beyond_limit():
    from src.web.app import JobStore

    store = JobStore(max_jobs=3)
    ids = [store.create().id for _ in range(4)]

    assert store.get(ids[0]) is None
    assert store.get(ids[1]) is not None
    assert store.get(ids[3]) is not None


def test_executor_is_shut_down_with_the_app():
    app = create_app()
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200

    with pytest.raises(RuntimeError):
        app.state.executor.submit(lambda: None)


def test_default_service_factory_loads_dotenv(monkeypatch):
    from src.web import app as web_app

    called = []
    monkeypatch.setattr(web_app, "_load_dotenv", lambda: called.append(True))

    web_app.default_service_factory("video.mp4", "transcript", "markdown", None)

    assert called == [True]


def test_ask_unknown_job_returns_404():
    client = TestClient(create_app())
    response = client.post("/api/jobs/nonexistent/ask", json={"question": "What happened?"})
    assert response.status_code == 404


def test_ask_unfinished_job_returns_409():
    app = create_app()
    job = app.state.store.create()
    app.state.store.update(job.id, status="running", stage="Transcribing")
    client = TestClient(app)

    response = client.post(f"/api/jobs/{job.id}/ask", json={"question": "What happened?"})
    assert response.status_code == 409


def test_ask_failed_job_returns_409_and_keeps_no_evidence():
    app = create_app(
        service_factory=service_factory(error=InvalidPathError("File not found: x"))
    )
    client = TestClient(app)
    job_id = client.post(
        "/api/jobs",
        json={"source": "x.mp4", "mode": "transcript", "output_format": "markdown"},
    ).json()["job_id"]
    wait_for_job(client, job_id)

    stored = app.state.store.get(job_id)
    assert stored is not None
    assert stored.evidence is None

    response = client.post(f"/api/jobs/{job_id}/ask", json={"question": "Anything?"})
    assert response.status_code == 409


def test_ask_empty_question_returns_400():
    from src.providers.qa import EvidenceChunk, JobEvidence

    class ServiceWithEvidence(FakeService):
        def __init__(self):
            super().__init__(output="SUMMARY")
            self.last_evidence = JobEvidence(
                grounding="transcript",
                chunks=(EvidenceChunk("00:00", "Hello world"),),
            )

    app = create_app(service_factory=lambda *_: ServiceWithEvidence())
    client = TestClient(app)
    job_id = client.post(
        "/api/jobs", json={"source": "video.mp4", "mode": "transcript"}
    ).json()["job_id"]
    wait_for_job(client, job_id)

    response = client.post(f"/api/jobs/{job_id}/ask", json={"question": "   "})
    assert response.status_code == 400


@pytest.mark.parametrize("grounding", ["transcript", "summary"])
def test_ask_completed_job_returns_grounded_answer(grounding):
    from src.providers.qa import AnswerResult, Citation, EvidenceChunk, JobEvidence

    evidence = JobEvidence(
        grounding=grounding,
        chunks=(EvidenceChunk("01:20", "The deployment pipeline runs pytest."),),
    )

    class ServiceWithEvidence(FakeService):
        def __init__(self):
            super().__init__(output="SUMMARY")
            self.last_evidence = evidence

    class FakeQA:
        def answer(self, question, job_evidence):
            assert question == "What runs in the deployment pipeline?"
            assert job_evidence == evidence
            return AnswerResult(
                answer="The deployment pipeline runs pytest.",
                citations=(Citation("01:20", "The deployment pipeline runs pytest."),),
                grounding=job_evidence.grounding,
                found=True,
            )

    app = create_app(
        service_factory=lambda *_: ServiceWithEvidence(),
        qa_factory=lambda: FakeQA(),
    )
    client = TestClient(app)
    job_id = client.post(
        "/api/jobs",
        json={"source": "video.mp4", "mode": "transcript" if grounding == "transcript" else "multimodal"},
    ).json()["job_id"]
    wait_for_job(client, job_id)

    response = client.post(
        f"/api/jobs/{job_id}/ask",
        json={"question": "What runs in the deployment pipeline?"},
    )
    assert response.status_code == 200
    assert response.json() == {
        "answer": "The deployment pipeline runs pytest.",
        "citations": [{"time": "01:20", "quote": "The deployment pipeline runs pytest."}],
        "grounding": grounding,
        "found": True,
    }


def test_index_includes_minimal_question_ui():
    client = TestClient(create_app())
    html = client.get("/").text
    assert "/ask" in html
    assert "qa-question" in html
    assert "qa-answers" in html


def test_markdown_job_includes_raw_output_and_rendered_html():
    raw_md = "## Executive Summary\n\nA clear summary.\n\n## Key Conclusions\n\n1. One\n2. Two\n3. Three\n"
    client = TestClient(create_app(service_factory=service_factory(output=raw_md)))
    job_id = client.post(
        "/api/jobs",
        json={"source": "video.mp4", "mode": "transcript", "output_format": "markdown"},
    ).json()["job_id"]

    data = wait_for_job(client, job_id)
    assert data["status"] == "done"
    assert data["output"] == raw_md
    assert data["output_html"] is not None
    assert "<h2>Executive Summary</h2>" in data["output_html"]
    assert "<ol>" in data["output_html"]


def test_json_job_sets_output_html_to_none():
    raw_json = '{"executive_summary": "Hi", "timestamps": [], "conclusions": ["A", "B", "C"]}'
    client = TestClient(create_app(service_factory=service_factory(output=raw_json)))
    job_id = client.post(
        "/api/jobs",
        json={"source": "video.mp4", "mode": "transcript", "output_format": "json"},
    ).json()["job_id"]

    data = wait_for_job(client, job_id)
    assert data["status"] == "done"
    assert data["output"] == raw_json
    assert data["output_html"] is None


def test_index_preserves_ids_accessibility_and_no_external_scripts():
    client = TestClient(create_app())
    html = client.get("/").text

    for element_id in (
        'id="form"',
        'id="source"',
        'id="file"',
        'id="mode"',
        'id="format"',
        'id="submit"',
        'id="status"',
        'id="error"',
        'id="result-card"',
        'id="result"',
        'id="download"',
        'id="qa-form"',
        'id="qa-question"',
        'id="qa-submit"',
        'id="qa-answers"',
    ):
        assert element_id in html

    assert 'aria-live="polite"' in html
    assert 'role="alert"' in html
    assert 'for="qa-question"' in html
    assert "<script src=" not in html.lower()
    assert "http://" not in html.lower().split("<script>")[0]
    assert "cdn" not in html.lower()


def test_index_fixes_control_contrast_and_shows_elapsed_seconds():
    client = TestClient(create_app())
    html = client.get("/").text

    assert "color-scheme: light dark" not in html
    assert "::placeholder" in html
    assert "textarea" in html
    assert "color: #0f172a" in html
    assert "setInterval" in html


def test_local_file_job_exposes_media_url_and_streams_video(tmp_path):
    video = tmp_path / "lecture.mp4"
    video.write_bytes(b"0123456789abcdef")

    client = TestClient(create_app(service_factory=service_factory(output="SUMMARY")))
    created = client.post(
        "/api/jobs",
        json={"source": str(video), "mode": "transcript", "output_format": "markdown"},
    )
    assert created.status_code == 200
    job_id = created.json()["job_id"]
    assert created.json()["media_url"] == f"/api/jobs/{job_id}/media"

    wait_for_job(client, job_id)

    media_resp = client.get(f"/api/jobs/{job_id}/media")
    assert media_resp.status_code == 200
    assert media_resp.content == b"0123456789abcdef"

    range_resp = client.get(
        f"/api/jobs/{job_id}/media", headers={"Range": "bytes=0-3"}
    )
    assert range_resp.status_code == 206
    assert range_resp.content == b"0123"


def test_media_endpoint_returns_404_for_missing_url_or_non_video(tmp_path):
    secret = tmp_path / "notes.txt"
    secret.write_text("not a video", encoding="utf-8")

    client = TestClient(create_app(service_factory=service_factory(output="SUMMARY")))
    assert client.get("/api/jobs/nonexistent/media").status_code == 404

    url_job = client.post(
        "/api/jobs",
        json={
            "source": "https://youtu.be/dQw4w9WgXcQ",
            "mode": "transcript",
            "output_format": "markdown",
        },
    ).json()
    assert url_job["media_url"] is None
    assert client.get(f"/api/jobs/{url_job['job_id']}/media").status_code == 404

    non_video_job = client.post(
        "/api/jobs",
        json={"source": str(secret), "mode": "transcript", "output_format": "markdown"},
    ).json()
    assert non_video_job["media_url"] is None
    assert client.get(f"/api/jobs/{non_video_job['job_id']}/media").status_code == 404


def test_index_includes_video_studio_and_spanish_ui():
    client = TestClient(create_app())
    html = client.get("/").text

    assert 'lang="es"' in html
    assert 'id="video-stage"' in html
    assert 'id="video-player"' in html
    assert 'role="tablist"' in html
    assert "youtube-nocookie.com/embed/" in html
    assert "createObjectURL" in html
    assert "seekVideo" in html
    assert 'rel="icon"' in html
    assert 'id="video-chapters"' in html
    assert 'id="error-panel"' in html


def test_favicon_and_health_alias_do_not_404():
    client = TestClient(create_app())
    assert client.get("/health").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}
    fav = client.get("/favicon.ico")
    assert fav.status_code == 200
    assert "svg" in fav.headers["content-type"]


def test_find_media_bin_dir_discovers_winget_ffmpeg(tmp_path):
    from src.web.app import _find_media_bin_dir

    bin_dir = (
        tmp_path
        / "Microsoft"
        / "WinGet"
        / "Packages"
        / "Gyan.FFmpeg_test"
        / "ffmpeg-9.1"
        / "bin"
    )
    bin_dir.mkdir(parents=True)
    (bin_dir / "ffprobe.exe").write_bytes(b"exe")
    (bin_dir / "ffmpeg.exe").write_bytes(b"exe")

    found = _find_media_bin_dir(local_app_data=tmp_path)
    assert found == bin_dir


def test_index_includes_qa_notes_export_control_and_embedded_formatter():
    client = TestClient(create_app())
    html = client.get("/").text

    panel_qa_pos = html.index('id="panel-qa"')
    qa_section_pos = html.index('id="qa-section"')
    panel_qa_html = html[panel_qa_pos:qa_section_pos]

    assert 'id="download-notes"' in panel_qa_html
    assert 'type="button"' in panel_qa_html
    assert "Descargar notas de preguntas (.md)" in panel_qa_html
    assert 'aria-live="polite"' in panel_qa_html

    assert (
        "Aún no hay notas para descargar. Haz una pregunta para generarlas." in html
    )
    assert "notas-preguntas.md" in html
    assert "function formatQaNotesMarkdown" in html
    assert "<script src=" not in html.lower()
    assert "notes.js" not in html.lower()

    for forbidden_persistence in (
        "localStorage",
        "sessionStorage",
        "indexedDB",
        "document.cookie",
    ):
        assert forbidden_persistence not in html

    assert 'id="download"' in html
    assert "'summary.' + extension" in html



