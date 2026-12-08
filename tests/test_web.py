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
