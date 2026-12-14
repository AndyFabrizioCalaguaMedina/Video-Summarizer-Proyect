"""Reproducible browser probe for the Q&A notes export (Fase 2).

Runs the real page in headless Chromium with every API call stubbed, so it
needs no provider credentials and no video. Verifies the acceptance criteria
that the Python suite cannot exercise without a browser:

- empty session: no file is downloaded and the exact hint is shown
- chronological order, citations, and the no-citation marker
- zero API calls during the export
- keyboard activation (Enter)
- switching jobs discards the previous conversation

Optional tooling (not a runtime dependency):

    .venv\\Scripts\\python.exe -m pip install playwright
    .venv\\Scripts\\playwright.exe install chromium
    .venv\\Scripts\\python.exe tools/probe_notes_export.py
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from src.web.app import INDEX_HTML

PORT = 8099
BASE = f"http://127.0.0.1:{PORT}"
EMPTY_MESSAGE = (
    "Aún no hay notas para descargar. Haz una pregunta para generarlas."
)

ANSWERS = {
    "presupuesto": {
        "answer": "El presupuesto de marketing es de $100,000.",
        "citations": [
            {"time": "00:04", "quote": "El presupuesto de marketing es cien mil dólares."},
            {"time": "01:12", "quote": "Se ejecutará durante el primer trimestre."},
        ],
        "grounding": "transcript",
        "found": True,
    },
    "lanzamiento": {
        "answer": "El lanzamiento está programado para el 15 de marzo.",
        "citations": [],
        "grounding": "transcript",
        "found": True,
    },
}


def build_stub() -> FastAPI:
    stub = FastAPI()

    @stub.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML

    @stub.post("/api/jobs/{job_id}/ask")
    async def ask(job_id: str, request: Request) -> JSONResponse:
        body = await request.json()
        question = str(body.get("question", "")).lower()
        for key, payload in ANSWERS.items():
            if key in question:
                return JSONResponse(payload)
        return JSONResponse(
            {
                "answer": "No aparece en el video.",
                "citations": [],
                "grounding": "transcript",
                "found": False,
            }
        )

    @stub.get("/api/jobs/{job_id}")
    def job(job_id: str) -> dict[str, object]:
        return {
            "job_id": job_id,
            "status": "done",
            "stage": "Completed",
            "output": "# Resumen\n\nContenido.",
            "output_html": "<h1>Resumen</h1><p>Contenido.</p>",
            "error": None,
        }

    return stub


def run_probe() -> list[str]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return [
            "playwright is not installed: "
            "pip install playwright && playwright install chromium"
        ]

    failures: list[str] = []
    thread = threading.Thread(
        target=lambda: uvicorn.run(
            build_stub(), host="127.0.0.1", port=PORT, log_level="error"
        ),
        daemon=True,
    )
    thread.start()
    time.sleep(2.5)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(accept_downloads=True)
        page = context.new_page()
        downloads: list[object] = []
        page.on("download", downloads.append)
        page.goto(BASE, wait_until="load")

        page.evaluate("currentJobId = 'probe-job'")
        page.evaluate("openStudioMode(); setStudyState('ready'); activateTab('qa', false)")

        downloads.clear()
        page.click("#download-notes")
        page.wait_for_timeout(400)
        status = page.inner_text("#download-notes-status").strip()
        if downloads:
            failures.append("empty session downloaded a file")
        if status != EMPTY_MESSAGE:
            failures.append(f"empty hint mismatch: {status!r}")

        page.fill("#qa-question", "¿Cuál es el presupuesto de marketing?")
        page.click("#qa-submit")
        page.wait_for_selector(".qa-item", timeout=5000)
        page.fill("#qa-question", "¿Cuándo es el lanzamiento?")
        page.click("#qa-submit")
        page.wait_for_function(
            "document.querySelectorAll('.qa-item').length === 2", timeout=5000
        )

        page.evaluate(
            "window.__apiFetches = 0;"
            "const __origFetch = window.fetch.bind(window);"
            "window.fetch = (...args) => { if (String(args[0]).indexOf('/api/') !== -1)"
            " { window.__apiFetches += 1; } return __origFetch(...args); };"
        )
        downloads.clear()
        with page.expect_download(timeout=5000) as info:
            page.click("#download-notes")
        download = info.value
        target = Path(tempfile.mkdtemp(prefix="notes-probe-")) / "notas-preguntas.md"
        download.save_as(str(target))
        text = target.read_text(encoding="utf-8")
        api_fetches = page.evaluate("window.__apiFetches")

        if api_fetches != 0:
            failures.append(f"export performed {api_fetches} API calls")
        if download.suggested_filename != "notas-preguntas.md":
            failures.append(f"wrong filename: {download.suggested_filename}")
        if text.splitlines()[0] != "# Notas de preguntas":
            failures.append(f"wrong first line: {text.splitlines()[0]!r}")
        q1 = text.find("¿Cuál es el presupuesto de marketing?")
        q2 = text.find("¿Cuándo es el lanzamiento?")
        if not 0 <= q1 < q2:
            failures.append("questions are not in chronological order")
        for needle in (
            "El presupuesto de marketing es de $100,000.",
            "00:04",
            "«El presupuesto de marketing es cien mil dólares.»",
            "01:12",
            "«Se ejecutará durante el primer trimestre.»",
        ):
            if needle not in text:
                failures.append(f"missing from export: {needle}")
        if "Sin citas en el video." not in text.splitlines():
            failures.append("missing the no-citations marker")

        downloads.clear()
        page.focus("#download-notes")
        with page.expect_download(timeout=5000):
            page.keyboard.press("Enter")

        page.evaluate("poll('probe-job')")
        page.wait_for_timeout(800)
        page.click("#tab-qa")
        downloads.clear()
        page.click("#download-notes")
        page.wait_for_timeout(400)
        status = page.inner_text("#download-notes-status").strip()
        if downloads:
            failures.append("job switch exported stale notes")
        if status != EMPTY_MESSAGE:
            failures.append(f"job switch hint mismatch: {status!r}")

        browser.close()

    print(f"export file: {target}")
    print(f"api calls during export: {api_fetches}")
    print(f"export bytes: {len(text.encode('utf-8'))}")
    return failures


def main() -> int:
    failures = run_probe()
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print("ALL PROBE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
