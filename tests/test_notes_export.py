"""Tests for the pure Q&A Markdown notes formatter in src/web/notes.js."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTES_JS = REPO_ROOT / "src" / "web" / "notes.js"

NODE_RUNNER = r"""
const fs = require('fs');
const notesPath = process.argv[1];
const mod = require(notesPath);
const formatQaNotesMarkdown =
  (mod && mod.formatQaNotesMarkdown) || globalThis.formatQaNotesMarkdown;
const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const result = formatQaNotesMarkdown(payload);
process.stdout.write(JSON.stringify({ result }));
"""


def _run_formatter(entries):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed in PATH")
    assert NOTES_JS.is_file(), f"Missing formatter file: {NOTES_JS}"
    completed = subprocess.run(
        [node, "-e", NODE_RUNNER, str(NOTES_JS)],
        input=json.dumps(entries),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert completed.returncode == 0, f"node failed: {completed.stderr}"
    return json.loads(completed.stdout)["result"]


def test_empty_entries_returns_empty_string():
    assert _run_formatter([]) == ""


def test_chronological_order_and_citations_with_guillemets():
    entries = [
        {
            "question": "¿Cuál es el presupuesto de marketing?",
            "answer": "El presupuesto anunciado es de $100,000.",
            "citations": [
                {"time": "00:04", "quote": "El presupuesto de marketing es cien mil dólares."},
                {"time": "01:12", "quote": "Se ejecutará durante el primer trimestre."},
            ],
            "grounding": "transcript",
            "found": True,
        },
        {
            "question": "¿Cuándo es el lanzamiento?",
            "answer": "El lanzamiento está programado para el 15 de marzo.",
            "citations": [{"time": "00:09", "quote": "Lanzamos el 15 de marzo."}],
            "grounding": "transcript",
            "found": True,
        },
    ]

    md = _run_formatter(entries)
    lines = md.splitlines()

    assert lines[0] == "# Notas de preguntas"
    pos_q1 = md.index("¿Cuál es el presupuesto de marketing?")
    pos_q2 = md.index("¿Cuándo es el lanzamiento?")
    assert pos_q1 < pos_q2

    assert "El presupuesto anunciado es de $100,000." in md
    assert "00:04" in md
    assert "«El presupuesto de marketing es cien mil dólares.»" in md
    assert "01:12" in md
    assert "«Se ejecutará durante el primer trimestre.»" in md
    assert "00:09" in md
    assert "«Lanzamos el 15 de marzo.»" in md
    assert "Sin citas en el video." not in md


def test_answer_without_citations_includes_exact_no_citations_line():
    entries = [
        {
            "question": "¿Qué arquitectura propone el ponente?",
            "answer": "Propone una arquitectura modular en capas.",
            "citations": [],
            "grounding": "transcript",
            "found": True,
        }
    ]

    md = _run_formatter(entries)
    assert md.splitlines()[0] == "# Notas de preguntas"
    assert "Propone una arquitectura modular en capas." in md
    assert "Sin citas en el video." in md.splitlines()


def test_found_false_includes_exact_not_in_video_line():
    entries = [
        {
            "question": "¿Cuál es la receta del pan de masa madre?",
            "answer": "El video no menciona ninguna receta de pan.",
            "citations": [],
            "grounding": "transcript",
            "found": False,
        }
    ]

    md = _run_formatter(entries)
    lines = md.splitlines()
    assert "No aparece en el video." in lines
    assert "Sin citas en el video." in lines


def test_grounding_summary_includes_exact_summary_line():
    entries = [
        {
            "question": "¿Qué se ve en las diapositivas?",
            "answer": "Se muestran los objetivos del proyecto.",
            "citations": [{"time": "02:30", "quote": "Objetivos del proyecto"}],
            "grounding": "summary",
            "found": True,
        }
    ]

    md = _run_formatter(entries)
    assert "Basado en el resumen del video." in md.splitlines()


def test_inference_is_kept_in_answer_and_never_emitted_as_citation():
    entries = [
        {
            "question": "¿Qué grupo tuvo el problema más serio?",
            "answer": (
                "El profesor criticó al grupo B.\n\n"
                "Inferencia: El grupo B presenta el mayor riesgo técnico."
            ),
            "citations": [{"time": "05:15", "quote": "El grupo B no validó entradas."}],
            "grounding": "transcript",
            "found": True,
        }
    ]

    md = _run_formatter(entries)
    assert "Inferencia: El grupo B presenta el mayor riesgo técnico." in md
    citation_bullets = [line for line in md.splitlines() if line.startswith("- ")]
    assert len(citation_bullets) == 1
    assert "Inferencia" not in citation_bullets[0]
    assert "05:15" in citation_bullets[0]


def test_neutralizes_html_and_markdown_in_question_answer_and_quote():
    entries = [
        {
            "question": "### ¿Qué hace <script>alert(1)</script> y [link](https://evil.test)?",
            "answer": "Usa <img src=x onerror=alert(1)> y ```js\nalert(2)\n``` con **negrita**.",
            "citations": [
                {
                    "time": "01:05",
                    "quote": "<script>steal()</script> y [haz clic](javascript:alert(1))",
                }
            ],
            "grounding": "transcript",
            "found": True,
        }
    ]

    md = _run_formatter(entries)
    assert "<script>" not in md
    assert "</script>" not in md
    assert "<img " not in md
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in md
    assert "&lt;img src=x onerror=alert(1)&gt;" in md
    assert "&lt;script&gt;steal()&lt;/script&gt;" in md
    assert "[link](https://evil.test)" not in md
    assert "[haz clic](javascript:alert(1))" not in md
    assert "```js" not in md


def test_excludes_pending_failed_entries_and_sensitive_metadata():
    entries = [
        {
            "question": "Pregunta pendiente",
            "answer": "Buscando...",
            "pending": True,
            "citations": [],
            "grounding": "transcript",
            "found": True,
        },
        {
            "question": "Pregunta fallida",
            "answer": "Error 502",
            "status": "error",
            "citations": [],
            "grounding": "transcript",
            "found": False,
        },
        {
            "question": "¿Cuál es la conclusión?",
            "answer": "Usar caché evita volver a transcribir.",
            "citations": [{"time": "10:00", "quote": "La caché ahorra tiempo."}],
            "grounding": "transcript",
            "found": True,
            "source": r"C:\Users\USUARIO\Videos\privado.mp4",
            "media_path": r"C:\Users\USUARIO\AppData\Local\Temp\upload.mp4",
            "api_key": "AIzaSecretKeyExample12345",
            "full_transcript": "TRANSCRIPCION COMPLETA SECRETA QUE NO DEBE SALIR",
        },
    ]

    md = _run_formatter(entries)
    assert "Pregunta pendiente" not in md
    assert "Pregunta fallida" not in md
    assert "¿Cuál es la conclusión?" in md
    assert r"C:\Users\USUARIO" not in md
    assert "privado.mp4" not in md
    assert "upload.mp4" not in md
    assert "AIzaSecretKeyExample12345" not in md
    assert "TRANSCRIPCION COMPLETA SECRETA" not in md
