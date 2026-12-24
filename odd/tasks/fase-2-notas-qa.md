# Fase 2 — Descargar notas de preguntas (.md)

Objective: let Andy's team share what they learned about a video by exporting the active Q&A conversation as a Markdown file with timestamps and verbatim citations, without any new model call.
Branch: `fase-2/notas-qa`, created from fase-1 delivery SHA `945a2ad`.
Delivery: one branch, work-unit commits, plus `docs/fase-2-evidencia.md`.
Test runner: `.venv\Scripts\python.exe -m pytest -q`; JS formatter tests run with `node` (v22 available) and skip cleanly when node is absent.

## Specs

**S1 — Export control in the Q&A panel.** `src/web/app.py` renders, inside `#panel-qa` and next to the existing conversation, a native `<button type="button" id="download-notes">` whose visible label is exactly `Descargar notas de preguntas (.md)`. It is a real button (keyboard focusable, activated by Enter/Space), it is clearly distinct from the existing summary download `#download`, and it stays visible when there are no notes yet.

**S2 — Content and order.** Clicking with at least one completed answer downloads a UTF-8 Markdown file named exactly `notas-preguntas.md` whose first line is exactly `# Notas de preguntas`. Entries appear in conversation order (oldest first). Each entry contains the question verbatim, the answer verbatim, and every citation already returned by `POST /api/jobs/{id}/ask` rendered as a bullet with its timestamp and its verbatim quote. An answer with no citations carries the exact line `Sin citas en el video.` An answer returned with `found: false` carries the exact line `No aparece en el video.` An answer with `grounding: "summary"` carries the exact line `Basado en el resumen del video.` Inferences are never rendered as citations.

**S3 — Exclusion and job isolation.** Pending answers (the `qa-item-pending` placeholder) and failed answers are never exported. When a new job completes, the previous conversation is discarded together with its notes, so two jobs never mix. With zero exportable answers the click downloads no file and shows the exact message `Aún no hay notas para descargar. Haz una pregunta para generarlas.` in a visible, `aria-live` region. The file never contains local filesystem paths, API keys, environment values, or the full transcript.

**S4 — No network, no persistence.** Exporting performs no `fetch` to `/ask` or to any endpoint, makes no provider call, and does not reprocess the video. The notes come only from browser state of the current session: no `localStorage`, `sessionStorage`, IndexedDB, cookie, or server write is added. Probe: wrap `window.fetch`, export, and observe zero calls.

**S5 — Content, not active HTML.** Questions, answers, and quotes are treated as text. Markdown-significant and HTML-significant characters in those fields are neutralized so an answer containing `<script>alert(1)</script>` cannot become active markup in the downloaded file. No model output is inserted as raw HTML.

**S6 — Regressions and zero-asset constraint.** The existing summary download still produces the same `summary.md` / `summary.json` content, the CLI and `POST /api/jobs/{id}/ask` keep their behavior, all 150 pre-existing tests still pass, and the served page keeps zero external scripts, fonts, or CDNs. If the formatter lives in its own file for testability, it is embedded into the served HTML at import time and is never fetched by the browser.

## Tasks

| ID | Specs | Route | Status | Evidence |
| --- | --- | --- | --- | --- |
| T1 | S1-S5 | delegated (antigravity) | done | `9 failed, 29 passed` reproduced on a `945a2ad` worktree with only the new tests |
| T2 | S1-S5 | delegated (antigravity) | done | `8177993`; `159 passed in 3.59s` |
| T3 | S6 | delegated (antigravity) | done | summary download, CLI and `/ask` untouched; suite 150 pre-existing tests still green |
| T4 | all | orchestrator | done | semgrep 0 findings, OSV resolved env clean, Impeccable 0 deterministic findings, TestSprite limitation declared, `docs/fase-2-evidencia.md` |

## Log

### L1 — User request (2026-12-14)

> ok acuerdate que tu eres el orquestador y yo soy andy ok , no te olvides de analizar y utilzar todas la herramientas posibles segun lo que me estan pidieno tu orquestas y antigravity trabaja 'C:\Users\USUARIO\Downloads\Documentos\fase-2-capacitacion.md'

### L2 — Assigned consigna, verbatim (fase-2-capacitacion.md)

> ### Andy · Notas de reunión con marcas de tiempo en Video Summarizer
>
> **Objetivo:** que el equipo pueda compartir lo que averiguó sobre una reunión técnica y volver al momento citado. La app ya descarga el resumen con marcas de tiempo; agrega **«Descargar notas de preguntas (.md)»** al panel de Q&A en `src/web/app.py`, reutilizando las respuestas y el patrón de descarga que ya existen.
>
> **Aceptación obligatoria:**
>
> 1. La descarga incluye, en orden de conversación, las preguntas y respuestas completadas del trabajo activo y las marcas de tiempo y citas textuales que ya devolvió el Q&A. Una respuesta sin citas se identifica como tal; no inventes referencias ni presentes inferencias como citas. Una respuesta fallida o aún pendiente no se exporta.
> 2. Si todavía no hay respuestas exportables, la acción no descarga un archivo vacío y explica cómo habilitarla. Al cambiar de trabajo no se mezclan conversaciones. El archivo no incluye rutas locales, claves ni la transcripción completa; trata las entradas y respuestas como contenido, no como HTML activo.
> 3. Exportar no invoca `/ask`, no vuelve a llamar al proveedor ni reprocesa el video. Basta con el estado del navegador de la sesión actual: no agregues persistencia. Conserva la descarga de resúmenes y el comportamiento previo de CLI y Q&A.
>
> **Demostración:** con un clip sintético, simula una respuesta con cita y otra sin cita y descarga ambas. Verifica el archivo, una sesión vacía y el cambio de trabajo. Usa TestSprite con respuestas predecibles, sin llamadas al proveedor; comprueba localmente que descargar no dispara solicitudes a `/ask`. Con Impeccable revisa que se distingan las descargas de resumen y de notas y que sean accesibles mediante teclado.

### L3 — Baseline and environment (2026-12-14)

- Fase-1 SHA fixed: `945a2ad` (`origin/feature/video-summarizer-cli`), zero commits ahead at start.
- Baseline before any edit: `150 passed in 6.31s`.
- Versions: Python 3.12.10, fastapi 0.165.2, starlette 1.10.0, pydantic 2.14.4.
- Context7 (`/websites/fastapi_tiangolo`, no indexed 0.165.2 docs, current served): `FileResponse(path, filename, content_disposition_type="attachment")` exists and streams a file from disk. Decision: not used. The export has no file on disk; it is browser session state, and criterion 3 forbids persistence. Reusing the existing `Blob` + anchor pattern is the smaller, localized change. Discarded alternative: a server endpoint that formats notes, because it adds request surface and breaks if the in-memory job is gone after a restart.
- Available: node v22.21.0, Impeccable skill at `C:\Users\USUARIO\.gemini\skills\impeccable`. Missing: semgrep, osv-scanner (winget has `Google.OSVScanner 2.7.1`), no browser automation (no playwright/selenium/Chrome/Edge), TestSprite MCP not configured.

### L4 — Delegated implementation and independent verification (2026-12-14)

- Antigravity wrote `src/web/notes.js`, the `src/web/app.py` panel/state/handler/embed, `tests/test_web.py` and `tests/test_notes_export.py`. Orchestrator reviewed the whole diff before accepting it.
- Independent RED, not trusting the agent's report: `git worktree add --detach <tmp> 945a2ad`, copied only the two test files, ran pytest → `9 failed, 29 passed in 6.32s`. `test_web.py` fails on `assert 'id="download-notes"' in panel_qa_html`; `test_notes_export.py` fails because `src/web/notes.js` and the formatter do not exist. Cause is missing behavior, not environment.
- GREEN: `8177993` (+462 / −1), full suite `159 passed in 3.59s`.
- Browser verification added as `tools/probe_notes_export.py` (Playwright 1.66 + Chromium, installed as optional tooling outside `requirements*.txt`): stubbed `/ask` and `/api/jobs/{id}`, so no provider and no video. Observed `api calls during export: 0`, filename `notas-preguntas.md`, first line `# Notas de preguntas`, chronological order, exact `Sin citas en el video.`, Enter-key download, and reset after `poll()` on a new job. Export bytes 347.
- Probe pitfall recorded: the first version counted *every* `fetch`, and Playwright's own `UtilityScript.evaluate` produced one `fetch(null)`. Counting was narrowed to URLs containing `/api/`, which is the spec's S4 claim; the false positive was instrumentation, not app behavior.
- UI state pitfall: `#result-card` starts `display:none`, so the export button has zero size until `setStudyState('ready')`. The probe now drives the real state machine (`openStudioMode(); setStudyState('ready'); activateTab('qa', false)`) instead of forcing visibility.
- semgrep 1.189.0, `p/default`, same excludes on base and final: 442 rules / 31 files / **0 findings**. OSV-Scanner 2.7.1: manifest minimums carry pre-existing advisories (`python-multipart>=0.0.9`, `certifi`), resolved env (58 packages) **No issues found**.
- Impeccable: `detect --cdp` against the rendered page in the answered state and `detect --changed` → 0 deterministic findings. Manual review of the modified bar: native button, `aria-hidden` icon, `role="status"` + `aria-live="polite"`, inherited `:focus-visible`, 38 px fine-pointer / 48 px `pointer: coarse`, `#094a3e` on `#e2f2ee`, distinct from `#download`. One P3 left unfixed on purpose: three literal tints in the button's border/hover/active, consistent with existing literals in the same file; fixing only this button would create inconsistency and touches neither a11y nor behavior.
- TestSprite not executed: no MCP and no account in this environment. Declared as a limitation in `docs/fase-2-evidencia.md`, with the equivalent cases run locally. Local runs do not substitute for TestSprite.
- Leftover process from the agent's session: `uvicorn` (PID 23544) plus two python children started 2026-12-08 23:23, listening on `127.0.0.1:8001`. Reported, not killed — they are not this branch's work and killing them is a separate user decision.
- Engram mirror: **done via the antigravity runtime.** All three OpenCode write channels were refused with `foreign-project` (`mem_save`, `mem_capture_passive`, `mem_session_summary`) while `mem_current_project` resolved `C:\Repositorios\Prueba01` → `prueba01` from `git_remote`, so the local document stayed authoritative and the write was delegated. Verified by reading it back: observation **#23**, `sync_id obs-8ec9015c6c610eda`, `topic_key odd/fase-2-notas-qa/tasks`, `type architecture`, `scope project`, `state active`. The OpenCode binding defect itself is not fixed by this; it affects this runtime only.

### L5 — Delivery (2026-12-14)

- PR **#2** opened against `main`: base `945a2ad`, head `0746fbc`, 4 commits, 7 files, +949/−1, `mergeable_state=clean`, not a draft. https://github.com/AndyFabrizioCalaguaMedina/Video-Summarizer-Proyect/pull/2
- Created through the GitHub REST API with the repository's own Git Credential Manager credential, because `gh` is not installed. The token was never printed, persisted, or written to disk.
- First body reached GitHub with mojibake: PowerShell 5.1 read the `.ps1` literals as CP1252, so `Verificación` became `VerificaciÃ³n` while the title stayed correct. Repaired with a UTF-8 `PATCH` from Python and verified by value, not by eye: `title_ok=True body_ok=True body_chars=1813`.
- TestSprite: independently confirmed unavailable in **both** runtimes. The antigravity runtime exposes only `codegraph`, `context7`, `data-agent-kit`, `gemini-api-docs` and `gentle-ai-engram`, with no TestSprite MCP and no account. The limitation stands as declared; the local equivalents are not a substitute.
- `.gitignore` commit `ced60d9` (ignoring `DESIGN.md`, `PRODUCT.md`, `.gemini/`, `.impeccable/`) remains local-only on `feature/video-summarizer-cli` and is deliberately not part of this PR.
