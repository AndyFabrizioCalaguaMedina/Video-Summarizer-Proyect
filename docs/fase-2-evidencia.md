# Fase 2 · Evidencia — Descargar notas de preguntas (.md)

**Proyecto:** Video Summarizer · **Responsable:** Andy
**Funcionalidad:** exportar preguntas, respuestas y citas del video a Markdown, sin otra llamada al modelo.

## Identificadores

| Dato | Valor |
| --- | --- |
| SHA base (entrega fase 1) | `945a2ad` — `origin/feature/video-summarizer-cli` |
| SHA del cambio de código | `8177993` |
| SHA final de la rama | el tip de `fase-2/notas-qa` (`git rev-parse HEAD`); el commit de evidencia se agrega después del código |
| Rama | `fase-2/notas-qa` |
| Pull request | https://github.com/AndyFabrizioCalaguaMedina/Video-Summarizer-Proyect/pull/2 (base `main`, head `fase-2/notas-qa`) |
| Especificación ODD | `odd/tasks/fase-2-notas-qa.md` (S1–S6, T1–T4) |

El diff de código se obtiene con:

```bash
git diff --stat 945a2ad 8177993
git diff 945a2ad 8177993
```

## Alcance

**Incluye:** botón «Descargar notas de preguntas (.md)» en el panel de Q&A; exportación en orden de conversación con pregunta, respuesta, marca de tiempo y cita textual; marca explícita cuando una respuesta no trae citas, cuando el tema no aparece en el video y cuando la respuesta se apoya en el resumen; mensaje exacto si no hay notas; aislamiento entre trabajos.

**No incluye:** persistencia (ni localStorage, ni servidor, ni base de datos), llamadas nuevas al proveedor o a `/ask`, cambios en la CLI, cambios en la descarga del resumen, dependencias nuevas de runtime.

Todo el formateo ocurre en el navegador. `src/web/notes.js` se embebe en el HTML servido al importar, así que la página sigue sin scripts externos ni CDN.

## Punto de partida (día 1)

- SHA de fase 1 fijado antes de editar: `945a2ad`, sin commits por delante.
- Suite base: **150 passed in 6.31s**. Fallos previos: **ninguno**.
- Versiones: Python 3.12.10, fastapi 0.165.2, starlette 1.10.0, pydantic 2.14.4, node v22.21.0.

### Context7

| Campo | Valor |
| --- | --- |
| Biblioteca | FastAPI |
| Versión | 0.165.2 (Context7 no tiene índice para esa versión exacta; sirvió la documentación vigente) |
| Pregunta | Cómo devolver un archivo descargable con `Content-Disposition` |
| Enlace | https://fastapi.tiangolo.com/reference/responses/ |
| Respuesta | `FileResponse(path, filename, content_disposition_type="attachment")` sirve un archivo del disco |
| Decisión | **No usarlo.** La exportación no tiene archivo en disco: es estado del navegador y el criterio 3 prohíbe persistencia. Se reutiliza el patrón `Blob` + anchor existente. Alternativa descartada: un endpoint que formatee las notas; agrega superficie de petición y falla si el trabajo en memoria ya no existe tras un reinicio |

## Prueba primero (RED)

Las 9 pruebas nuevas se escribieron antes de implementar. Para verificar el RED sin depender del reporte del agente, se aplicaron **solo las pruebas** sobre un worktree limpio en `945a2ad`:

```bash
git worktree add --detach <tmp> 945a2ad
cp tests/test_web.py tests/test_notes_export.py <tmp>/tests/
.venv/Scripts/python.exe -m pytest tests/test_notes_export.py tests/test_web.py -q
```

Resultado observado: **9 failed, 29 passed in 6.32s**.

- `test_web.py`: falla en `assert 'id="download-notes"' in panel_qa_html` — el botón no existe.
- `test_notes_export.py`: falla porque `src/web/notes.js` no existe y el formateador no está definido.

El RED falla por ausencia de comportamiento, no por un error de entorno.

## Implementación (GREEN)

| Archivo | Cambio |
| --- | --- |
| `src/web/notes.js` | nuevo; formateador puro, sin dependencias, ejecutable en navegador y en Node |
| `src/web/app.py` | botón y estado del panel de Q&A, lista en memoria, manejador de descarga, embebido del formateador |
| `tests/test_web.py` | contrato del HTML servido |
| `tests/test_notes_export.py` | 8 pruebas funcionales del formateador real vía Node |

Diff del commit de código: **462 inserciones, 1 eliminación**.

```bash
.venv/Scripts/python.exe -m pytest -q
# 159 passed in 3.59s   (150 previas + 9 nuevas)
```

## Verificación funcional externa

El comportamiento del navegador no se puede cubrir con pytest. Se agregó `tools/probe_notes_export.py`, que ejecuta la página real en Chromium headless con **todas** las respuestas de la API simuladas: sin credenciales, sin video y sin proveedor.

```bash
.venv/Scripts/python.exe -m pip install playwright
.venv/Scripts/python.exe -m playwright install chromium
.venv/Scripts/python.exe tools/probe_notes_export.py
```

Resultado observado:

```
export file: .../notas-preguntas.md
api calls during export: 0
export bytes: 347
ALL PROBE CHECKS PASSED
```

Playwright se instaló solo en el `.venv` local (ignorado por git) para ejecutar el probe; **no** está en `requirements*.txt` ni es dependencia de runtime o de la suite. Un checkout limpio pasa las 159 pruebas sin él.

| Caso | Resultado observado |
| --- | --- |
| Sesión sin preguntas | No descarga; muestra `Aún no hay notas para descargar. Haz una pregunta para generarlas.` |
| Dos respuestas, una con citas y otra sin citas | Archivo en orden cronológico; citas con `MM:SS` y texto entre comillas angulares; `Sin citas en el video.` en la segunda |
| Exportar | **0 llamadas a `/api/`**; nombre `notas-preguntas.md`; primera línea `# Notas de preguntas` |
| Teclado | Foco en el botón + `Enter` descarga el archivo |
| Cambio de trabajo | La conversación anterior se descarta; vuelve al mensaje exacto y no descarga notas viejas |

Además se revisaron capturas a 1280 px y 390 px: sin desbordamiento horizontal, botón legible y separado visualmente de la descarga de resumen.

## Seguridad

### Semgrep Community Edition

```bash
semgrep scan --config p/default --metrics off \
  --exclude .venv --exclude .git --exclude node_modules \
  --exclude .gemini --exclude .impeccable --exclude bin --exclude test \
  src tests
```

Versión 1.189.0. Misma configuración en base y final: **442 reglas, 31 archivos, 0 hallazgos** en ambos.
La exclusión de `.venv`, `.git` y directorios de herramientas evita escanear código de terceros; no se silenció ninguna regla.

### OSV-Scanner v2

Versión 2.7.1.

```bash
osv-scanner scan source --lockfile=requirements.txt
osv-scanner scan source --lockfile=requirements-dev.txt
osv-scanner scan source --lockfile=<freeze del entorno>
```

| Objetivo | Resultado |
| --- | --- |
| Manifiestos | Avisos al evaluar los **mínimos declarados** (`python-multipart>=0.0.9`, `certifi`, entradas de httpx/httpcore) |
| Entorno resuelto (58 paquetes) | **No issues found** |

Los avisos de los manifiestos son **preexistentes**, no los introduce este cambio: el mínimo `python-multipart>=0.0.9` permite versiones con avisos, pero lo instalado es `0.0.34`, sin problemas. El cambio no toca dependencias.

### Datos y entradas

- El archivo exportado no contiene rutas locales, claves, variables de entorno ni la transcripción completa; hay una prueba con metadata sensible que lo verifica.
- Preguntas, respuestas y citas se neutralizan: `&`, `<`, `>` se convierten en entidades y se escapan caracteres de sintaxis Markdown. Una respuesta con `<script>` no produce HTML activo.
- No se agregó ningún endpoint ni persistencia.

### Riesgos preexistentes

- `GET /api/jobs/{id}/media` sirve archivos locales del trabajo si la app se expone en `0.0.0.0`; en `127.0.0.1` es inofensivo. No lo cambia esta entrega.
- `JobStore` vive en memoria: al reiniciar el servidor se pierden los trabajos. Documentado como límite.

## Impeccable

- `impeccable detect` sobre la página renderizada vía CDP (estado real: panel de Q&A abierto, una respuesta con citas) y sobre los archivos cambiados: **0 hallazgos deterministas**.
- Revisión manual del componente modificado: nombre accesible desde el texto visible, SVG `aria-hidden`, `role="status"` + `aria-live="polite"` para el mensaje, foco visible heredado de la regla global `:focus-visible`, 38 px en puntero fino y 48 px en `pointer: coarse`, contraste alto (`#094a3e` sobre `#e2f2ee`), y distinción respecto de la descarga de resumen por color, icono, posición y etiqueta.
- Hallazgo **P3** no corregido: el botón usa tres tintes literales (`#9dc9bd`, `#d0ebe4`, `#bfe3da`) en borde y estados hover/active. El archivo ya usa tints literales en otros componentes; cambiarlo solo aquí produciría inconsistencia, y no afecta accesibilidad ni comportamiento. Queda como mejora de tokens.

## TestSprite

**No ejecutado.** No hay MCP ni cuenta configurados en este entorno. Se declara la limitación y se ejecutaron los casos equivalentes localmente: la suite dirigida (`pytest`), las pruebas del formateador vía Node y el probe funcional en Chromium con respuestas predecibles y sin llamadas al proveedor. Eso verifica el flujo, **no equivale** a haber ejecutado TestSprite.

## Decisiones

1. **Exportación en el cliente, no en el servidor.** Se reutiliza el patrón `Blob` + anchor que ya usaba la descarga de resumen. Alternativa descartada: `FileResponse` o un endpoint formateador; ambos agregan superficie y el criterio 2 prohíbe persistencia, mientras que el criterio 3 exige no volver a llamar al proveedor.
2. **El formateador vive en un archivo propio.** Permite ejecutar el código real en Node y obtener RED/GREEN funcional sin un navegador. Se embebe al importar, así que no agrega peticiones ni scripts externos.

## Límites y siguiente paso

- Las notas viven solo en la sesión del navegador: recargar la página las pierde. Es intencional (criterio 2).
- Si el servidor reinicia, los trabajos desaparecen por el `JobStore` en memoria; la exportación ya descargada no depende de él.
- Siguiente paso antes de un despliegue real: fijar los mínimos de `requirements.txt` a versiones sin avisos y revisar la exposición de `/media` si la app deja de escuchar en `127.0.0.1`.
- TestSprite queda pendiente para un entorno aislado con cuenta.

## Demo de 5 minutos

1. **Éxito:** arrancar el servidor, procesar un clip sintético, hacer dos preguntas (una con cita y una sin cita), pulsar «Descargar notas de preguntas (.md)», abrir el archivo y mostrar el orden, las marcas `MM:SS` y el marcador `Sin citas en el video.`
2. **Error:** en una sesión sin preguntas, pulsar el botón: no se descarga nada y aparece el mensaje exacto.
3. **Decisión defendible:** la exportación es puramente cliente porque el criterio prohíbe persistencia; un endpoint habría agregado superficie y habría fallado cuando el trabajo en memoria ya no existe.

## Reproducir desde un checkout limpio

```bash
git clone https://github.com/AndyFabrizioCalaguaMedina/Video-Summarizer-Proyect.git
cd Video-Summarizer-Proyect
git fetch origin
git checkout 945a2ad
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
.venv/Scripts/python.exe -m pytest -q          # 150 esperadas en la base
git checkout 8177993
.venv/Scripts/python.exe -m pytest -q          # 159 esperadas
```

Sin Node instalado, las pruebas del formateador se omiten con una razón explícita; el resto de la suite corre igual.
