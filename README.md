# Video Summarizer

**Resume clases, charlas y videos largos (incluso de más de 1 hora), reproduce el video en pantalla dividida y haz preguntas con citas exactas.**

Funciona localmente con FastAPI y Python —sin frameworks de frontend, sin paso de compilación y sin depender de servicios externos para la interfaz— soportando archivos de video locales y enlaces compatibles con `yt-dlp` (YouTube, Vimeo, X/Twitter y más).

---

## Inicio rápido (en 4 pasos)

### Requisitos previos

- **Python 3.11+**
- **FFmpeg / FFprobe** instalado en `PATH` *(en Windows también se detecta automáticamente si lo instalaste con `winget install Gyan.FFmpeg`)*
- Una clave de API de **Google Gemini** (`GEMINI_API_KEY`, gratuita o de pago en [Google AI Studio](https://aistudio.google.com/))

### Instalación y ejecución

```powershell
# 1. Crear y activar el entorno virtual
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Configurar tus variables de entorno
copy .env.example .env
# Abre .env y completa GEMINI_API_KEY=...

# 3. Iniciar la aplicación web local
.\.venv\Scripts\python.exe -m src.web.app
```

Abre **[http://127.0.0.1:8000](http://127.0.0.1:8000)** en tu navegador.

---

## Cómo funciona la interfaz web

1. **Carga tu video:** pega un enlace (YouTube, Vimeo, X/Twitter o ruta local) o sube/arrastra un archivo `.mp4`, `.mkv`, `.webm` o `.mov`.
2. **Elige el estilo de análisis y formato:** reporte legible en **Markdown** o datos estructurados en **JSON**.
3. **Estudia en pantalla dividida:**
   - **Izquierda (reproductor fijo):** reproduce tu video al instante con controles `-10s`/`+10s`, velocidad (`0.75x` a `2x`), botón **«Preguntar sobre este minuto»** y barra de **Momentos clave del video**.
   - **Derecha (resumen y preguntas):** lee el resumen estructurado (resumen ejecutivo, marcas de tiempo y 3 conclusiones), descarga el resultado y haz preguntas en cualquier momento desde la barra inferior.
4. **Salta al instante exacto:** haz clic en cualquier marca `MM:SS` del resumen, de los momentos clave o de las citas de Q&A para llevar el reproductor a ese segundo.

---

## Modos de análisis

| Modo | Qué analiza | Velocidad y costo | Cuándo conviene usarlo |
| --- | --- | --- | --- |
| **Solo audio** (`transcript`, por defecto) | Extrae el audio, lo transcribe con Gemini (o `faster-whisper` local) y resume el texto | Más rápido y económico | Clases grabadas, podcasts, charlas y videos de 1+ hora |
| **Video y audio** (`multimodal`) | Sube segmentos de video a Gemini para ver diapositivas, código en pantalla y audio | Más lento y consume más tokens | Presentaciones muy visuales, demos o pizarras |

### Preguntas sobre el video (Q&A)

- **Respuestas basadas en evidencia real:** responde leyendo la transcripción completa (en el mismo idioma en que preguntas, incluso si el video está en otro idioma) e incluye citas textuales con marca `MM:SS`.
- **Dos comportamientos según tu pregunta:**
  - *Datos, fechas o citas:* responde de forma estrictamente literal. Si no está en el video, lo indica explícitamente sin inventar.
  - *Comparaciones, opiniones o recomendaciones:* primero expone la evidencia citada y añade una sección etiquetada **`Inferencia:`** separada de las citas textuales.

### Videos largos y tolerancia a fallos

- **Fragmentación automática:** divide audios largos en bloques de 10 minutos (`TRANSCRIBE_CHUNK_SECONDS=600`) y videos multimodales en segmentos de 30 minutos (`MULTIMODAL_SEGMENT_SECONDS=1800`) para evitar cortes por límite de salida.
- **Reintentos ante `503`/`429`:** reintenta automáticamente errores transitorios de Gemini con backoff exponencial (`5s`, `15s`, `30s`).
- **Caché inteligente en disco:** guarda cada bloque completado (si un video largo falla a mitad de camino, al reintentar retoma donde quedó) y cachea la transcripción final por hash de contenido para no volver a transcribir el mismo video.

---

## Uso por línea de comandos (CLI)

Si prefieres automatizar resúmenes sin abrir el navegador:

```powershell
# Resumen en Markdown por consola (modo solo audio por defecto)
.\.venv\Scripts\python.exe -m src.cli.main video.mp4

# Resumen multimodal en JSON desde YouTube
.\.venv\Scripts\python.exe -m src.cli.main "https://youtu.be/VIDEO_ID" --mode multimodal --format json

# Guardar el resumen en un archivo
.\.venv\Scripts\python.exe -m src.cli.main video.mp4 --output resumen.md
```

| Opción | Valores | Descripción |
| --- | --- | --- |
| `--mode` | `transcript` \| `multimodal` | Modo de análisis (por defecto `transcript`) |
| `--format` | `markdown` \| `json` | Formato de salida (por defecto `markdown`) |
| `--output` | Ruta de archivo | Escribe el resultado en disco en vez de consola |
| `--model` | Nombre de modelo | Sobrescribe `GEMINI_MODEL` |
| `--text-llm` | `gemini` \| `deepseek` | Modelo de texto para resumir la transcripción |
| `--whisper-model` | `base`, `small`, etc. | Tamaño de modelo local (solo con `TRANSCRIBER=whisper`) |
| `--whisper-language` | Código ISO (`es`, `en`) | Idioma explícito para Whisper local |

---

## Configuración (`.env`)

Copia [`.env.example`](.env.example) a `.env`. Solo `GEMINI_API_KEY` es obligatoria para empezar:

| Variable | Por defecto | Para qué sirve |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(requerida)* | Clave de Google Gemini (`GOOGLE_API_KEY` también se acepta) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Modelo de Gemini para transcripción, resumen y preguntas |
| `TRANSCRIBER` | `gemini` | Motor de transcripción: `gemini` (API) o `whisper` (`faster-whisper` local) |
| `TEXT_LLM_PROVIDER` | `gemini` | LLM de texto para resumir: `gemini` o `deepseek` (requiere `DEEPSEEK_API_KEY`) |
| `WHISPER_LANGUAGE` | *(auto)* | Idioma fijo (`es`, `en`) solo si usas `TRANSCRIBER=whisper` |
| `FFPROBE_PATH` | `ffprobe` | Ruta manual a `ffprobe` si no está en `PATH` ni en WinGet |
| `TRANSCRIBE_CHUNK_SECONDS` | `600` | Duración en segundos de cada bloque de audio para Gemini |
| `MULTIMODAL_SEGMENT_SECONDS` | `1800` | Duración en segundos de cada segmento en modo multimodal |
| `QA_FULL_CONTEXT_CHARS` | `400000` | Máximo de caracteres enviados completos en una sola consulta Q&A |
| `VIDEO_CACHE_DIR` | `<temp>/video-summarizer-cache` | Carpeta de caché en disco (siempre fuera del repositorio) |

---

## Endpoints de la API local

| Método y ruta | Descripción |
| --- | --- |
| `GET /` | Interfaz web completa de pantalla dividida |
| `GET /api/health` y `GET /health` | Estado del servidor (`{"status": "ok"}`) |
| `POST /api/upload` | Sube un archivo de video por streaming (bloques de 1 MB) |
| `POST /api/jobs` | Inicia un resumen en segundo plano (`source`, `mode`, `output_format`) |
| `GET /api/jobs/{id}` | Consulta progreso, salida cruda (`output`), HTML seguro (`output_html`) y `media_url` |
| `GET /api/jobs/{id}/media` | Reproduce rutas locales de video con soporte HTTP Range (`206 Partial Content`) |
| `POST /api/jobs/{id}/ask` | Responde preguntas sobre un job terminado (`answer`, `citations`, `grounding`, `found`) |

---

## Estructura del proyecto

```text
src/
├── ingestor/     # Validación local con ffprobe y descarga de URLs con yt-dlp
├── providers/    # Estrategias Gemini/Whisper/DeepSeek, chunking, caché, reintentos y Q&A
├── summarizer/   # Pipeline principal, formateadores Markdown/JSON y taxonomía de errores
├── web/          # Servidor FastAPI, interfaz SPA integrada y renderizador Markdown XSS-safe
└── cli/          # Punto de entrada por consola (argparse)
tests/            # Suite automatizada con pytest (150 pruebas aisladas sin red)
```

---

## Pruebas automatizadas

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

---

## Solución rápida de problemas

- **`ffprobe was not found`:** instala FFmpeg (`winget install Gyan.FFmpeg` en Windows) o define `FFPROBE_PATH` en `.env`.
- **Errores `429` o `503` en videos largos:** la app reintenta automáticamente y guarda las partes ya transcritas; si agotaste la cuota gratuita de Gemini, revisa tus límites en Google AI Studio o cambia temporalmente a `TRANSCRIBER=whisper` en `.env`.
- **Texto distorsionado con `TRANSCRIBER=whisper`:** fija el idioma real del video en `WHISPER_LANGUAGE` (por ejemplo `es` o `en`) para evitar que la autodetección confunda el idioma.
