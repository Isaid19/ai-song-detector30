# AI Music Detector

Detector heurístico y difuso de canciones generadas por IA. Analiza un archivo de audio y devuelve un JSON con un puntaje de **0 (humano) a 100 (generado por IA)**.

El sistema combina cuatro capas de evidencia:

1. **ShazamIO**: verifica si la canción existe en el catálogo de Shazam y obtiene título, artista, álbum, año y género. El reconocimiento **reduce** el puntaje de IA.
2. **Metadatos forenses** con **Mutagen** y **pyexiftool**: busca firmas de herramientas generativas (Suno, Udio, Mureka, Riffusion, ElevenLabs Music, etc.). Una firma explícita **aumenta** fuertemente el puntaje.
3. **Features acústicas** con **librosa** y **pyAudioAnalysis**: ZCR, centroide/bandwidth/contrast/rolloff/flux espectral, MFCC, RMSE, flatness y entropías. Se calcula un `acoustic_ai_likelihood`.
4. **Espectrograma forense** con **librosa + scipy.signal**: corte de altas frecuencias, falta de transiciones, picos anómalos, cortes abruptos, armónicos uniformes, formantes, bucles, fase/smearing y colas limpias.
5. **Fakeprint de vocoder** con **ONNX**: detecta los picos espectrales periódicos que dejan las capas de deconvolución de los vocoders neuronales. Modelo entrenado para **Suno ≤ 5** y **Udio ≤ 1.5**; se usa como test de una cola (probabilidad alta ⇒ artefactos; probabilidad baja ⇒ *sin evidencia*, no "humano").
6. **Letras** (si están disponibles): naturalidad, originalidad temática, coherencia emocional, repetición, especificidad narrativa y variación estructural.
7. **Lógica difusa Mamdani** + fusión de evidencia para producir el puntaje final.

> Importante: esto es una herramienta de apoyo probabilístico, no una prueba pericial definitiva. Ninguna señal aislada demuestra que una canción sea IA. La calibración está pensada para ser conservadora y explicable.

---

## Requisitos

- Python 3.10 o 3.11 (recomendado 3.11)
- `ffmpeg` (decodificación de formatos)
- `libsndfile` (soundfile/librosa)
- `exiftool` (opcional pero recomendado para metadatos)
- Conexión a Internet para ShazamIO y LRCLIB (opcional; se puede desactivar)

En Debian/Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libsndfile1 libimage-exiftool-perl
```

En Windows, instala `ffmpeg` y `exiftool` y agrégalos al `PATH`. El sistema funciona sin ellos, pero pierde capacidad de decodificación/metadatos.

---

## Instalación local

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Copia la configuración:

```bash
cp .env.example .env
```

### Ejecutar la API

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Documentación interactiva: <http://127.0.0.1:8000/docs>
- Healthcheck: <http://127.0.0.1:8000/health>

### Ejecutar por CLI

```bash
python cli.py cancion.mp3
python cli.py cancion.mp3 --lyrics letra.txt --output resultado.json
python cli.py cancion.mp3 --no-shazam --no-exiftool --no-remote-lyrics
python cli.py cancion.mp3 --lyrics-text "Primera línea\nSegunda línea"
python cli.py cancion.mp3 --api-url http://localhost:8000
python cli.py --serve --host 0.0.0.0 --port 8000
```

El CLI imprime el JSON en `stdout` o lo guarda con `--output`.

---

## API REST

### Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/` | Información de la API |
| `GET` | `/health` | Estado y dependencias |
| `POST` | `/analyze` | Subida multipart de un audio |
| `POST` | `/analyze/path` | Análisis de una ruta local (requiere `AI_DETECTOR_ALLOW_LOCAL_PATHS=true`) |
| `POST` | `/analyze/base64` | Audio en base64 (útil para apps móviles) |

### `POST /analyze` (multipart)

Campos:

- `file`: archivo de audio (obligatorio).
- `lyrics`: letra opcional como texto.
- `skip_shazam`: `true/false` (por defecto `false`).
- `use_exiftool`: `true/false` (por defecto `true`).
- `remote_lyrics`: `true/false` (buscar en LRCLIB).
- `language`: `es`/`en` para forzar el idioma de la letra.

Ejemplo con `curl`:

```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@cancion.mp3" \
  -F "skip_shazam=false" \
  -F "use_exiftool=true" \
  -F "remote_lyrics=true"
```

Ejemplo con Python:

```python
import httpx

with open("cancion.mp3", "rb") as f:
    response = httpx.post(
        "http://localhost:8000/analyze",
        files={"file": ("cancion.mp3", f, "audio/mpeg")},
        data={"skip_shazam": "false", "remote_lyrics": "true"},
        timeout=180,
    )
response.raise_for_status()
result = response.json()
print(result["ai_score"], result["classification"])
print(result["decision_reasoning"])
```

Ejemplo para React Native / Expo:

```javascript
const form = new FormData();
form.append("file", {
  uri: fileUri,
  name: "cancion.mp3",
  type: "audio/mpeg",
});
form.append("skip_shazam", "false");
form.append("remote_lyrics", "true");

const response = await fetch("http://10.0.2.2:8000/analyze", {
  method: "POST",
  body: form,
  // No agregues Content-Type manualmente: fetch pone el boundary.
});
const result = await response.json();
```

> En el emulador Android usa `10.0.2.2` para llegar al host. En iOS Simulator usa `localhost`. En un dispositivo físico usa la IP LAN de tu computadora. CORS ya está habilitado.

### `POST /analyze/path`

```bash
curl -X POST http://localhost:8000/analyze/path \
  -H "Content-Type: application/json" \
  -d '{"path":"/music/cancion.mp3","skip_shazam":false}'
```

Por seguridad viene deshabilitado. Actívalo sólo en local:

```env
AI_DETECTOR_ALLOW_LOCAL_PATHS=true
AI_DETECTOR_ALLOWED_LOCAL_ROOTS=/music,/data
```

### `POST /analyze/base64`

```json
{
  "filename": "cancion.mp3",
  "data_base64": "SUQzBAAAAAA...",
  "skip_shazam": false,
  "lyrics": "letra opcional"
}
```

---

## Capa fakeprint (artefactos de vocoder)

Los decodificadores neuronales usan capas de deconvolución que dejan **picos
espectrales periódicos** en la banda 1–8 kHz. Es un artefacto de arquitectura,
no de datos, y por eso sirve como firma.

- Modelo: `lofcz/ai-music-detector` (regresión logística sobre 3585 features).
- Pesos en `models/fakeprint/` (ver su `README.md` para descargarlos).
- Backend: `onnxruntime` (preferido) o `safetensors` + numpy.
- Dominio: **Suno ≤ 5** y **Udio ≤ 1.5**.

**Cómo interpretarlo.** Es un test de una cola:

| `ai_probability` | Lectura correcta |
|---|---|
| ≥ 0.5 | Artefactos de vocoder compatibles con el dominio entrenado |
| 0.15 – 0.5 | Indicios débiles, no concluyente |
| < 0.15 | **Sin evidencia**; no demuestra que sea humano |

El bloque `diagnostics` (contenido de banda, número de picos, autocorrelación)
explica el resultado y detecta casos no fiables (p. ej. banda cortada por el
códec). Si falta el modelo o el audio dura menos de 10 s, la capa devuelve
`available: false` y **no** aporta evidencia.

> **Licencia:** los pesos declaran MIT, pero el método (Afchar et al., ISMIR
> 2025) es **CC BY-NC 4.0** y tiene patentes solicitadas. No apto para uso
> comercial sin licencia.

Variables de entorno: `AI_DETECTOR_FAKEPRINT_ENABLED`,
`AI_DETECTOR_FAKEPRINT_MODEL_DIR`, `AI_DETECTOR_FAKEPRINT_MIN_SECONDS`,
`AI_DETECTOR_FAKEPRINT_MAX_SECONDS`, `AI_DETECTOR_FAKEPRINT_TEMPERATURE`,
`AI_DETECTOR_FAKEPRINT_THRESHOLD`.

---

## JSON de respuesta

El resultado incluye el esquema solicitado. Ejemplo abreviado:

```json
{
  "audio_file": "cancion.mp3",
  "scale": {
    "0": "Humano",
    "100": "Generado por IA"
  },
  "ai_score": 90,
  "ai_score_exact": 90.0,
  "ai_score_bar": "██████████████████░░ 90/100",
  "classification": "Generado por IA (alta confianza)",
  "classification_level": "ai",
  "decision_layer": "metadata_signature",
  "decision_reasoning": "Metadatos concluyentes: firma de 'Suno' (puntaje metadata 95.0). Shazam reconoció la canción y se restó el descuento atenuado; la firma mantiene el piso de 90. Puntaje final: 90.0/100.",
  "shazam_analysis": {
    "skipped": false,
    "recognized": true,
    "is_conclusive": true,
    "reasoning": "Shazam reconoció la canción...",
    "title": "Canción",
    "artist": "Artista",
    "album": "Álbum",
    "year": "2023",
    "score_discount": 48.0
  },
  "metadata_analysis": {
    "title": "Canción",
    "artist": "Artista",
    "album": "Álbum",
    "year": "2023",
    "genre": "Pop",
    "comment": "Generated with SUNO AI",
    "encoder": "Lavf58.76.100",
    "ai_tool_detected": "Suno",
    "generic_ai_hint": false,
    "matched_field": "comment",
    "matched_value": "Generated with SUNO AI",
    "is_conclusive": true,
    "metadata_ai_score": 95.0,
    "reasoning": "..."
  },
  "acoustic_and_lyrics_analysis": {
    "acoustic_features": {
      "duration_analyzed_seconds": 180.0,
      "sample_rate": 22050,
      "zcr": {
        "mean": 0.0894,
        "std": 0.0055,
        "min": 0.0420,
        "max": 0.1084,
        "coefficient_of_variation": 0.0620,
        "ai_flatness_score": 70.0
      },
      "spectral_centroid": {},
      "spectral_bandwidth": {},
      "spectral_contrast": {},
      "spectral_rolloff": {},
      "spectral_flux": {},
      "mfcc": {
        "mean_of_means": -6.4988,
        "mean_of_stds": 4.4850,
        "overall_std": 30.1731,
        "ai_variability_score": 60.0,
        "ai_flatness_score": 60.0
      },
      "rmse": {},
      "spectral_flatness": {},
      "pitch": {},
      "acoustic_ai_likelihood": 66.87,
      "pyAudioAnalysis": {}
    },
    "lyrics_analysis": {
      "available": true,
      "word_count": 31,
      "line_count": 4,
      "naturalness_ai_score": 48.08,
      "thematic_originality_ai_score": 48.98,
      "emotional_coherence_ai_score": 39.41,
      "repetition_patterns_ai_score": 30.0,
      "narrative_specificity_ai_score": 50.81,
      "structural_variation_ai_score": 55.0,
      "lyrics_ai_likelihood": 44.81,
      "source": "provided"
    },
    "spectrogram_forensics": {
      "available": true,
      "score": 45.74,
      "findings": []
    },
    "fuzzy_inference": {
      "method": "Mamdani (trimf/trapmf, mínimo-máximo, centroide) + fusión ponderada de evidencia",
      "content_ai_score": 60.65,
      "inputs_used": {
        "acoustic_ai_likelihood": 66.87,
        "lyrics_ai_likelihood": 44.81,
        "forensic_ai_likelihood": 45.74
      }
    }
  },
  "Zero Crossing Rate": {
    "mean": 0.0894,
    "ai_flatness_score": 70.0,
    "bar": "██████████████░░░░░░ 70/100"
  },
  "Spectral Centroid": {},
  "Spectral Bandwidth": {},
  "Spectral Contrast": {},
  "Spectral Rolloff": {},
  "Spectral Flux": {},
  "MFCCs": {},
  "RMSE": {},
  "Spectral Flatness": {},
  "Fundamental Frequency": {},
  "score_breakdown": {
    "content_fuzzy_score": 60.65,
    "metadata_score": 95.0,
    "shazam_recognized": true,
    "shazam_discount": 48.0,
    "metadata_conclusive": true,
    "metadata_hint": false,
    "final_before_rounding": 90.0
  },
  "analysis_metadata": {
    "app": "AI Music Detector",
    "version": "1.0.0",
    "timestamp_utc": "2026-11-09T18:25:55.039372+00:00",
    "elapsed_seconds": 12.4,
    "duration_analyzed_seconds": 180.0,
    "sample_rate": 22050,
    "shazam_enabled": true,
    "exiftool_enabled": true,
    "lyrics_source": "provided",
    "warnings": []
  }
}
```

### Interpretación del puntaje

| Rango | `classification` |
|---|---|
| 0–19 | Humano / probablemente humano |
| 20–39 | Mayormente humano con señales menores de IA |
| 40–59 | Ambiguo / señales mixtas |
| 60–79 | Probablemente generado por IA |
| 80–100 | Generado por IA (alta confianza) |

`decision_layer` indica qué capa dominó la decisión:

- `metadata_signature`: firma explícita de una herramienta de IA.
- `shazam_recognition`: canción reconocida por Shazam sin firma de IA.
- `hybrid_metadata_shazam`: indicios de IA + reconocimiento.
- `metadata_hint`: texto genérico de IA sin herramienta concreta.
- `content_fuzzy_inference`: análisis acústico/letra/espectrograma.
- `insufficient_evidence`: no hubo evidencia suficiente.

---

## Metodología y calibración

### ShazamIO

- Si reconoce título y artista, aplica un descuento de 34–50 puntos.
- Si hay coincidencia parcial, el descuento es menor.
- Si no reconoce, **no** se penaliza: puede ser un demo, una mezcla privada o material no indexado.
- Si hay una firma explícita de IA en metadatos, el descuento de Shazam se reduce al 20 % y el puntaje final mantiene un piso de 90. Una canción generada por IA también puede estar distribuida en plataformas.

### Metadatos

Se escanean título, artista, álbum, año, género, comentario, encoder, tags crudos, nombre de archivo y letra embebida. El catálogo incluye, entre otras:

`SUNO`, `SONDO`, `Gemini`, `Mureka`, `Riffusion`, `MiniMax`, `AIVA`, `Mubert`, `Soundful`, `Soundraw`, `LANDR`, `Beatoven`, `Moises`, `Udio`, `MusicGPT`, `ElevenLabs`, `MusicCreator`, `AISong`, `AIsongMarker`, `Vidnoz`, `Music Muse`, `Song.do`, `Loudly`, `Musicfui`, `AIMusicGen`, `MusicGen`, `AiSongGenerator`, `Amper Music`, `Canva`, `AiMakesong`, `Lyria`, `Adobe`, `Treblo`, etc.

Las firmas **débiles** (`Adobe`, `Canva`, `Moises`, `LANDR`) no se consideran concluyentes por sí solas: también son herramientas de edición, masterización o separación de stems usadas en música humana. `Adobe Audition` y `Adobe Premiere` se excluyen explícitamente.

### Features acústicas

Cada feature calcula media, desviación, mínimo, máximo y coeficiente de variación. El `ai_flatness_score` combina:

- baja variabilidad temporal (CV artificialmente bajo),
- valores medios fuera de rangos típicos.

La idea es detectar audio “promediado” o demasiado estable. `pyAudioAnalysis` aporta una segunda opinión con entropía espectral, entropía de energía y flux; si no está disponible, el sistema continúa sólo con librosa.

### Espectrograma

Se calcula un STFT a 44.1 kHz (hasta 120 s) y se evalúan nueve comprobaciones con pesos:

| Comprobación | Peso |
|---|---:|
| Corte de altas frecuencias | 0.10 |
| Falta de transiciones | 0.12 |
| Picos anómalos | 0.10 |
| Cortes abruptos en bandas | 0.10 |
| Armónicos uniformes | 0.12 |
| Formantes poco naturales | 0.10 |
| Bandas repetidas | 0.10 |
| Desfase / smearing | 0.12 |
| Colas demasiado limpias | 0.08 |

Cada comprobación devuelve `score`, `detected`, `severity`, `details` y una nota de limitación. Un MP3 de baja tasa puede cortar altas frecuencias; la música electrónica humana puede tener bucles exactos; la reverberación reduce la coherencia de fase. Por eso el resultado es una señal, no una prueba.

### Letras

Fuentes, en orden:

1. texto enviado por el cliente,
2. tag embebido (`USLT`, `©lyr`, etc.),
3. archivo sidecar `.lrc`/`.txt` junto al audio,
4. sección de letra de Shazam,
5. LRCLIB (si `AI_DETECTOR_LYRICS_REMOTE_LOOKUP=true`).

Las métricas son heurísticas y bilingües (español/inglés): densidad de clichés, vocabulario típico de IA, diversidad léxica, concentración temática, valencia emocional por línea, repetición de n-gramas, especificidad (números, nombres propios, lugares, tiempo, sentidos, sustantivos concretos) y variación estructural/rima.

### Lógica difusa

Se usan conjuntos `low`, `medium`, `high` para acústica/letra/espectrograma y conjuntos de salida `human`, `likely_human`, `uncertain`, `likely_ai`, `ai`. Las reglas se evalúan con mínimo (AND), se agregan con máximo y se defuzzifica por centroide. Luego se mezcla con un promedio ponderado de evidencia (70 % difuso / 30 % ponderado) para estabilizar cuando falta alguna fuente.

---

## Docker

```bash
docker build -t ai-music-detector .
docker run --rm -p 8000:8000 --env-file .env ai-music-detector
```

Con Compose:

```bash
cp .env.example .env
mkdir -p music
docker compose up --build
```

La API queda en <http://localhost:8000>. El contenedor incluye `ffmpeg`, `libsndfile`, `exiftool`, `curl`, `libgomp1` y ejecuta como usuario no root.

Para análisis por ruta local dentro de Docker:

```yaml
environment:
  AI_DETECTOR_ALLOW_LOCAL_PATHS: "true"
  AI_DETECTOR_ALLOWED_LOCAL_ROOTS: "/music"
volumes:
  - ./music:/music:ro
```

Para producción en la nube se recomienda dejar `ALLOW_LOCAL_PATHS=false` y usar `POST /analyze` con subida de archivo. Coloca la API detrás de un proxy con HTTPS, límites de tamaño y autenticación si será pública.

---

## Variables de entorno

Todas usan el prefijo `AI_DETECTOR_`.

| Variable | Default | Descripción |
|---|---|---|
| `MAX_UPLOAD_MB` | `80` | Tamaño máximo de subida |
| `CORS_ORIGINS` | `*` | Orígenes permitidos, separados por coma |
| `ALLOW_LOCAL_PATHS` | `false` | Habilita `/analyze/path` |
| `ALLOWED_LOCAL_ROOTS` | vacío | Directorios permitidos para rutas locales |
| `TEMP_DIR` | temp del sistema | Directorio de temporales |
| `ANALYSIS_SAMPLE_RATE` | `22050` | Sample rate para features |
| `FORENSIC_SAMPLE_RATE` | `44100` | Sample rate para espectrograma |
| `MAX_ANALYSIS_SECONDS` | `180` | Duración máxima de features |
| `MAX_FORENSIC_SECONDS` | `120` | Duración máxima del espectrograma |
| `PYAUDIOANALYSIS_ENABLED` | `true` | Activa pyAudioAnalysis |
| `PYAUDIOANALYSIS_MAX_SECONDS` | `60` | Límite para pyAudioAnalysis |
| `EXIFTOOL_ENABLED` | `true` | Activa pyexiftool |
| `SHAZAM_ENABLED` | `true` | Activa ShazamIO |
| `SHAZAM_TIMEOUT` | `25` | Timeout de ShazamIO (s) |
| `LYRICS_REMOTE_LOOKUP` | `true` | Buscar letras en LRCLIB |
| `LYRICS_TIMEOUT` | `10` | Timeout de LRCLIB (s) |
| `LOG_LEVEL` | `INFO` | Nivel de logs |

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Los tests cubren:

- detección de firmas y falsos positivos (Adobe Audition),
- lógica difusa (bajo/medio/alto, ausencia de letra),
- heurísticas de letras,
- lectura de tags FLAC con Mutagen,
- pipeline completo con audio sintético,
- API `/health`, `/` y `/analyze`.

---

## Estructura del proyecto

```text
.
├── app/
│   ├── main.py                  # FastAPI
│   ├── config.py                # Settings por entorno
│   ├── ai_signatures.py         # Catálogo de firmas de IA
│   ├── analysis/
│   │   ├── pipeline.py          # Orquestador y fusión final
│   │   ├── shazam_analysis.py   # ShazamIO
│   │   ├── metadata.py          # Mutagen + pyexiftool
│   │   ├── acoustic.py          # librosa + pyAudioAnalysis
│   │   ├── spectral_forensics.py# Espectrograma y artefactos
│   │   ├── lyrics.py            # LRCLIB + heurísticas lingüísticas
│   │   └── fuzzy.py             # Mamdani
│   └── utils.py
├── cli.py
├── tests/
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## Limitaciones y uso responsable

- **No es una prueba definitiva.** Es un sistema de señales heurísticas; puede producir falsos positivos y falsos negativos.
- Una canción humana puede tener metadatos que digan “AI” por promoción, o usar herramientas de mastering/separación como LANDR/Moises.
- Una canción IA puede no tener ninguna firma en metadatos y estar distribuida en Shazam.
- Los códecs con pérdida, la música electrónica, el ambient y los loops pueden parecer “demasiado uniformes”.
- La letra puede no estar disponible o ser una traducción/adaptación.
- Los resultados deben revisarse con contexto (fuente, contrato, declaración del artista, análisis pericial formal).
- No subas audio privado a servicios de terceros sin autorización. ShazamIO y LRCLIB son consultas externas; puedes desactivarlas con `AI_DETECTOR_SHAZAM_ENABLED=false` y `AI_DETECTOR_LYRICS_REMOTE_LOOKUP=false`.

## Licencia

Uso libre para investigación y prototipado. Verifica las licencias de ShazamIO, librosa, pyAudioAnalysis, Mutagen, ExifTool y las APIs de letras antes de un despliegue comercial.
