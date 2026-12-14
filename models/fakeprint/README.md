# Modelo fakeprint

Artefactos de deconvolución de vocoders neuronales (picos espectrales
periódicos) usados como evidencia de generación por IA.

## Ficheros

| Fichero | Origen |
|---|---|
| `ai_music_detector.onnx` | `lofcz/ai-music-detector` (Hugging Face) |
| `model.safetensors` | `lofcz/ai-music-detector` |
| `config.json` | `lofcz/ai-music-detector` |
| `preprocessing_config.json` | `lofcz/ai-music-detector` |

Descarga:

```bash
BASE=https://huggingface.co/lofcz/ai-music-detector/resolve/main
for f in ai_music_detector.onnx model.safetensors config.json preprocessing_config.json; do
  curl -L "$BASE/$f" -o "models/fakeprint/$f"
done
```

## Modelo

- Tipo: regresión logística sobre 3585 features (fakeprint).
- Entrada: espectro medio en dB, banda 1–8 kHz, top-hat con ventana de 10 bins,
  recorte en `[-45, +5]` dB y normalización por el máximo.
- Salida: probabilidad de IA en `[0, 1]`.
- Dominio de entrenamiento: **Suno ≤ 5** y **Udio ≤ 1.5**.
- Backend preferido: `onnxruntime`; alternativa numpy + `safetensors`.

Si los ficheros no están presentes, `app.analysis.fakeprint` devuelve
`available: false` con `mode: "no_model"` y **no** aporta evidencia de IA. El
resto del análisis sigue funcionando.

## Licencias (leer antes de usar comercialmente)

- Los **pesos** publicados por `lofcz` declaran licencia **MIT**.
- El **método** (Afchar et al., *A Fourier Explanation of AI-music Artifacts*,
  ISMIR 2025, `arxiv.org/abs/2506.19108`) se publica bajo **CC BY-NC 4.0** y
  tiene **patentes solicitadas** por Deezer. No es apto para uso comercial sin
  licencia, aunque los pesos sean MIT.

## Uso responsable

- `p` alto ⇒ artefactos de vocoder compatibles con el dominio entrenado.
- `p` bajo ⇒ **no hay evidencia**, no significa "humano": puede tratarse de un
  generador fuera del dominio.
- MP3/AAC de baja tasa, remaster o separación de stems pueden degradar la
  señal.
