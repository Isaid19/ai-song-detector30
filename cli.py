#!/usr/bin/env python
"""CLI del detector de música IA.

Uso local:
    python cli.py cancion.mp3
    python cli.py cancion.mp3 --lyrics letra.txt --output resultado.json
    python cli.py cancion.mp3 --no-shazam

Usar una API remota:
    python cli.py cancion.mp3 --api-url http://localhost:8000

Levantar el servidor:
    python cli.py --serve --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from app.analysis.pipeline import AnalysisError, AnalysisOptions, analyze_file
from app.config import settings as default_settings


def _read_lyrics_file(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    file_path = Path(path).expanduser()
    if not file_path.exists():
        raise SystemExit(f"No existe el archivo de letra: {file_path}")
    try:
        return file_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return file_path.read_text(encoding="latin-1", errors="ignore")


def _configure_console() -> None:
    """Evita UnicodeEncodeError en consolas Windows con code pages reducidas."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not reconfigure:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def _write_output(payload: Dict[str, Any], output: Optional[str], compact: bool) -> None:
    text = json.dumps(
        payload,
        ensure_ascii=False,
        indent=None if compact else 2,
        separators=(",", ":") if compact else None,
    )
    if output:
        Path(output).expanduser().write_text(text + "\n", encoding="utf-8")
        print(f"Resultado guardado en: {output}", file=sys.stderr)
    else:
        print(text)


def _analyze_remote(
    path: Path,
    *,
    api_url: str,
    lyrics: Optional[str],
    skip_shazam: bool,
    use_exiftool: bool,
    remote_lyrics: Optional[bool],
    language: Optional[str],
    timeout: float,
) -> Dict[str, Any]:
    try:
        import httpx
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"httpx es necesario para el modo remoto: {exc}") from exc

    data: Dict[str, str] = {
        "skip_shazam": "true" if skip_shazam else "false",
        "use_exiftool": "true" if use_exiftool else "false",
    }
    if lyrics:
        data["lyrics"] = lyrics
    if remote_lyrics is not None:
        data["remote_lyrics"] = "true" if remote_lyrics else "false"
    if language:
        data["language"] = language

    url = api_url.rstrip("/") + "/analyze"
    try:
        with path.open("rb") as handle:
            response = httpx.post(
                url,
                files={"file": (path.name, handle, "application/octet-stream")},
                data=data,
                timeout=timeout,
            )
    except Exception as exc:
        raise SystemExit(f"No se pudo conectar con la API ({url}): {exc}") from exc

    if response.status_code >= 400:
        raise SystemExit(f"La API respondió {response.status_code}: {response.text}")
    try:
        return response.json()
    except Exception as exc:
        raise SystemExit(f"La API no devolvió JSON válido: {exc}") from exc


async def _analyze_local(
    path: Path,
    *,
    lyrics: Optional[str],
    skip_shazam: bool,
    use_exiftool: bool,
    remote_lyrics: Optional[bool],
    language: Optional[str],
) -> Dict[str, Any]:
    options = AnalysisOptions(
        skip_shazam=skip_shazam,
        use_exiftool=use_exiftool,
        remote_lyrics=remote_lyrics,
        lyrics_language=language,
    )
    return await analyze_file(
        path,
        display_name=path.name,
        lyrics=lyrics,
        options=options,
        settings=default_settings,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detector heurístico/difuso de música generada por IA.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("audio", nargs="?", help="Ruta del archivo de audio a analizar.")
    parser.add_argument("--lyrics", help="Archivo de texto/.lrc con la letra.")
    parser.add_argument("--lyrics-text", help="Letra pasada directamente como texto.")
    parser.add_argument("--no-shazam", "--skip-shazam", dest="skip_shazam", action="store_true", help="Omitir ShazamIO.")
    parser.add_argument("--no-exiftool", dest="no_exiftool", action="store_true", help="Omitir pyexiftool.")
    parser.add_argument(
        "--no-remote-lyrics",
        dest="no_remote_lyrics",
        action="store_true",
        help="No buscar letras en LRCLIB.",
    )
    parser.add_argument("--language", help="Forzar idioma de la letra (es/en).")
    parser.add_argument("--output", "-o", help="Guardar el JSON en este archivo.")
    parser.add_argument("--compact", action="store_true", help="JSON compacto (sin indentación).")
    parser.add_argument("--api-url", help="Analizar subiendo el archivo a esta API (p. ej. http://localhost:8000).")
    parser.add_argument("--timeout", type=float, default=180.0, help="Timeout del modo remoto en segundos.")
    parser.add_argument("--serve", action="store_true", help="Levantar el servidor REST con uvicorn.")
    parser.add_argument("--host", default="127.0.0.1", help="Host para --serve.")
    parser.add_argument("--port", type=int, default=8000, help="Puerto para --serve.")
    parser.add_argument("--reload", action="store_true", help="Recarga automática para --serve (desarrollo).")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    _configure_console()
    args = build_parser().parse_args(argv)

    if args.serve:
        try:
            import uvicorn
        except Exception as exc:  # pragma: no cover
            print(f"uvicorn no está instalado: {exc}", file=sys.stderr)
            return 2
        uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)
        return 0

    if not args.audio:
        print("Falta el archivo de audio (o usa --serve).", file=sys.stderr)
        build_parser().print_help(sys.stderr)
        return 2

    path = Path(args.audio).expanduser()
    if not path.exists() or not path.is_file():
        print(f"No existe el archivo: {path}", file=sys.stderr)
        return 2

    try:
        lyrics = args.lyrics_text
        if not lyrics:
            lyrics = _read_lyrics_file(args.lyrics)

        remote_lyrics: Optional[bool] = False if args.no_remote_lyrics else None
        if args.api_url:
            payload = _analyze_remote(
                path,
                api_url=args.api_url,
                lyrics=lyrics,
                skip_shazam=args.skip_shazam,
                use_exiftool=not args.no_exiftool,
                remote_lyrics=remote_lyrics,
                language=args.language,
                timeout=args.timeout,
            )
        else:
            payload = asyncio.run(
                _analyze_local(
                    path,
                    lyrics=lyrics,
                    skip_shazam=args.skip_shazam,
                    use_exiftool=not args.no_exiftool,
                    remote_lyrics=remote_lyrics,
                    language=args.language,
                )
            )
    except AnalysisError as exc:
        print(f"Error de análisis: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Cancelado.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error inesperado: {exc}", file=sys.stderr)
        return 1

    _write_output(payload, args.output, args.compact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
