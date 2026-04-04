#!/usr/bin/env python3
import argparse
import io
import logging
import wave
from pathlib import Path
from typing import Any, Dict

from flask import Flask, Response, request
from werkzeug.exceptions import BadRequest, HTTPException, RequestEntityTooLarge

from . import PiperVoice
from .download import ensure_voice_exists, find_voice, get_voices

_LOGGER = logging.getLogger()
DEFAULT_MAX_REQUEST_BYTES = 32 * 1024
DEFAULT_MAX_TEXT_LENGTH = 2_000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0", help="HTTP server host")
    parser.add_argument("--port", type=int, default=5000, help="HTTP server port")
    #
    parser.add_argument("-m", "--model", required=True, help="Path to Onnx model file")
    parser.add_argument("-c", "--config", help="Path to model config file")
    #
    parser.add_argument("-s", "--speaker", type=int, help="Id of speaker (default: 0)")
    parser.add_argument(
        "--length-scale", "--length_scale", type=float, help="Phoneme length"
    )
    parser.add_argument(
        "--noise-scale", "--noise_scale", type=float, help="Generator noise"
    )
    parser.add_argument(
        "--noise-w", "--noise_w", type=float, help="Phoneme width noise"
    )
    #
    parser.add_argument("--cuda", action="store_true", help="Use GPU")
    #
    parser.add_argument(
        "--sentence-silence",
        "--sentence_silence",
        type=float,
        default=0.0,
        help="Seconds of silence after each sentence",
    )
    parser.add_argument(
        "--max-request-bytes",
        type=int,
        default=DEFAULT_MAX_REQUEST_BYTES,
        help="Reject HTTP request bodies larger than this many bytes (default: 32768)",
    )
    parser.add_argument(
        "--max-text-length",
        type=int,
        default=DEFAULT_MAX_TEXT_LENGTH,
        help="Reject text longer than this many characters (default: 2000)",
    )
    #
    parser.add_argument(
        "--data-dir",
        "--data_dir",
        action="append",
        default=[str(Path.cwd())],
        help="Data directory to check for downloaded models (default: current directory)",
    )
    parser.add_argument(
        "--download-dir",
        "--download_dir",
        help="Directory to download voices into (default: first data dir)",
    )
    #
    parser.add_argument(
        "--update-voices",
        action="store_true",
        help="Download latest voices.json during startup",
    )
    #
    parser.add_argument(
        "--debug", action="store_true", help="Print DEBUG messages to console"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    _LOGGER.debug(args)

    if not args.download_dir:
        # Download to first data directory by default
        args.download_dir = args.data_dir[0]

    # Download voice if file doesn't exist
    model_path = Path(args.model)
    if not model_path.exists():
        # Load voice info
        voices_info = get_voices(args.download_dir, update_voices=args.update_voices)

        # Resolve aliases for backwards compatibility with old voice names
        aliases_info: Dict[str, Any] = {}
        for voice_info in voices_info.values():
            for voice_alias in voice_info.get("aliases", []):
                aliases_info[voice_alias] = {"_is_alias": True, **voice_info}

        voices_info.update(aliases_info)
        ensure_voice_exists(args.model, args.data_dir, args.download_dir, voices_info)
        args.model, args.config = find_voice(args.model, args.data_dir)

    # Load voice
    voice = PiperVoice.load(args.model, config_path=args.config, use_cuda=args.cuda)
    synthesize_args = {
        "speaker_id": args.speaker,
        "length_scale": args.length_scale,
        "noise_scale": args.noise_scale,
        "noise_w": args.noise_w,
        "sentence_silence": args.sentence_silence,
    }

    # Create web server
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = max(1, args.max_request_bytes)

    @app.errorhandler(HTTPException)
    def handle_http_error(err: HTTPException):
        return Response(err.description, status=err.code, mimetype="text/plain")

    @app.errorhandler(Exception)
    def handle_unexpected_error(err: Exception):
        _LOGGER.exception("Synthesis request failed: %s", err)
        return Response("Synthesis failed", status=500, mimetype="text/plain")

    @app.route("/", methods=["GET", "POST"])
    def app_synthesize() -> Response:
        if request.method == "POST":
            try:
                text = request.get_data(cache=False, as_text=False).decode(
                    "utf-8", errors="strict"
                )
            except UnicodeDecodeError as err:
                raise BadRequest("Request body must be valid UTF-8 text") from err
        else:
            text = request.args.get("text", "")

        text = text.strip()
        if not text:
            raise BadRequest("No text provided")

        if len(text) > args.max_text_length:
            raise RequestEntityTooLarge(
                f"Text exceeds max length of {args.max_text_length} characters"
            )

        _LOGGER.debug("Synthesizing text: %s", text)
        with io.BytesIO() as wav_io:
            with wave.open(wav_io, "wb") as wav_file:
                voice.synthesize(text, wav_file, **synthesize_args)

            return Response(wav_io.getvalue(), mimetype="audio/wav")

    if args.host not in {"127.0.0.1", "localhost"}:
        _LOGGER.warning(
            "The built-in HTTP server has no authentication; expose it only on trusted networks."
        )

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
