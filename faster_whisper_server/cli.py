"""Command-line entry point for the server."""

from __future__ import annotations

import argparse
import logging
import os
import sys

import uvicorn

from .api import app
from .config import load_config
from .models import (
    classify_model_source,
    configure_batch_size,
    configure_model,
    configure_models_from_config,
    download_model_public,
)


def _configure_logging(level_name: str) -> None:
    server_logger = logging.getLogger("faster-whisper-server")
    level = getattr(logging, level_name.upper(), logging.WARNING)
    server_logger.setLevel(level)
    server_logger.propagate = False
    if not server_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(levelname)s:%(name)s:%(message)s")
        handler.setFormatter(formatter)
        server_logger.addHandler(handler)


def _run_download_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="faster-whisper-server download",
        description="Download a model from Hugging Face before starting the "
        "server, so the first request never blocks on a download.",
    )
    parser.add_argument(
        "model",
        nargs="?",
        help="Model name (e.g. small, large-v3-turbo), Hugging Face repo id "
        "(e.g. Systran/faster-whisper-small), or local path.",
    )
    parser.add_argument(
        "--config",
        "-f",
        help="Download every model referenced by the YAML config.",
    )
    parser.add_argument(
        "--download-root",
        help="Cache directory for the downloaded model files.",
    )
    parser.add_argument(
        "--log-level", default="info", help="Log level (default: info)."
    )
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    targets: list[tuple[str, str]] = []
    if args.config:
        for config in load_config(args.config):
            targets.append((config.name, config.path))
    elif args.model:
        targets.append((args.model, args.model))
    else:
        parser.error("Provide a model name/repo id, or --config.")

    failures = 0
    for name, ref in targets:
        source = classify_model_source(ref)
        if source == "local":
            print(f"[skip] {name}: local path {ref}")
            continue
        if source == "invalid":
            print(
                f"[fail] {name}: '{ref}' is not a known model name and no "
                "such local path exists"
            )
            failures += 1
            continue
        try:
            path = download_model_public(
                ref, download_root=args.download_root, interactive=True
            )
            print(f"[ok] {name} -> {path}")
        except Exception as exc:
            print(f"[fail] {name}: {exc}")
            print(
                "  Tip: in mainland China set HF_ENDPOINT=https://hf-mirror.com "
                "or HTTPS_PROXY, or download from ModelScope (see README)."
            )
            failures += 1
    return 1 if failures else 0


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        raise SystemExit(_run_download_command(sys.argv[2:]))

    parser = argparse.ArgumentParser(description="Run the faster-whisper API server.")
    parser.add_argument("model", nargs="?", help="Model name or path.")
    parser.add_argument(
        "--config",
        "-f",
        help="Path to YAML config for multi-model hosting.",
    )
    parser.add_argument(
        "--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)."
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Bind port (default: 8000)."
    )
    parser.add_argument(
        "--reload", action="store_true", help="Enable auto-reload for dev."
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Number of worker processes."
    )
    parser.add_argument(
        "--log-level",
        default="warning",
        help="Server logger level (default: warning).",
    )
    parser.add_argument(
        "--timeout-keep-alive",
        type=int,
        default=5,
        help="Keep-alive timeout in seconds.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for inference (default: 1).",
    )
    parser.add_argument(
        "--no-pre-download",
        action="store_true",
        help="Disable background pre-download of uncached models at startup.",
    )
    args = parser.parse_args()

    _configure_logging(args.log_level)

    if args.no_pre_download:
        os.environ["FWS_PRE_DOWNLOAD"] = "0"

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    if args.config and args.model:
        parser.error("Do not pass a model when --config is provided.")
    if not args.config and not args.model:
        parser.error("A model is required unless --config is provided.")
    if args.config and args.batch_size != 1:
        parser.error(
            "--batch-size is not supported with --config; "
            "set batch_size in the YAML config instead."
        )

    if args.config:
        os.environ["FWS_CONFIG_PATH"] = args.config
        configure_models_from_config(args.config)
    else:
        os.environ["FWS_BATCH_SIZE"] = str(args.batch_size)
        configure_batch_size(args.batch_size)
        os.environ["FWS_MODEL_NAME"] = args.model
        configure_model(args.model)

    app_target = (
        "faster_whisper_server.api:app" if args.reload or args.workers > 1 else app
    )
    uvicorn.run(
        app_target,
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers,
        timeout_keep_alive=args.timeout_keep_alive,
    )
