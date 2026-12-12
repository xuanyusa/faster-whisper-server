"""FastAPI application and endpoints."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from faster_whisper.transcribe import BatchedInferencePipeline

from .formats import segments_to_srt, segments_to_vtt
from .models import (
    AudioJsonResponse,
    AudioVerboseJsonResponse,
    ModelList,
    ModelObject,
    WhisperSegment,
    get_transcriber_for_request,
    initialize_from_env,
    list_models,
    model_status,
    start_predownload,
)

_SUPPORTED_RESPONSE_FORMATS = {"json", "text", "verbose_json", "srt", "vtt"}

logger = logging.getLogger("faster-whisper-server")


@asynccontextmanager
async def _lifespan(_: FastAPI):
    initialize_from_env()
    try:
        start_predownload()
    except Exception:  # never block server startup on pre-download bookkeeping
        logger.exception("Pre-download setup failed; continuing without it.")
    yield


def _get_version() -> str:
    """Return the installed package version.

    The version is read from the installed distribution metadata, which is
    generated from ``pyproject.toml`` at build time. This keeps the FastAPI
    application version in sync with the project metadata without needing
    ``pyproject.toml`` to be shipped alongside the package.
    """
    try:
        return version("faster-whisper-server")
    except PackageNotFoundError:
        return "0.0.0"


app = FastAPI(title="faster-whisper-server", version=_get_version(), lifespan=_lifespan)


def _merge_options(base: dict, overrides: dict) -> dict:
    result = dict(base)
    for key, value in overrides.items():
        if value is not None:
            result[key] = value
    return result


def _select_transcriber(model_name: Optional[str], task: str):
    try:
        return get_transcriber_for_request(model_name, task)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "param": "model",
                }
            },
        ) from exc


@app.get("/health")
def health() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}


_SERVER_START_TIME = int(time.time())


def _model_object(model_id: str) -> ModelObject:
    return ModelObject(id=model_id, created=_SERVER_START_TIME)


@app.get("/v1/models")
def list_available_models() -> ModelList:
    """OpenAI-compatible model listing."""
    return ModelList(data=[_model_object(model_id) for model_id in list_models()])


@app.get("/v1/models/{model_id}")
def retrieve_model(model_id: str) -> ModelObject:
    """OpenAI-compatible single-model retrieval."""
    if model_id not in list_models():
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "message": (
                        f"The model `{model_id}` does not exist or you have no "
                        "access to it."
                    ),
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                }
            },
        )
    return ModelObject(
        id=model_id, created=_SERVER_START_TIME, status=model_status(model_id)
    )


@app.post("/v1/audio/transcriptions")
def transcriptions(
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: Optional[float] = Form(None),
) -> Response:
    """OpenAI compatible transcription endpoint.

    ``model`` selects the configured model. ``model_name`` is accepted as a
    legacy alias for older clients of this server.
    """
    transcriber, base_options, batch_size = _select_transcriber(
        model or model_name, "transcribe"
    )
    if response_format not in _SUPPORTED_RESPONSE_FORMATS:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": f"Unsupported response_format: {response_format}",
                    "type": "invalid_request_error",
                    "param": "response_format",
                }
            },
        )

    audio_input = file.file
    audio_input.seek(0)

    options = _merge_options(
        base_options,
        {
            "task": "transcribe",
            "language": language,
            "initial_prompt": prompt,
            "temperature": temperature,
        },
    )
    if batch_size > 1:
        assert isinstance(transcriber, BatchedInferencePipeline)
        segments, info = transcriber.transcribe(
            audio_input, batch_size=batch_size, **options
        )
    else:
        segments, info = transcriber.transcribe(audio_input, **options)
    segments_list = list(segments)
    transcription = "".join(segment.text for segment in segments_list)

    if response_format == "text":
        return PlainTextResponse(transcription)
    if response_format == "srt":
        return PlainTextResponse(
            segments_to_srt(segments_list), media_type="application/x-subrip"
        )
    if response_format == "vtt":
        return PlainTextResponse(
            segments_to_vtt(segments_list), media_type="text/vtt"
        )

    if response_format == "verbose_json":
        verbose = AudioVerboseJsonResponse(
            task="transcribe",
            language=info.language,
            duration=info.duration,
            text=transcription,
            segments=[
                WhisperSegment(
                    id=index,
                    start=segment.start,
                    end=segment.end,
                    text=segment.text,
                    tokens=segment.tokens,
                    temperature=segment.temperature,
                    avg_logprob=segment.avg_logprob,
                    compression_ratio=segment.compression_ratio,
                    no_speech_prob=segment.no_speech_prob,
                )
                for index, segment in enumerate(segments_list)
            ],
        )
        return JSONResponse(verbose.model_dump(mode="json"))

    return JSONResponse(
        AudioJsonResponse(text=transcription).model_dump(mode="json")
    )


@app.post("/v1/audio/translations")
def translations(
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    model_name: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: Optional[float] = Form(None),
) -> Response:
    """OpenAI compatible translation endpoint.

    ``model`` selects the configured model. ``model_name`` is accepted as a
    legacy alias for older clients of this server.
    """
    transcriber, base_options, batch_size = _select_transcriber(
        model or model_name, "translate"
    )
    if response_format not in _SUPPORTED_RESPONSE_FORMATS:
        raise HTTPException(
            status_code=400,
            detail={
                "error": {
                    "message": f"Unsupported response_format: {response_format}",
                    "type": "invalid_request_error",
                    "param": "response_format",
                }
            },
        )

    audio_input = file.file
    audio_input.seek(0)

    options = _merge_options(
        base_options,
        {
            "task": "translate",
            "initial_prompt": prompt,
            "temperature": temperature,
        },
    )
    if batch_size > 1:
        assert isinstance(transcriber, BatchedInferencePipeline)
        segments, info = transcriber.transcribe(
            audio_input, batch_size=batch_size, **options
        )
    else:
        segments, info = transcriber.transcribe(audio_input, **options)
    segments_list = list(segments)
    transcription = "".join(segment.text for segment in segments_list)

    if response_format == "text":
        return PlainTextResponse(transcription)
    if response_format == "srt":
        return PlainTextResponse(
            segments_to_srt(segments_list), media_type="application/x-subrip"
        )
    if response_format == "vtt":
        return PlainTextResponse(
            segments_to_vtt(segments_list), media_type="text/vtt"
        )

    if response_format == "verbose_json":
        verbose = AudioVerboseJsonResponse(
            task="translate",
            language=info.language,
            duration=info.duration,
            text=transcription,
            segments=[
                WhisperSegment(
                    id=index,
                    start=segment.start,
                    end=segment.end,
                    text=segment.text,
                    tokens=segment.tokens,
                    temperature=segment.temperature,
                    avg_logprob=segment.avg_logprob,
                    compression_ratio=segment.compression_ratio,
                    no_speech_prob=segment.no_speech_prob,
                )
                for index, segment in enumerate(segments_list)
            ],
        )
        return JSONResponse(verbose.model_dump(mode="json"))

    return JSONResponse(
        AudioJsonResponse(text=transcription).model_dump(mode="json")
    )
