"""Model management for the faster-whisper server.

This module also contains Pydantic response models used by the API.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import huggingface_hub
from faster_whisper import WhisperModel
from faster_whisper.transcribe import BatchedInferencePipeline
from faster_whisper.utils import available_models, download_model
from huggingface_hub.utils.tqdm import disable_progress_bars
from pydantic import BaseModel

try:  # private but stable across faster-whisper 1.x releases
    from faster_whisper.utils import _MODELS as _KNOWN_REPOS
except ImportError:  # pragma: no cover
    _KNOWN_REPOS = {}

from faster_whisper_server.config import ModelConfig, load_config

logger = logging.getLogger("faster-whisper-server")


_DEFAULT_KEY = "_default"

_default_model_path: Optional[str] = None
_default_batch_size: int = 1
_models: Dict[str, WhisperModel] = {}
_batched_pipelines: Dict[str, BatchedInferencePipeline] = {}
_model_configs: Dict[str, ModelConfig] = {}
_config_mode = False

# Per-model serving state, reported by GET /v1/models/{model_id}.
# Values: "ready", "downloading", "failed", "not_downloaded".
_model_states: Dict[str, str] = {}
_states_lock = threading.Lock()

# CTranslate2 files faster-whisper needs; mirrors the allow_patterns list in
# faster_whisper.utils.download_model.
_MODEL_ALLOW_PATTERNS = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
]


def classify_model_source(model_path: str) -> str:
    """Classify a configured model reference.

    Returns one of ``"local"`` (existing directory), ``"model"`` (known
    faster-whisper size, e.g. ``small``), ``"repo"`` (Hugging Face repo id
    such as ``Systran/faster-whisper-small``) or ``"invalid"`` (can never be
    loaded).
    """
    if os.path.exists(model_path):
        return "local"
    if model_path in available_models():
        return "model"
    if "/" in model_path:
        return "repo"
    return "invalid"


def _repo_id_for(model_ref: str) -> Optional[str]:
    """Map a model size name to its Hugging Face repo id, or None if unknown."""
    if "/" in model_ref:
        return model_ref
    return _KNOWN_REPOS.get(model_ref)


def _set_state(key: str, state: str) -> None:
    with _states_lock:
        _model_states[key] = state


def _get_state(key: str) -> Optional[str]:
    with _states_lock:
        return _model_states.get(key)


def _probe_cached(model_ref: str, download_root: Optional[str]) -> bool:
    """Return True when the model files are already in the local cache."""
    try:
        download_model(model_ref, local_files_only=True, cache_dir=download_root)
        return True
    except Exception:
        return False


def _log_download_if_needed(model_name: str) -> None:
    source = classify_model_source(model_name)
    if source == "local":
        logger.info("Loading model from local path: %s", model_name)
        return
    if source == "invalid":
        # _load_model raises a descriptive error for invalid references.
        return
    try:
        download_model(model_name, local_files_only=True)
        return
    except Exception:
        logger.info(
            "Model '%s' is not in the local cache; it will be downloaded from "
            "Hugging Face on first use (this may take a while). In mainland "
            "China set HF_ENDPOINT=https://hf-mirror.com or HTTPS_PROXY, or "
            "pre-download it with 'faster-whisper-server download %s'.",
            model_name,
            model_name,
        )


def configure_model(model_path: str) -> None:
    """Configure a single-model server."""
    global _default_model_path, _models, _batched_pipelines
    global _model_configs, _config_mode
    _config_mode = False
    _model_configs = {}
    _models = {}
    _batched_pipelines = {}
    _default_model_path = model_path


def configure_models_from_config(path: str) -> None:
    """Configure a multi-model server from a YAML config file."""
    global _default_model_path, _models, _batched_pipelines
    global _model_configs, _config_mode
    configs = load_config(path)
    _model_configs = {config.name: config for config in configs}
    _models = {}
    _batched_pipelines = {}
    _default_model_path = None
    _config_mode = True


def configure_batch_size(batch_size: int) -> None:
    """Configure the default batch size for single-model mode."""
    global _default_batch_size
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    _default_batch_size = batch_size


def _load_model(key: str, model_path: str) -> WhisperModel:
    if classify_model_source(model_path) == "invalid":
        raise ValueError(
            f"Model '{model_path}' is not a known faster-whisper model name "
            "and no such local path exists. Known model names: "
            f"{', '.join(available_models())}. You can also pass a Hugging "
            "Face repo id (e.g. 'Systran/faster-whisper-small'), or "
            "pre-download models with 'faster-whisper-server download "
            "<model>'."
        )
    _log_download_if_needed(model_path)
    model_options: Dict[str, Any] = {}
    if _config_mode and key in _model_configs:
        model_options = dict(_model_configs[key].model_options)
        # download_root is a server-side option, not a WhisperModel kwarg.
        model_options.pop("download_root", None)
    try:
        model = WhisperModel(model_path, **model_options)
    except TypeError as exc:
        raise ValueError(f"Invalid WhisperModel options for '{key}': {exc}") from exc
    logger.info("Model ready: %s", model_path)
    _models[key] = model
    _batched_pipelines.pop(key, None)
    _set_state(key, "ready")
    return model


def get_transcriber_for_request(
    request_model: Optional[str],
    task: str,
) -> Tuple[Union[WhisperModel, BatchedInferencePipeline], Dict[str, Any], int]:
    """Return a transcriber, its base options, and the effective batch size.

    Batch size is configured via CLI/env (single-model mode) or YAML config
    (multi-model mode). When the effective batch size is > 1, a cached
    ``BatchedInferencePipeline`` is returned.
    """
    model, options = get_model_for_request(request_model, task)

    if _config_mode:
        if not request_model:
            raise ValueError("model is required when using a config file")
        config = _model_configs.get(request_model)
        if config is None:
            raise ValueError(f"unknown model: {request_model}")
        batch_size = config.batch_size
        key = request_model
    else:
        batch_size = _default_batch_size
        key = _DEFAULT_KEY

    if batch_size <= 1:
        return model, options, 1

    pipeline = _batched_pipelines.get(key)
    if pipeline is None:
        pipeline = BatchedInferencePipeline(model=model)
        _batched_pipelines[key] = pipeline
    return pipeline, options, batch_size


def get_model_for_request(
    request_model: Optional[str],
    task: str,
) -> Tuple[WhisperModel, Dict[str, Any]]:
    if _config_mode:
        if not request_model:
            raise ValueError("model is required when using a config file")
        config = _model_configs.get(request_model)
        if config is None:
            raise ValueError(f"unknown model: {request_model}")
        model = _models.get(request_model)
        if model is None:
            model = _load_model(request_model, config.path)
        options = (
            config.transcribe_options
            if task == "transcribe"
            else config.translate_options
        )
        return model, dict(options)

    if _default_model_path is None:
        raise ValueError("default model is not configured")
    model = _models.get(_DEFAULT_KEY)
    if model is None:
        model = _load_model(_DEFAULT_KEY, _default_model_path)
    return model, {}


def list_models() -> list[str]:
    """Return the model IDs available on this server."""
    if _config_mode:
        return list(_model_configs.keys())
    if _default_model_path is None:
        return []
    return [_default_model_path]


def download_model_public(
    model_ref: str,
    download_root: Optional[str] = None,
    *,
    interactive: bool = True,
) -> str:
    """Download a model (size name or repo id) from Hugging Face.

    With ``interactive=True`` (CLI) real progress bars are shown. With
    ``interactive=False`` (server background pre-download) HF progress bars
    are disabled process-wide and start/finish events are logged instead.
    Returns the local path of the downloaded snapshot.
    """
    repo_id = _repo_id_for(model_ref)
    if repo_id is None:
        raise ValueError(
            f"Unknown model '{model_ref}'. Known model names: "
            f"{', '.join(available_models())}, or pass a repo id such as "
            "'Systran/faster-whisper-small'."
        )
    if not interactive:
        disable_progress_bars()
    logger.info(
        "Downloading '%s' from https://huggingface.co/%s ...", model_ref, repo_id
    )
    started = time.monotonic()
    path = huggingface_hub.snapshot_download(
        repo_id,
        allow_patterns=_MODEL_ALLOW_PATTERNS,
        cache_dir=download_root,
    )
    elapsed = time.monotonic() - started
    logger.info("Downloaded '%s' in %.1fs -> %s", model_ref, elapsed, path)
    return path


def model_status(request_model: Optional[str]) -> str:
    """Return the serving status of a configured model.

    One of ``"ready"``, ``"downloading"``, ``"failed"`` or
    ``"not_downloaded"``. ``"ready"`` means the model can be served without
    any download; ``"not_downloaded"`` means the first request would block
    on a Hugging Face download.
    """
    if _config_mode:
        config = _model_configs.get(request_model or "")
        if config is None:
            return "failed"
        key, model_path = config.name, config.path
        download_root = config.model_options.get("download_root")
    else:
        key, model_path = _DEFAULT_KEY, _default_model_path or ""
        download_root = None

    state = _get_state(key)
    if state in ("downloading", "failed"):
        return state
    source = classify_model_source(model_path)
    if source == "local":
        return "ready"
    if source == "invalid":
        return "failed"
    if _probe_cached(model_path, download_root):
        return "ready"
    return "not_downloaded"


def _predownload_worker(
    key: str, model_ref: str, download_root: Optional[str]
) -> None:
    try:
        download_model_public(
            model_ref, download_root=download_root, interactive=False
        )
        _set_state(key, "ready")
        logger.info("Background download finished: '%s' is cached.", key)
    except Exception as exc:
        _set_state(key, "failed")
        logger.error(
            "Background download of '%s' failed: %s. Check your network "
            "(in mainland China set HF_ENDPOINT=https://hf-mirror.com or "
            "HTTPS_PROXY), or download manually with 'faster-whisper-server "
            "download %s' or from ModelScope (see README).",
            key,
            exc,
            model_ref,
        )


def start_predownload() -> None:
    """Pre-download configured models that are not cached yet, in background.

    Runs at server startup so the first transcription request never blocks
    on a multi-gigabyte download. Enabled by default; disable with
    ``FWS_PRE_DOWNLOAD=0``, ``--no-pre-download``, or ``pre_download: false``
    in the YAML config (globally or per model).
    """
    if os.getenv("FWS_PRE_DOWNLOAD", "1") == "0":
        return
    targets: List[Tuple[str, str, Optional[str]]] = []
    if _config_mode:
        for name, config in _model_configs.items():
            if not config.pre_download:
                continue
            targets.append(
                (name, config.path, config.model_options.get("download_root"))
            )
    elif _default_model_path is not None:
        targets.append((_DEFAULT_KEY, _default_model_path, None))

    for key, model_path, download_root in targets:
        source = classify_model_source(model_path)
        if source == "local":
            _set_state(key, "ready")
            continue
        if source == "invalid":
            _set_state(key, "failed")
            logger.error(
                "Configured model '%s' (%s) is not a known model name and its "
                "path does not exist; requests for it will fail.",
                key,
                model_path,
            )
            continue
        if _probe_cached(model_path, download_root):
            _set_state(key, "ready")
            continue
        if _get_state(key) == "downloading":
            continue
        _set_state(key, "downloading")
        logger.info("Model '%s' is not cached; starting background download.", key)
        threading.Thread(
            target=_predownload_worker,
            args=(key, model_path, download_root),
            name=f"predownload-{key}",
            daemon=True,
        ).start()


def initialize_from_env() -> None:
    config_path = os.getenv("FWS_CONFIG_PATH")
    model_path = os.getenv("FWS_MODEL_NAME")
    batch_size_env = os.getenv("FWS_BATCH_SIZE")
    if config_path and not _config_mode and not _model_configs:
        configure_models_from_config(config_path)
    elif model_path and _default_model_path is None and not _config_mode:
        configure_model(model_path)
    if batch_size_env and not _config_mode:
        configure_batch_size(int(batch_size_env))


class WhisperSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    tokens: Optional[list[int]] = None
    temperature: Optional[float] = None
    avg_logprob: Optional[float] = None
    compression_ratio: Optional[float] = None
    no_speech_prob: Optional[float] = None


class ModelObject(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "faster-whisper-server"
    # Extension beyond the OpenAI schema: ready / downloading / failed /
    # not_downloaded. Only populated by GET /v1/models/{model_id}.
    status: Optional[str] = None


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelObject]


class AudioJsonResponse(BaseModel):
    text: str


class AudioVerboseJsonResponse(BaseModel):
    task: Literal["transcribe", "translate"]
    language: str
    duration: float
    text: str
    segments: list[WhisperSegment]
