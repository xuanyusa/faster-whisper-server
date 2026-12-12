# Faster-Whisper-Server

## Overview

FastAPI server for OpenAI-compatible audio transcription and translation using
faster-whisper. Supports single-model or multi-model hosting.

## Upstream and dependencies

This repository is a fork of
[andyjjrt/faster-whisper-server](https://github.com/andyjjrt/faster-whisper-server),
branched at commit `2f2c306` (v0.0.4), with model download and availability
fixes on top (background pre-download, `download` subcommand, download status,
China-mirror guidance).

Core speech-to-text dependency:
[Systran/faster-whisper](https://github.com/SYSTRAN/faster-whisper) `>=1.2.1`
(CTranslate2 backend). `av` (PyAV) is pinned to `>=12.0,<19.0` because
faster-whisper 1.2.x passes `metadata_errors` to `av.open()`, which newer
`av` releases removed.

## Model downloads

A configured `path` is resolved in this order:

1. An existing local directory — used as-is, nothing is downloaded.
2. A known faster-whisper model name (`tiny`, `small`, `medium`, `large-v3`,
   `turbo`, …) — maps to its Hugging Face repo, e.g. `small` →
   `Systran/faster-whisper-small`, `large-v3-turbo` →
   `mobiuslabsgmbh/faster-whisper-large-v3-turbo`,
   `distil-large-v3.5` → `distil-whisper/distil-large-v3.5-ct2`.
3. A Hugging Face repo id (`owner/repo`) — used directly.
4. Anything else is rejected with a descriptive error.

### Automatic pre-download (default)

At startup every configured model is checked against the local cache;
uncached models download from Hugging Face in a background thread while the
server already accepts requests, so the first request never blocks on a
multi-gigabyte download. `GET /v1/models/{name}` reports the state: `ready`,
`downloading`, `failed` or `not_downloaded`.

Disable pre-download with:

- CLI: `faster-whisper-server --no-pre-download ...`
- Env: `FWS_PRE_DOWNLOAD=0`
- Config: `pre_download: false` (globally, or per model)

### `download` CLI subcommand

```bash
faster-whisper-server download small
faster-whisper-server download Systran/faster-whisper-large-v3-turbo
faster-whisper-server download --config /path/to/config.yaml
```

Downloads in the foreground with real progress bars; local paths are skipped.
The default cache is `~/.cache/huggingface/hub` (override with `HF_HOME`); a
per-model `model_options.download_root` in the YAML config overrides it for
that model.

### Manual download

Hugging Face repositories (aliases map via `faster-whisper`):

- `Systran/faster-whisper-{tiny,tiny.en,base,base.en,small,small.en,medium,medium.en,large-v3}`
- `Systran/faster-distil-whisper-{small.en,medium.en,large-v2,large-v3}`
- `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (alias `large-v3-turbo`)

There is no `large` alias — use `large-v3`.

### Mainland China mirrors

If `huggingface.co` is unreachable, either:

- set `HF_ENDPOINT=https://hf-mirror.com` (or an `HTTPS_PROXY`) in the server
  environment; pre-download and lazy loading both pick it up, or
- download from [ModelScope](https://modelscope.cn) and point the config at
  the local folder:

```bash
modelscope download --model systran/faster-whisper-small --local_dir e:/faster-whisper-models/small
modelscope download --model systran/faster-whisper-medium --local_dir e:/faster-whisper-models/medium
modelscope download --model pengzhendong/faster-whisper-large-v3-turbo --local_dir e:/faster-whisper-models/large-v3-turbo
```

Verified ModelScope mirrors: `systran/faster-whisper-*` (all sizes, plus the
distil series) and `pengzhendong/faster-whisper-large-v3-turbo`. The `systran`
ModelScope namespace has no `large` alias and no turbo mirror.

## Install

Requires Python 3.10 or newer.

### From PyPI

```bash
pip install faster-whisper-server
```

Or install it as an isolated CLI tool:

```bash
pipx install faster-whisper-server
# or
uv tool install faster-whisper-server
```

### From GitHub

```bash
pip install git+https://github.com/andyjjrt/faster-whisper-server.git
```

### Beta releases

Beta versions are published to TestPyPI. Dependencies still come from PyPI:

```bash
pip install --pre \
	--index-url https://test.pypi.org/simple/ \
	--extra-index-url https://pypi.org/simple/ \
	faster-whisper-server
```

### For development

```bash
git clone https://github.com/xuanyusa/faster-whisper-server.git
cd faster-whisper-server
uv pip install -e ".[dev]"
```

After installing, the `faster-whisper-server` command is available on your
`PATH`. You can also run it with `python -m faster_whisper_server`.

## Run (single model)

```bash
faster-whisper-server small --reload
```

## Run (multi-model config)

```bash
faster-whisper-server --config /path/to/config.yaml --reload
```

Example config:

```yaml
batch_size: 1
pre_download: true # background-download uncached models at startup
model_options:
  device: auto
  compute_type: default
models:
	- name: whisper-1
		path: small
		model_options:
			device: cpu
		transcribe_options:
			beam_size: 5
			vad_filter: true
	- name: large-fast
		path: /models/large-v3
		batch_size: 4
		model_options:
			device: cuda
			compute_type: float16
		translate_options:
			temperature: 0.2
```

## API usage

List available models:

```bash
curl "http://localhost:8000/v1/models"
curl "http://localhost:8000/v1/models/whisper-1"
```

The single-model endpoint adds a `status` field (a non-OpenAI extension):
`ready`, `downloading`, `failed` or `not_downloaded`.

Transcription:

```bash
curl -X POST "http://localhost:8000/v1/audio/transcriptions" \
	-F "file=@/path/to/audio.wav" \
	-F "model=whisper-1" \
	-F "response_format=json"
```

The model is selected with the OpenAI-style `model` field; the legacy
`model_name` field is still accepted as an alias. Supported
`response_format` values: `json` (default), `text`, `verbose_json`, `srt`,
and `vtt`.

Translation:

```bash
curl -X POST "http://localhost:8000/v1/audio/translations" \
	-F "file=@/path/to/audio.wav" \
	-F "model=whisper-1" \
	-F "response_format=json"
```

Health check:

```bash
curl "http://localhost:8000/health"
```

## Notes

- When running with a config file, the request `model` must match a config
	`name` entry.
- `av` is pinned to `>=12,<19`: faster-whisper 1.2.x passes
	`metadata_errors` to `av.open()`, which newer `av` releases removed.
	Without the pin, every transcription request fails with a `TypeError`.
- `--log-level` controls only the `faster-whisper-server` logger and defaults
	to `warning`.
