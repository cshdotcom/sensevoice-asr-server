# sensevoice-asr-server

Self-hosted **SenseVoice-Small** speech recognition, wrapped in a standard
**OpenAI-compatible** `/v1/audio/transcriptions` API, ready to drop into a
**LiteLLM** gateway as one more model name.

CPU only. No torch. int8 model is ~240MB and a sentence decodes in well under a
second on x86.

```
client ──► LiteLLM :4000 ──► http://sensevoice:8000 (private network) ──► sherpa-onnx
              ▲                          ▲
        virtual key                 its own bearer key
```

## Why this exists

Edge TTS / CosyVoice / most generic TTS engines read LaTeX as source code
(`$\sqrt{2}$` becomes "dollar backslash s q r t 2 dollar"). The fix is to
normalize math to spoken Chinese **before** synthesis, and the honest way to
verify the fix is to transcribe the resulting audio back. That needs a cheap,
local, always-available ASR — hence this service.

It is also simply a **0-cost** replacement for paid cloud ASR: one 240MB file,
no GPU, no per-second billing.

## Quick start

```bash
# 1. fetch the int8 model (~240MB) + tokens
./download_model.sh ./models

# 2. key + start
echo "SENSEVOICE_API_KEY=sk-change-me" > .env
docker compose up -d --build

# 3. smoke test (port is bound to 127.0.0.1 only)
curl -s http://127.0.0.1:8301/healthz
curl -s -X POST http://127.0.0.1:8301/v1/audio/transcriptions \
  -H "Authorization: Bearer sk-change-me" \
  -F file=@sample.mp3
```

```json
{"text":"根号二约等于1.414，因为根号二的平方等于2。","duration":5.14,"elapsed":2.707,"rtf":0.527}
```

## Plug into LiteLLM

`examples/litellm.yaml`:

```yaml
model_list:
- model_name: sensevoice-asr
  litellm_params:
    model: openai/whisper-1
    api_base: http://sensevoice:8000/v1
    api_key: <SENSEVOICE_API_KEY>
    timeout: 120
```

Both containers must share a docker network; the ASR service needs **no**
published port, because LiteLLM reaches it by container name.

`patch_litellm_model.py` does this edit for you:

```bash
python3 patch_litellm_model.py --config /path/to/config.yaml --api-key sk-xxx
```

Then call the gateway like any OpenAI endpoint:

```bash
curl -X POST http://127.0.0.1:4000/v1/audio/transcriptions \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -F model=sensevoice-asr -F file=@sample.mp3
```

## API

| Method | Path | Auth | Notes |
|---|---|---|---|
| GET | `/healthz` | no | for container healthchecks |
| POST | `/v1/audio/transcriptions` | yes | multipart: `file`, optional `model`, `language`, `response_format` |

`response_format`: `json` (default), `verbose_json` (what LiteLLM sends),
`text`. Audio is decoded by libsndfile, so wav/mp3/flac/ogg all work; anything
not 16kHz mono is resampled internally.

## Measured numbers

| Machine | Model load | RTF (5.14s audio) |
|---|---|---|
| x86 VM, 2 threads | 1.92 s | **0.048** (~20× realtime) |
| ARM SBC, 2 threads | 8.9–22.5 s | **0.527** (~2× realtime) |

Memory: **286 MiB** resident with the int8 model loaded, capped at 1 GiB.
Image: 457 MB on disk (109 MB content). Model dir: 229 MB.

Correctness loop (the reason this repo exists):

| Input audio | Transcript |
|---|---|
| TTS of the *normalized* text | `根号二约等于1.414，因为根号二的平方等于2。` |
| TTS of `$\sqrt{2}$` verbatim | `根号二约等于1.414，因为美元反斜杠SQRT2美元的平方等于2。` |

The second line is exactly the "TTS reads LaTeX as code" failure, caught by the
ASR itself.

## Security posture

Three independent layers, all verified:

1. Public traffic only ever reaches the LiteLLM gateway (virtual keys).
2. LiteLLM → this service over a private docker network, with a bearer key.
3. This service re-checks its own `SENSEVOICE_API_KEY` in constant time
   (`hmac.compare_digest`), and **fails closed** when the key is unset —
   missing key returns `401`, never a silent open door.

`docker compose` deliberately uses `expose`, not `ports`. The single
`127.0.0.1:8301:8000` mapping in the file is loopback-only, for local curl.
If you need third-party access, put nginx in front with an IP allowlist and
rate limiting; never publish `0.0.0.0`.

## Gotchas worth knowing

- **Base image mirrors matter.** `docker.m.daocloud.io/library/python:3.11-slim`
  stalled on one layer for 15 minutes; `docker.1ms.run/library/python:3.11-slim`
  pulled in 10.5 s.
- **GitHub release assets may be unreachable** from CN hosts. `hf-mirror.com`
  serves the same sherpa-onnx model per-file, so `download_model.sh` only
  fetches the int8 weights and tokens, skipping the 894MB fp32 file.
- **LiteLLM sends `verbose_json`.** Return the verbose structure (with
  `segments`), or `response.segments` comes back `None`.
- **SenseVoice reports language as `<|zh|>`.** Cleaned to `zh` here.
- **LiteLLM restarts slowly** when bound to Postgres: it runs a Prisma
  migration first (~4 min on a small ARM box). Connection refused during that
  window is expected, not a misconfiguration.

## Model & licenses

- Weights: [SenseVoiceSmall](https://github.com/FunAudioLLM/SenseVoice) by
  FunAudioLLM, in the sherpa-onnx converted form
  (`csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`).
  Check the upstream license before commercial use.
- Runtime: [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Apache-2.0).
- This wrapper: MIT, see `LICENSE`.

## 中文速览

把 SenseVoice-Small 包成 OpenAI 兼容的 `/v1/audio/transcriptions`，供 LiteLLM
当普通模型调用。纯 CPU、无 torch、模型 240MB、0 费用。端口默认不开，只在
docker 内网互通，三层鉴权。实测 x86 RTF 0.048、ARM 0.53。
