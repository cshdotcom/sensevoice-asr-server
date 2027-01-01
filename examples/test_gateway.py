"""End-to-end check: does the gateway really serve sensevoice-asr?

Run this INSIDE a container that shares the gateway's network (e.g. the litellm
container itself), because it talks to 127.0.0.1:4000.

    docker cp sample.mp3  litellm:/tmp/sample.mp3
    docker cp test_gateway.py litellm:/tmp/t.py
    docker exec litellm python /tmp/t.py

Env:
    LITELLM_MASTER_KEY  read from the container environment, never passed on argv
    LITELLM_BASE        default http://127.0.0.1:4000
    AUDIO_FILE          default /tmp/sample.mp3
    ASR_MODEL           default sensevoice-asr
"""

import os

import httpx

base = os.getenv("LITELLM_BASE", "http://127.0.0.1:4000")
audio = os.getenv("AUDIO_FILE", "/tmp/sample.mp3")
model = os.getenv("ASR_MODEL", "sensevoice-asr")
key = os.environ["LITELLM_MASTER_KEY"]
auth = {"Authorization": "Bearer " + key}

# 1) is the model registered at all?
r = httpx.get(base + "/v1/models", headers=auth, timeout=30)
print("[models] HTTP", r.status_code)
try:
    ids = sorted(m["id"] for m in r.json().get("data", []))
    print("[models] count", len(ids), "| has", model, "=", model in ids)
except Exception as e:  # noqa: BLE001
    print("[models] parse failed", e, r.text[:200])

# 2) the real transcription call
with open(audio, "rb") as f:
    files = {"file": (os.path.basename(audio), f, "audio/mpeg")}
    r = httpx.post(
        base + "/v1/audio/transcriptions",
        headers=auth,
        data={"model": model},
        files=files,
        timeout=180,
    )
print("[transcribe] HTTP", r.status_code)
print("[transcribe]", r.text[:800])
