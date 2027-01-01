#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SenseVoice-Small → OpenAI 兼容 ASR 服务
============================================================================
目的：把自托管的 SenseVoice-Small 暴露成 /v1/audio/transcriptions，
     这样 LiteLLM 只要按「openai/whisper-1 + api_base」就能接进来，
     客户端完全无感（还是标准 OpenAI SDK）。

设计取舍：
  - 推理用 sherpa-onnx（CPU、无 torch、int8 模型约 240MB，单句 0.3s 量级，
    实测 RTF≈0.05，即 20 倍实时）。
  - Web 用 FastAPI（自动 multipart 解析）。
  - 鉴权：Bearer / X-API-Key 双支持，恒定时间比较；未配置 Key 时 fail-closed，
    避免「以为开了鉴权其实没开」。
  - 模型加载放在 _load()，由启动钩子触发而非 import 时触发：
    这样单元测试可以 import 本模块而无需 1GB 模型在场（已实测）。
  - response_format 支持 json / verbose_json / text 三种。**LiteLLM 默认发
    verbose_json**（实测确认），所以必须返回 OpenAI verbose 结构，
    否则客户端解析 segments/language 会拿到 None。

环境变量：
  SENSEVOICE_MODEL_DIR  模型目录（含 model.int8.onnx + tokens.txt），默认 /models
  SENSEVOICE_API_KEY    调用密钥；不配则启动即拒绝服务（除非 ALLOW_NO_AUTH=1）
  SENSEVOICE_THREADS    ONNX 线程数，默认 2
  SENSEVOICE_LANGUAGE   识别语言 zh/en/ja/ko/yue/auto，默认 auto
  PORT                  监听端口，默认 8000
"""

import hmac
import io
import os
import time
from typing import Optional

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

MODEL_DIR = os.getenv("SENSEVOICE_MODEL_DIR", "/models")
THREADS = int(os.getenv("SENSEVOICE_THREADS", "2"))
LANGUAGE = os.getenv("SENSEVOICE_LANGUAGE", "auto")
API_KEY = os.getenv("SENSEVOICE_API_KEY", "")
ALLOW_NO_AUTH = os.getenv("ALLOW_NO_AUTH") == "1"
SAMPLE_RATE = 16000

# 模型对象在 _load() 里填充；模块级留 None 便于无模型环境做单测
recognizer = None
LOAD_SECONDS: Optional[float] = None
_MODEL_PATH = ""


def _resolve_model() -> str:
    for name in ("model.int8.onnx", "model.onnx"):
        p = os.path.join(MODEL_DIR, name)
        if os.path.exists(p):
            return p
    raise SystemExit(
        f"模型缺失：{MODEL_DIR} 下需要 model.int8.onnx（或 model.onnx）与 tokens.txt"
    )


def _load() -> None:
    """启动即加载：宁可启动慢 2 秒，也不要第一个请求超时。"""
    global recognizer, LOAD_SECONDS, _MODEL_PATH
    if recognizer is not None:
        return
    tokens = os.path.join(MODEL_DIR, "tokens.txt")
    if not os.path.exists(tokens):
        raise SystemExit(f"tokens.txt 缺失：{tokens}")
    _MODEL_PATH = _resolve_model()

    import sherpa_onnx  # 延迟 import：单测环境没装也能跑 load 之外的部分

    t0 = time.time()
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=_MODEL_PATH,
        tokens=tokens,
        num_threads=THREADS,
        use_itn=True,       # 逆文本规整：中文数字转阿拉伯数字，更像人写的稿子
        language=LANGUAGE,
        debug=False,
    )
    LOAD_SECONDS = round(time.time() - t0, 2)
    print(f"[sensevoice] 模型 {os.path.basename(_MODEL_PATH)} 加载完成，"
          f"{LOAD_SECONDS}s，threads={THREADS}, language={LANGUAGE}", flush=True)


app = FastAPI(title="SenseVoice OpenAI-compatible ASR", version="1.2.0")


@app.on_event("startup")
def _on_startup() -> None:
    # 用 `uvicorn server:app` 启动时走这里；`python server.py` 时已在 __main__ 加载过
    _load()


def _authorized(authorization: Optional[str], x_api_key: Optional[str]) -> bool:
    """恒定时间比较，避免长度/前缀侧信道。"""
    if not API_KEY:
        return ALLOW_NO_AUTH
    provided = ""
    if authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    elif x_api_key:
        provided = x_api_key.strip()
    if not provided:
        return False
    return hmac.compare_digest(provided.encode(), API_KEY.encode())


def _check(authorization: Optional[str], x_api_key: Optional[str]) -> None:
    if not _authorized(authorization, x_api_key):
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": "无效的 API 密钥"
                    if API_KEY
                    else "服务未配置 SENSEVOICE_API_KEY，已拒绝所有请求",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
        )


@app.get("/healthz")
def healthz():
    """免鉴权：给 docker healthcheck / 负载均衡探活。"""
    return {
        "ok": recognizer is not None,
        "service": "sensevoice-openai-asr",
        "model": os.path.basename(_MODEL_PATH) or None,
        "language": LANGUAGE,
        "threads": THREADS,
        "auth": "required" if API_KEY else ("disabled" if ALLOW_NO_AUTH else "misconfigured"),
        "load_seconds": LOAD_SECONDS,
    }


SUPPORTED_FORMATS = "wav/mp3/flac/ogg/m4a/aac/webm/opus/amr"


def _av_decode(raw: bytes) -> np.ndarray:
    """PyAV（内置 FFmpeg）兜底：给 libsndfile 不认识的容器用。

    手机录音、微信语音、浏览器 MediaRecorder 常见 m4a/aac/webm/opus，
    libsndfile 一律 "Format not recognised"，所以必须有这条路径。
    直接在解码时重采样成 16k 单声道 flt，省掉二次处理。
    """
    import av

    with av.open(io.BytesIO(raw)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("容器里没有音频流")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):   # flush 重采样器内部缓冲
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError("解出 0 个音频帧")
    return np.concatenate(chunks).astype(np.float32)


def _decode_to_mono16k(raw: bytes) -> np.ndarray:
    """任意格式 → 16k 单声道 float32。

    快路径 soundfile（libsndfile：wav/mp3/flac/ogg），
    失败再走 PyAV（m4a/aac/webm/opus/amr 等），两条都失败才报 400。
    报错里带上文件大小、容器头、两条路径各自的原始原因 —— 手机端上传失败时
    光一句 "Format not recognised" 根本没法判断是格式不支持还是文件本身坏了。
    """
    sf_err = None
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as e:
        sf_err = e
        try:
            return _av_decode(raw)
        except Exception as e2:
            head = raw[:8].hex() or "-"
            raise HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "message": (
                            f"音频解码失败（支持 {SUPPORTED_FORMATS}）；"
                            f"文件 {len(raw)} 字节，容器头 {head}；"
                            f"libsndfile={str(sf_err)[:70]}；"
                            f"PyAV={str(e2)[:90]}。"
                            "若为 HE-AAC(v1/v2) 等少见变体，请先转成 AAC-LC 或 mp3 再传。"
                        ),
                        "type": "invalid_request_error",
                    }
                },
            )
    x = data[:, 0]
    if sr != SAMPLE_RATE:
        # 线性插值重采样：对 16k 语音识别足够，且不引入额外依赖
        n = max(1, int(len(x) * SAMPLE_RATE / sr))
        x = np.interp(np.linspace(0, len(x), n, endpoint=False), np.arange(len(x)), x).astype(np.float32)
    return x


def transcribe(samples: np.ndarray) -> tuple:
    """返回 (文本, 语言)。语言取 SenseVoice 自带判定，取不到就用配置值。"""
    stream = recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, samples)
    recognizer.decode_stream(stream)
    res = stream.result
    text = (getattr(res, "text", "") or "").strip()
    lang = str(getattr(res, "lang", "") or LANGUAGE or "zh")
    # SenseVoice 原生返回形如 <|zh|>，要清洗成 zh 再吐给 OpenAI 客户端
    if lang.startswith("<|") or lang.endswith("|>"):
        lang = lang.strip("<>|").strip("|").strip() or "zh"
    return text, lang


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form("sensevoice-small"),
    language: str = Form(""),
    response_format: str = Form("json"),
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None, alias="x-api-key"),
):
    """
    与 OpenAI /v1/audio/transcriptions 对齐。model 字段被忽略（真正模型是本地这份）。
    LiteLLM 会把 model 写成 whisper-1、response_format 写成 verbose_json —— 都兼容。
    """
    _check(authorization, x_api_key)

    raw = await file.read()
    if not raw:
        raise HTTPException(
            status_code=400,
            detail={"error": {"message": "file 为空", "type": "invalid_request_error"}},
        )
    if recognizer is None:
        raise HTTPException(
            status_code=503,
            detail={"error": {"message": "模型尚未加载", "type": "server_error"}},
        )

    samples = _decode_to_mono16k(raw)

    t0 = time.time()
    text, lang = transcribe(samples)
    elapsed = time.time() - t0
    audio_seconds = len(samples) / SAMPLE_RATE

    if response_format == "text":
        return PlainTextResponse(text)

    if response_format == "verbose_json":
        # LiteLLM 默认走这条；字段对齐 OpenAI，缺了它 response.segments 会是 None
        return JSONResponse(
            {
                "task": "transcribe",
                "language": lang,
                "duration": round(audio_seconds, 2),
                "text": text,
                "segments": [
                    {
                        "id": 0,
                        "start": 0.0,
                        "end": round(audio_seconds, 2),
                        "text": text,
                        "temperature": 0.0,
                        "avg_logprob": 0.0,
                        "compression_ratio": 1.0,
                        "no_speech_prob": 0.0,
                    }
                ],
            }
        )

    return JSONResponse(
        {
            "text": text,
            # 非标准字段，方便排查；OpenAI SDK 会忽略
            "duration": round(audio_seconds, 2),
            "elapsed": round(elapsed, 3),
            "rtf": round(elapsed / audio_seconds, 3) if audio_seconds else None,
            "model": "sensevoice-small",
        }
    )


if __name__ == "__main__":
    _load()
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
