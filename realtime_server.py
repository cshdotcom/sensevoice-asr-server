#!/usr/bin/env python3
"""实时转写（流式 ASR）服务
================================================================================
解决什么问题
  原来的 /v1/audio/transcriptions 是「整段进、整段出」：必须等音频说完、上传完，
  服务端一次性转完才返回。用户要的是边说边出字（字幕/同传场景）。

为什么这么实现（关键判断）
  LiteLLM 自己不做流式识别 —— 它的 /v1/realtime 只是一个 WebSocket **协议转发器**，
  上游必须是讲 OpenAI Realtime 协议的实时服务（OpenAI / Azure / Gemini），
  它不会把一个 HTTP 整段 ASR 模型变成流式。所以「服务端第三方实现」的正确做法是：
  我们自己写一个讲 Realtime 协议子集的本地 WS 服务（本文件），
  再在 LiteLLM config 里把它注册成一个 realtime 模型。
  这样两条路都通：前端直连本服务（延迟最低），或统一走 LiteLLM 网关。

模型（默认 = 中文 14M，可换，见下）
  sherpa-onnx streaming zipformer 中文 14M（int8，25MB）
  实测（4 核 Celeron N3450、单线程）：RTF 0.20（5 倍实时）、首字 0.96s、
  内存峰值 105MB、加载 3.5s
  对比 SenseVoice offline：370MB 模型 / 768MB 内存 / RTF 0.72

换模型只改环境变量，不动代码（文件名各不相同，所以全部参数化）
  STREAM_MODEL_DIR     模型目录，默认 /models/stream
  STREAM_MODEL_TYPE    zipformer | paraformer，默认 zipformer
  STREAM_ENCODER       默认 encoder-epoch-99-avg-1.int8.onnx（zh-14M 的命名）
  STREAM_DECODER       默认 decoder-epoch-99-avg-1.int8.onnx
  STREAM_JOINER        默认 joiner-epoch-99-avg-1.int8.onnx（paraformer 不需要）
  STREAM_TOKENS        默认 tokens.txt
  STREAM_MODEL_NAME    /healthz 里回显的模型名（可读性用）
  STREAM_THREADS       推理线程数，默认 1
  STREAM_MAX_CONN      并发连接上限，默认 3
  BRIDGE_API_KEY       非空时做鉴权（query api_key 或 Bearer）
  PORT                 监听端口，默认 8801

协议（OpenAI Realtime 子集）
  客户端 → 服务端
    {"type":"input_audio_buffer.append","audio":"<base64 PCM16LE 16k 单声道>"}
    {"type":"input_audio_buffer.commit"}        手动断句
    {"type":"input_audio_buffer.clear"}         丢弃当前缓冲
    {"type":"session.update","session":{...}}   仅回 ack
  服务端 → 客户端
    {"type":"session.created", ...}
    {"type":"conversation.item.input_audio_transcription.delta","delta":"新字"}
    {"type":"conversation.item.input_audio_transcription.completed","transcript":"整句"}
    {"type":"error","error":{...}}
  也接受 `?api_key=` 或 `Authorization: Bearer` 鉴权（浏览器 WS 无法自定义 header）。
"""
import asyncio
import base64
import json
import os
import time

import numpy as np
import sherpa_onnx
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect

MODEL_DIR = os.environ.get("STREAM_MODEL_DIR", "/models/stream")
MODEL_TYPE = os.environ.get("STREAM_MODEL_TYPE", "zipformer").strip().lower()
MODEL_NAME = os.environ.get("STREAM_MODEL_NAME", "sherpa-onnx streaming zipformer zh 14M int8")
ENCODER = os.environ.get("STREAM_ENCODER", "encoder-epoch-99-avg-1.int8.onnx")
DECODER = os.environ.get("STREAM_DECODER", "decoder-epoch-99-avg-1.int8.onnx")
JOINER = os.environ.get("STREAM_JOINER", "joiner-epoch-99-avg-1.int8.onnx")
TOKENS = os.environ.get("STREAM_TOKENS", "tokens.txt")
SR = 16000
THREADS = int(os.environ.get("STREAM_THREADS", "1"))
API_KEY = os.environ.get("BRIDGE_API_KEY", "")
MAX_CONN = int(os.environ.get("STREAM_MAX_CONN", "3"))

app = FastAPI(title="realtime-asr", version="1.1.0")


def _rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024)
    except Exception:  # noqa: BLE001
        pass
    return None

_recognizer = None
_active = 0
_stats = {"conns": 0, "audio_sec": 0.0, "proc_sec": 0.0, "first_char_ms": []}

# 端点检测参数：静音 0.8s 断句（默认 2.4s 对实时字幕太慢，字幕会憋很久）
_ENDPOINT_KW = dict(
    enable_endpoint_detection=True,
    rule1_min_trailing_silence=0.8,
    rule2_min_trailing_silence=0.6,
    rule3_min_utterance_length=20,
)


def _model_paths():
    return {
        "tokens": f"{MODEL_DIR}/{TOKENS}",
        "encoder": f"{MODEL_DIR}/{ENCODER}",
        "decoder": f"{MODEL_DIR}/{DECODER}",
        "joiner": f"{MODEL_DIR}/{JOINER}",
    }


def load_recognizer():
    global _recognizer
    if _recognizer is not None:
        return _recognizer
    t0 = time.time()
    p = _model_paths()
    missing = [k for k, v in p.items() if k != "joiner" and not os.path.exists(v)]
    if missing:
        raise FileNotFoundError(
            "模型文件缺失: " + ", ".join(p[k] for k in missing)
            + "（用 STREAM_MODEL_DIR / STREAM_ENCODER|DECODER|JOINER|TOKENS 指定）"
        )
    common = dict(
        tokens=p["tokens"],
        num_threads=THREADS,
        sample_rate=SR,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
    )
    if MODEL_TYPE == "paraformer":
        # FunASR 流式 paraformer：encoder + decoder，没有 joiner。
        # 个别 sherpa-onnx 版本不给 from_paraformer 透传端点检测参数，退回不带端点参数。
        try:
            _recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
                encoder=p["encoder"], decoder=p["decoder"], **_ENDPOINT_KW, **common
            )
        except TypeError:
            _recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
                encoder=p["encoder"], decoder=p["decoder"], **common
            )
    elif MODEL_TYPE == "zipformer":
        _recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=p["tokens"],
            encoder=p["encoder"],
            decoder=p["decoder"],
            joiner=p["joiner"],
            num_threads=THREADS,
            sample_rate=SR,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
            **_ENDPOINT_KW,
        )
    else:
        raise ValueError(f"未知 STREAM_MODEL_TYPE={MODEL_TYPE}（zipformer | paraformer）")
    _stats["load_sec"] = round(time.time() - t0, 2)
    return _recognizer


@app.get("/healthz")
def healthz():
    audio = _stats["audio_sec"] or 1e-9
    proc = _stats["proc_sec"]
    fc = _stats["first_char_ms"]
    return {
        "status": "ok" if _recognizer is not None else "loading",
        "model": MODEL_NAME,
        "model_type": MODEL_TYPE,
        "model_dir": MODEL_DIR,
        "threads": THREADS,
        "active_conns": _active,
        "max_conns": MAX_CONN,
        "load_sec": _stats.get("load_sec"),
        "audio_sec": round(audio, 2),
        "rtf": round(proc / audio, 3) if proc else None,
        "first_char_ms_avg": round(sum(fc) / len(fc)) if fc else None,
        "rss_mb": _rss_mb(),
    }


def _decode_n(stream, samples):
    """阻塞式解码（交给线程池跑，别堵事件循环）"""
    stream.accept_waveform(SR, samples)
    while _recognizer.is_ready(stream):
        _recognizer.decode_stream(stream)
    return _recognizer.get_result(stream) or ""


@app.websocket("/v1/realtime")
async def realtime(
    ws: WebSocket,
    model: str = Query(default="realtime-asr"),
    api_key: str = Query(default=""),
):
    global _active
    # 鉴权：query 里的 api_key，或 Authorization: Bearer
    key = api_key
    if not key:
        auth = ws.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()
    if API_KEY and key != API_KEY:
        await ws.close(code=4401)
        return
    if _active >= MAX_CONN:
        await ws.close(code=4429)
        return

    await ws.accept()
    _active += 1
    _stats["conns"] += 1
    try:
        load_recognizer()
    except Exception as e:  # noqa: BLE001
        await ws.send_json({"type": "error", "error": {"message": f"模型加载失败: {e}"}})
        _active -= 1
        await ws.close()
        return

    stream = _recognizer.create_stream()
    item_id = "item_%d" % int(time.time() * 1000)
    last_text = ""
    sent_any = False
    t_start = time.time()
    audio_sec = 0.0

    await ws.send_json({
        "type": "session.created",
        "session": {"model": model, "sample_rate": SR, "format": "pcm16"},
    })

    try:
        while True:
            raw = await ws.receive_text()
            try:
                ev = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_json({"type": "error", "error": {"message": "非法 JSON"}})
                continue
            typ = ev.get("type", "")

            if typ == "input_audio_buffer.append":
                b64 = ev.get("audio") or ""
                try:
                    pcm = base64.b64decode(b64)
                except Exception:  # noqa: BLE001
                    await ws.send_json({"type": "error", "error": {"message": "audio 不是合法 base64"}})
                    continue
                if len(pcm) % 2:
                    pcm = pcm[:-1]
                samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                if samples.size == 0:
                    continue
                chunk_sec = samples.size / SR
                audio_sec += chunk_sec
                t0 = time.time()
                text = await asyncio.to_thread(_decode_n, stream, samples)
                _stats["proc_sec"] += time.time() - t0
                _stats["audio_sec"] += chunk_sec

                if text and len(text) > len(last_text):
                    delta = text[len(last_text):]
                    last_text = text
                    if not sent_any:
                        sent_any = True
                        _stats["first_char_ms"].append(int((time.time() - t_start) * 1000))
                        if len(_stats["first_char_ms"]) > 50:
                            _stats["first_char_ms"].pop(0)
                    await ws.send_json({
                        "type": "conversation.item.input_audio_transcription.delta",
                        "item_id": item_id,
                        "content_index": 0,
                        "delta": delta,
                    })

                # 端点检测：一句话说完了，发 completed 并重置
                if _recognizer.is_endpoint(stream):
                    if last_text:
                        await ws.send_json({
                            "type": "conversation.item.input_audio_transcription.completed",
                            "item_id": item_id,
                            "content_index": 0,
                            "transcript": last_text,
                        })
                    _recognizer.reset(stream)
                    last_text = ""
                    item_id = "item_%d" % int(time.time() * 1000)

            elif typ == "input_audio_buffer.commit":
                if last_text:
                    await ws.send_json({
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": item_id,
                        "content_index": 0,
                        "transcript": last_text,
                    })
                _recognizer.reset(stream)
                last_text = ""
                item_id = "item_%d" % int(time.time() * 1000)
                await ws.send_json({"type": "input_audio_buffer.committed"})

            elif typ == "input_audio_buffer.clear":
                _recognizer.reset(stream)
                last_text = ""
                await ws.send_json({"type": "input_audio_buffer.cleared"})

            elif typ == "session.update":
                await ws.send_json({"type": "session.updated"})

            else:
                await ws.send_json({"type": "error", "error": {"message": f"未支持的事件 {typ}"}})

    except WebSocketDisconnect:
        pass
    except Exception as e:  # noqa: BLE001
        try:
            await ws.send_json({"type": "error", "error": {"message": str(e)[:200]}})
        except Exception:  # noqa: BLE001
            pass
    finally:
        _active -= 1
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    import uvicorn

    load_recognizer()  # 启动即加载，避免首个连接等 3.5s
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8801")), log_level="info")
