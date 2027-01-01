#!/usr/bin/env python3
"""实时语音服务：流式转写（ASR）+ 自动回答（LLM）+ 语音回放（TTS）
================================================================================
解决什么问题
  1) 整段接口 /v1/audio/transcriptions 必须等说完、上传完才出结果；要边说边出字。
  2) 只做转写的 realtime 服务，客户端说完话永远等不到回答 —— 它不会调度 LLM，
     也没有 response.* 事件。本服务把「转写 → 大模型 → 语音」串成一个回合。

为什么这么实现（关键判断）
  LiteLLM 自己不做流式识别、也不做会话编排 —— 它的 /v1/realtime 只是个 WebSocket
  **协议转发器**，上游必须是讲 OpenAI Realtime 协议的实时服务。所以我们自己写这个
  服务：ASR 用 sherpa-onnx 流式模型，回答走 LiteLLM 的 /v1/chat/completions（流式），
  语音走 LiteLLM 的 /v1/audio/speech（内网直连 tts-bridge）。
  好处是复用同一个网关的鉴权、限流、日志与模型路由，服务本身只做编排。

链路
  客户端 --WS--> LiteLLM :4000/v1/realtime --WS--> 本服务 :8801/v1/realtime
                                                   ├─ ASR: sherpa-onnx streaming
                                                   ├─ LLM: LiteLLM chat/completions
                                                   └─ TTS: tts-bridge audio/speech

ASR 模型（默认中文 14M，可换）
  sherpa-onnx streaming zipformer 中文 14M（int8，25MB）
  实测（4 核 Celeron N3450、单线程）：RTF 0.20–0.28、首字 0.7–1.0s、内存峰值 ~105MB

换 ASR 模型只改环境变量（文件名各不相同，全部参数化）
  STREAM_MODEL_DIR / STREAM_MODEL_TYPE=zipformer|paraformer
  STREAM_ENCODER / STREAM_DECODER / STREAM_JOINER / STREAM_TOKENS / STREAM_MODEL_NAME
  STREAM_THREADS（默认 1） / STREAM_MAX_CONN（默认 3）

回答相关
  LLM_BASE     默认 http://litellm:4000/v1（同网用服务名，别写会漂移的容器 IP）
  LLM_KEY      LLM/TTS 调用用，默认取 BRIDGE_API_KEY
  LLM_MODEL    默认 deepseek-ai/DeepSeek-V3
  LLM_SYSTEM   默认「口语化、简短、中文」
  LLM_TIMEOUT  默认 60s
  TTS_BASE     默认 http://tts-bridge:3000/v1
  TTS_MODEL    默认 tts-1（桥接的 Edge 引擎）
  TTS_VOICE    默认 zh-CN-XiaoxiaoNeural
  TTS_FORMAT   默认 mp3（桥接只支持 mp3），服务端解码成 pcm16 24k 再发
  REPLY_AUDIO  1=同时回语音；0=只回文本
  AUTO_REPLY   1=端点检测/commit 后自动回答；0=等客户端发 response.create

协议（OpenAI Realtime 子集）
  客户端 → 服务端
    session.update                存 instructions / voice / modalities，回 session.updated
    input_audio_buffer.append     base64 PCM16LE 16k 单声道
    input_audio_buffer.commit     手动断句（会触发回答，若 AUTO_REPLY=1）
    input_audio_buffer.clear      丢弃当前缓冲
    conversation.item.create      文本消息入历史（支持多轮上下文）
    response.create               要求现在就回答
  服务端 → 客户端
    session.created / session.updated
    conversation.item.input_audio_transcription.delta / .completed
    response.created / response.output_item.added / response.content_part.added
    response.audio_transcript.delta（回复文本，逐字）
    response.text.delta（同内容，纯文本客户端用）
    response.audio.delta（base64 PCM16 24k，按 100ms 分块）
    response.audio.done / response.done
    error
  鉴权：?api_key= 或 Authorization: Bearer
"""
import asyncio
import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request

import numpy as np
import sherpa_onnx
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect

# ---------------------------------------------------------------- ASR 配置
MODEL_DIR = os.environ.get("STREAM_MODEL_DIR", "/models/stream")
MODEL_TYPE = os.environ.get("STREAM_MODEL_TYPE", "zipformer").strip().lower()
MODEL_NAME = os.environ.get("STREAM_MODEL_NAME", "sherpa-onnx streaming zipformer zh 14M int8")
ENCODER = os.environ.get("STREAM_ENCODER", "encoder-epoch-99-avg-1.int8.onnx")
DECODER = os.environ.get("STREAM_DECODER", "decoder-epoch-99-avg-1.int8.onnx")
JOINER = os.environ.get("STREAM_JOINER", "joiner-epoch-99-avg-1.int8.onnx")
TOKENS = os.environ.get("STREAM_TOKENS", "tokens.txt")
SR = 16000                       # ASR 采样率（zipformer / paraformer 都是 16k）
THREADS = int(os.environ.get("STREAM_THREADS", "1"))
API_KEY = os.environ.get("BRIDGE_API_KEY", "")
MAX_CONN = int(os.environ.get("STREAM_MAX_CONN", "3"))

# ---------------------------------------------------------------- 回答配置
LLM_BASE = os.environ.get("LLM_BASE", "http://litellm:4000/v1").rstrip("/")
LLM_KEY = os.environ.get("LLM_KEY", "") or API_KEY
# 只是默认值：客户端可用 ?llm_model=... 或 session.update{model:...} 逐会话指定
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-ai/DeepSeek-V3")
LLM_SYSTEM = os.environ.get(
    "LLM_SYSTEM",
    "你是语音助手，正在用语音回答。要求："
    "① 只答一句，口语化，总长不超过 25 个字，不要解释自己怎么工作；"
    "② 不要用 Markdown、不要列点、不要表格；"
    "③ 不要报日期、时间、延迟数值等元信息，除非用户直接问；"
    "④ 直接给答案，不要复述用户的话；"
    "⑤ 绝对不要输出任何日期、时间、年份、时区（除用户明确问时间），不知道就说不知道。",
)
# 语音场景不能等一分钟：20s 没出结果就当这次失败，立刻降级，客户端也不会干等
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "20"))
# 主模型空文本/超时/报错时的备选（实测 GLM-5.3 首字 0.13–3.4s）
LLM_FALLBACK_MODEL = os.environ.get("LLM_FALLBACK_MODEL", "zai-org/GLM-5.3")
# 两个模型都失败时，合成这句兜底话术，保证客户端一定听到回应
FALLBACK_TEXT = os.environ.get("FALLBACK_TEXT", "抱歉，我这边没答上来，请再说一遍。")
# 偏好顺序（LLM_MODEL=auto 时生效）：只在这些模型里挑网关当前确实可用的
LLM_PREFER = [x.strip() for x in os.environ.get(
    "LLM_PREFER",
    "deepseek-ai/DeepSeek-V3,zai-org/GLM-5.3,deepseek-ai/DeepSeek-V4.1-Flash",
).split(",") if x.strip()]
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "40"))
# 硬闸门：模型不听话、跑成了一篇小作文时，到字数就掐断，语音助手不能播 50 秒
MAX_REPLY_CHARS = int(os.environ.get("MAX_REPLY_CHARS", "40"))

TTS_BASE = os.environ.get("TTS_BASE", "http://tts-bridge:3000/v1").rstrip("/")
TTS_MODEL = os.environ.get("TTS_MODEL", "tts-1")
TTS_VOICE = os.environ.get("TTS_VOICE", "zh-CN-XiaoxiaoNeural")
TTS_FORMAT = os.environ.get("TTS_FORMAT", "mp3")   # 桥接实际只支持 mp3
REPLY_AUDIO = os.environ.get("REPLY_AUDIO", "1") not in ("0", "false", "False")
AUTO_REPLY = os.environ.get("AUTO_REPLY", "1") not in ("0", "false", "False")
# 边说边识别时每段都会 completed，立刻答会一句变三句；静音 0.8s 才认作“说完了”
AUTO_REPLY_DELAY = float(os.environ.get("AUTO_REPLY_DELAY", "0.8"))
OUT_SR = 24000                   # OpenAI Realtime 的 response.audio.delta 是 24k PCM16

app = FastAPI(title="realtime-asr", version="1.4.0")

# ---------------------------------------------------------------- 运行时状态
_recognizer = None
_active = 0
_models_cache = {"at": 0, "ids": None}
_stats = {
    "conns": 0, "audio_sec": 0.0, "proc_sec": 0.0, "first_char_ms": [],
    "replies": 0, "reply_chars": 0, "tts_bytes": 0,
    "llm_ms": [], "tts_ms": [],
}

# 端点检测：静音 0.8s 断句（默认 2.4s 对实时字幕太慢，字幕会憋很久）
_ENDPOINT_KW = dict(
    enable_endpoint_detection=True,
    rule1_min_trailing_silence=0.8,
    rule2_min_trailing_silence=0.6,
    rule3_min_utterance_length=20,
)


def _rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024)
    except Exception:  # noqa: BLE001
        pass
    return None


def _model_paths():
    return {
        "tokens": f"{MODEL_DIR}/{TOKENS}",
        "encoder": f"{MODEL_DIR}/{ENCODER}",
        "decoder": f"{MODEL_DIR}/{DECODER}",
        "joiner": f"{MODEL_DIR}/{JOINER}",
    }


def load_recognizer():
    """加载（或复用）流式识别器。paraformer 没有 joiner，zipformer 必须有。"""
    global _recognizer
    if _recognizer is not None:
        return _recognizer
    t0 = time.time()
    p = _model_paths()
    need = ["tokens", "encoder", "decoder"] + ([] if MODEL_TYPE == "paraformer" else ["joiner"])
    missing = [k for k in need if not os.path.exists(p[k])]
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
    llm = _stats["llm_ms"]
    tts = _stats["tts_ms"]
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
        "reply": {
            "auto": AUTO_REPLY,
            "audio": REPLY_AUDIO,
            "llm_model": LLM_MODEL,
            "llm_fallback_model": LLM_FALLBACK_MODEL,
            "llm_base": LLM_BASE,
            "replies": _stats["replies"],
            "reply_chars": _stats["reply_chars"],
            "llm_ms_avg": round(sum(llm) / len(llm)) if llm else None,
            "tts_ms_avg": round(sum(tts) / len(tts)) if tts else None,
            "tts_bytes": _stats["tts_bytes"],
            "tts_voice": TTS_VOICE,
        },
    }


# ---------------------------------------------------------------- ASR 解码
def _decode_n(stream, samples):
    """阻塞式解码（交给线程池跑，别堵事件循环）"""
    stream.accept_waveform(SR, samples)
    while _recognizer.is_ready(stream):
        _recognizer.decode_stream(stream)
    return _recognizer.get_result(stream) or ""


# ---------------------------------------------------------------- 音频工具
def _mp3_to_pcm24k(mp3: bytes) -> bytes:
    """mp3/wav → PCM16LE 单声道 24k（OpenAI Realtime 要求的出口格式）

    桥接只出 mp3，而 response.audio.delta 必须是小端 16bit 24k 裸 PCM，
    所以这里用 PyAV 解码 + AudioResampler 一次转到位（镜像里已有 av，不依赖系统 ffmpeg）。
    """
    import av  # 延迟导入：只回文本时不必付这个开销

    out = bytearray()
    with av.open(io.BytesIO(mp3)) as container:
        stream = container.streams.audio[0]
        res = av.AudioResampler(format="s16", layout="mono", rate=OUT_SR)
        for frame in container.decode(stream):
            for f in res.resample(frame):
                out += f.to_ndarray().tobytes()
        for f in res.resample(None):      # 冲掉重采样器里的尾巴
            out += f.to_ndarray().tobytes()
    return bytes(out)


# ---------------------------------------------------------------- LLM / TTS
def _post_json(url, payload, timeout):
    import urllib.request

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {LLM_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=timeout)


def _list_llm_models():
    """从网关取可用模型清单，供客户端挑选（60s 缓存）。"""
    now = time.time()
    hit = _models_cache.get("at", 0)
    if _models_cache.get("ids") and now - hit < 60:
        return _models_cache["ids"]
    url = LLM_BASE.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + LLM_KEY})
    with urllib.request.urlopen(req, timeout=8) as r:
        data = json.loads(r.read().decode("utf-8"))
    ids = sorted({m.get("id") for m in data.get("data", []) if m.get("id")})
    _models_cache["ids"] = ids
    _models_cache["at"] = now
    return ids


def _llm_stream(history, instructions, q, loop, model=None):
    """在线程里跑流式 chat，把增量片段丢回事件循环的队列。

    为什么不直接 await：urllib 是同步阻塞的，放线程里跑才不会把 ASR 的音频接收卡住
    （同一条连接上还要继续收音频，回答和听是并行的）。
    """
    messages = []
    if instructions:
        messages.append({"role": "system", "content": instructions})
    messages += history
    payload = {
        "model": model or LLM_MODEL,
        "messages": messages,
        "stream": True,
        "temperature": 0.6,
        "max_tokens": LLM_MAX_TOKENS,
        # 关键：让网关的时间注入钩子跳过本次调用。
        # 不声明的话，注入的「【服务端时间】当前北京时间：…」会被语音模型当成问题
        # 复述出来，实测回答变成「当前北京时间：2027-01-01 12:46:15 星期五」×4。
        "metadata": {"no_time_inject": True},
    }
    t0 = time.time()
    try:
        resp = _post_json(f"{LLM_BASE}/chat/completions", payload, LLM_TIMEOUT)
        first = None
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    if first is None:
                        first = time.time() - t0
                    loop.call_soon_threadsafe(q.put_nowait, ("delta", piece))
                if choices[0].get("finish_reason"):
                    break
        loop.call_soon_threadsafe(q.put_nowait, ("end", first))
    except Exception as e:  # noqa: BLE001
        body = b""
        if hasattr(e, "read"):
            try:
                body = e.read()[:300]
            except Exception:  # noqa: BLE001
                pass
        loop.call_soon_threadsafe(
            q.put_nowait,
            ("error", f"{type(e).__name__}: {str(e)[:120]} {body.decode('utf-8', 'ignore')[:200]}"),
        )


def _tts_pcm(text):
    """合成一句话，返回 PCM16 24k 字节。失败抛异常，由上层转成 error 事件。"""
    payload = {
        "model": TTS_MODEL,
        "voice": TTS_VOICE,
        "input": text,
        "response_format": TTS_FORMAT,
    }
    with _post_json(f"{TTS_BASE}/audio/speech", payload, 45) as resp:
        audio = resp.read()
    if len(audio) < 1000:
        raise ValueError(f"TTS 返回过短：{len(audio)}B")
    return _mp3_to_pcm24k(audio)


# ---------------------------------------------------------------- 句子切分
_SENT_END = "。！？!?；;\n"


def _pop_sentences(buf):
    """从缓冲里切出完整句子：LLM 边吐字边合成，别等整段说完才出声。"""
    out = []
    start = 0
    for i, ch in enumerate(buf):
        if ch in _SENT_END and i + 1 - start >= 4:
            out.append(buf[start:i + 1].strip())
            start = i + 1
    return out, buf[start:]


_FAKE_TIME = [
    re.compile(r"\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日"),
    re.compile(r"\d{1,2}\s*[:：]\s*\d{2}(\s*[:：]\s*\d{2})?"),
    re.compile(r"（?\s*UTC\s*[+＋\-]\s*\d{1,2}\s*）?"),
    re.compile(r"当前(时间|日期)[:：]?"),
]
_ASK_TIME = ("几点", "时间", "日期", "星期", "几号", "多少号", "哪天")


def _scrub_time(text, asked):
    """模型爱编造"当前时间：2022年…"，用户没问就整段删掉，别让语音念出来。"""
    if asked:
        return text
    out = text
    for pat in _FAKE_TIME:
        out = pat.sub("", out)
    out = re.sub(r"[，,]{2,}", "，", out)
    out = out.strip("， ,、。；")
    return out


# ---------------------------------------------------------------- 回答回合
async def _audio_sender(ws, rid, item_id, task_q, state=None):
    """按顺序消费合成任务，边合成边推音频（合成与 LLM 出字并行）

    为什么不「await 合成完再继续收字」：TTS 每句要 2–3 秒，串行会把整个回合
    拖成「字出完了、声音才慢慢出来」。这里把合成丢给线程池立刻开始，发送端按
    顺序等结果，谁先好谁先发，但严格保序（第 2 句不会跑到第 1 句前面）。
    """
    total = 0
    while True:
        task = await task_q.get()
        if task is None:
            break
        if state is not None and state.get("cancel"):
            break
        t0 = time.time()
        try:
            pcm = await task
        except Exception as e:  # noqa: BLE001
            print(f"[tts] 合成失败 {type(e).__name__}: {str(e)[:200]}", flush=True)
            await ws.send_json({
                "type": "error",
                "error": {"message": f"TTS 失败：{type(e).__name__}: {str(e)[:150]}",
                          "param": "response.audio"},
            })
            continue
        _stats["tts_ms"].append(int((time.time() - t0) * 1000))
        _stats["tts_bytes"] += len(pcm)
        total += len(pcm)
        if state is not None and state.get("cancel"):
            break
        step = OUT_SR * 2 // 10        # 100ms 一块
        for i in range(0, len(pcm), step):
            await ws.send_json({
                "type": "response.audio.delta",
                "response_id": rid,
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "delta": base64.b64encode(pcm[i:i + step]).decode(),
            })
    return total


def last_user_text(history):
    for m in reversed(history):
        if m.get("role") == "user":
            return m.get("content") or ""
    return ""


async def _respond(ws, state, trigger="auto"):
    """一个完整回答回合：LLM 流式出字 → 逐句 TTS（并行合成/保序发送）→ response.done"""
    history = state["history"]
    rid = "resp_%d" % int(time.time() * 1000)
    item_id = "msg_%d" % int(time.time() * 1000)
    if not any(m["role"] == "user" for m in history):
        # 官方语义：response.create 之后客户端一定等到一个 response.done，
        # 没输入也不能让它干等，直接 failed 收尾。
        await ws.send_json({
            "type": "response.created",
            "response": {"id": rid, "object": "realtime.response", "status": "in_progress", "output": []},
        })
        await ws.send_json({
            "type": "response.done",
            "response": {
                "id": rid, "object": "realtime.response", "status": "failed",
                "status_details": {"type": "error", "error": {"message": "没有可回答的用户输入"}},
                "output": [],
            },
        })
        return
    want_audio = REPLY_AUDIO and state.get("modalities_audio", True)

    await ws.send_json({
        "type": "response.created",
        "response": {
            "id": rid, "object": "realtime.response", "status": "in_progress", "output": [],
            "modalities": ["text", "audio"] if want_audio else ["text"],
            "voice": TTS_VOICE,
        },
    })
    await ws.send_json({
        "type": "response.output_item.added",
        "response_id": rid,
        "output_index": 0,
        "item": {"id": item_id, "type": "message", "role": "assistant", "status": "in_progress"},
    })
    await ws.send_json({
        "type": "response.content_part.added",
        "response_id": rid,
        "item_id": item_id,
        "output_index": 0,
        "content_index": 0,
        "part": {"type": "audio", "transcript": ""} if want_audio else {"type": "text", "text": ""},
    })

    loop = asyncio.get_running_loop()
    instructions = state.get("instructions") or LLM_SYSTEM
    t_start = time.time()

    task_q = asyncio.Queue()
    sender = asyncio.create_task(_audio_sender(ws, rid, item_id, task_q, state)) if want_audio else None

    text = ""
    first_txt = None
    truncated = False
    llm_error = None
    used_model = None

    base_model = (state.get("llm_model") or LLM_MODEL).strip()
    if base_model.lower() == "auto":
        # 不写死：取偏好顺序里网关当下真实可用的几个，逐个试
        try:
            avail = set(_list_llm_models())
        except Exception:  # noqa: BLE001
            avail = set()
        models = [m for m in LLM_PREFER if not avail or m in avail][:3] or list(LLM_PREFER)
    else:
        models = [base_model]
    for cand in (state.get("llm_fallback"), LLM_FALLBACK_MODEL):
        if cand and cand.strip() and cand.strip() not in models:
            models.append(cand.strip())

    # 逐个模型尝试：主模型没吐出任何字（超时/报错/只有 reasoning 没有 content）就换备选。
    # 只在“这一次一个字都没发出去”时才重试，避免把两段回答拼在一起。
    asked_time = any(k in (last_user_text(history)) for k in _ASK_TIME)

    async def _emit(chunk):
        """成句发送：先清洗编造的时间，再同时发 audio_transcript/text 两个事件 + 排 TTS"""
        nonlocal text, first_txt, truncated
        chunk = (chunk or "").strip()
        if not chunk or state.get("cancel"):
            return
        if first_txt is None:
            first_txt = int((time.time() - t_start) * 1000)
        room = MAX_REPLY_CHARS - len(text)
        if room <= 0:
            truncated = True
            return
        if len(chunk) > room:
            chunk = chunk[:room]
            truncated = True
        text += chunk
        await ws.send_json({
            "type": "response.audio_transcript.delta",
            "response_id": rid, "item_id": item_id,
            "output_index": 0, "content_index": 0, "delta": chunk,
        })
        await ws.send_json({
            "type": "response.text.delta",
            "response_id": rid, "item_id": item_id,
            "output_index": 0, "content_index": 0, "delta": chunk,
        })
        if sender:
            task_q.put_nowait(asyncio.create_task(asyncio.to_thread(_tts_pcm, chunk)))

    for attempt, model in enumerate(models):
        print(f"[llm] 尝试 #{attempt + 1} 模型 {model}", flush=True)
        q = asyncio.Queue()
        start_len = len(text)
        worker = asyncio.create_task(
            asyncio.to_thread(_llm_stream, list(history), instructions, q, loop, model)
        )
        buf = ""
        try:
            while True:
                kind, payload = await q.get()
                if kind == "delta":
                    buf += payload
                    sentences, buf = _pop_sentences(buf)
                    # 一句一长串没有标点：攒到 60 字就在逗号处切开先发，别让客户端干等
                    while len(buf) > 60:
                        cut = max(buf.rfind("，", 0, 60), buf.rfind(",", 0, 60))
                        if cut < 10:
                            break
                        sentences.append(buf[:cut + 1])
                        buf = buf[cut + 1:]
                    for sent in sentences:
                        await _emit(_scrub_time(sent, asked_time))
                    if truncated:
                        break
                elif kind == "error":
                    llm_error = payload
                    print(f"[llm] {model} 失败：{str(payload)[:200]}", flush=True)
                    break
                else:  # end
                    await _emit(_scrub_time(buf, asked_time))
                    break
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

        if len(text) > start_len:
            used_model = model
            llm_error = None
            break
        if attempt + 1 < len(models):
            llm_error = llm_error or "模型没有返回任何文本（可能只给了 reasoning）"
            continue

    # 所有模型都没答上来 → 用兜底话术，保证客户端一定听到回应
    # 但被 response.cancel 取消时不要再补话，直接按 cancelled 收尾
    if not text.strip() and not state.get("cancel"):
        used_model = "fallback_text"
        text = FALLBACK_TEXT
        first_txt = first_txt or int((time.time() - t_start) * 1000)
        await ws.send_json({
            "type": "response.audio_transcript.delta",
            "response_id": rid, "item_id": item_id,
            "output_index": 0, "content_index": 0, "delta": text,
        })
        await ws.send_json({
            "type": "response.text.delta",
            "response_id": rid, "item_id": item_id,
            "output_index": 0, "content_index": 0, "delta": text,
        })
        if sender:
            task_q.put_nowait(asyncio.create_task(asyncio.to_thread(_tts_pcm, text)))

    if sender:
        task_q.put_nowait(None)
    try:
        audio_bytes = await sender if sender else 0
    except Exception as e:  # noqa: BLE001
        print(f"[reply] audio_sender 异常 {type(e).__name__}: {str(e)[:200]}", flush=True)
        audio_bytes = 0

    if llm_error:
        await ws.send_json({
            "type": "error",
            "error": {"message": f"模型调用失败：{llm_error}", "param": "response"},
        })

    text = text.strip()
    if text:
        history.append({"role": "assistant", "content": text})
        _stats["replies"] += 1
        _stats["reply_chars"] += len(text)
    _stats["llm_ms"].append(int((time.time() - t_start) * 1000))

    cancelled = bool(state.get("cancel"))
    print(f"[reply] 收尾 cancelled={cancelled} chars={len(text)} audio={audio_bytes}", flush=True)
    if want_audio and not cancelled:
        await ws.send_json({"type": "response.audio.done", "response_id": rid, "item_id": item_id})
    # 官方协议里每个 added 都对应一个 done，客户端（尤其是官方 SDK）会等这几个
    await ws.send_json({
        "type": "response.audio_transcript.done",
        "response_id": rid, "item_id": item_id,
        "output_index": 0, "content_index": 0, "transcript": text,
    })
    await ws.send_json({
        "type": "response.content_part.done",
        "response_id": rid, "item_id": item_id, "output_index": 0, "content_index": 0,
        "part": {"type": "audio", "transcript": text},
    })
    await ws.send_json({
        "type": "response.output_item.done",
        "response_id": rid, "output_index": 0,
        "item": {"id": item_id, "type": "message", "role": "assistant", "status": "completed",
                 "content": [{"type": "audio", "transcript": text}]},
    })
    await ws.send_json({
        "type": "response.done",
        "response": {
            "id": rid,
            "object": "realtime.response",
            "status": "cancelled" if cancelled else ("completed" if text else "failed"),
            "status_details": None if text else {"type": "error", "error": {"message": "没有生成任何文本"}},
            "output": [{
                "id": item_id, "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "audio", "transcript": text}],
            }],
            "usage": {
                "total_tokens": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                # 自用字段：排查「到底有没有回话」
                "reply_chars": len(text),
                "first_text_ms": first_txt,
                "audio_bytes": audio_bytes,
                "truncated": truncated,
                "trigger": trigger,
                "model": used_model,
            },
        },
    })


async def _run_reply(ws, state, trigger):
    try:
        await _respond(ws, state, trigger)
    except Exception as e:  # noqa: BLE001
        try:
            await ws.send_json({"type": "error", "error": {"message": f"回答失败：{str(e)[:200]}"}})
        except Exception:  # noqa: BLE001
            pass
    finally:
        state["running"] = False
        state["cancel"] = False
        pend = state.get("pending")
        state["pending"] = None
        if pend:
            _schedule_reply(ws, state, pend)


def _schedule_reply(ws, state, trigger):
    """回答调度：同一时刻只跑一个回合；期间来的新触发不打断，标记 pending 在本轮
    结束后补一轮。

    为什么不再用「取消旧回合」：取消的回合已经发过 response.created，却没有
    response.done，客户端会永远停在「等回答」状态 —— 这正是“发出去没人回答”的根因。
    """
    if not AUTO_REPLY and trigger in ("auto", "endpoint", "commit"):
        return
    if trigger in ("auto", "endpoint", "commit") and state.get("turn_detection") is None:
        return                      # 手动模式：只认 response.create
    if state.get("running"):
        state["pending"] = trigger
        return
    old_timer = state.get("timer")
    if old_timer and not old_timer.done():
        old_timer.cancel()          # 又有新语音进来，先别答，重新计时
    state["timer"] = asyncio.create_task(_delayed_reply(ws, state, trigger))


async def _delayed_reply(ws, state, trigger):
    try:
        await asyncio.sleep(AUTO_REPLY_DELAY)
    except asyncio.CancelledError:
        return
    if state.get("running"):
        state["pending"] = trigger
        return
    state["running"] = True
    state["reply_task"] = asyncio.create_task(_run_reply(ws, state, trigger))


# ---------------------------------------------------------------- WebSocket
@app.get("/v1/models")
def models():
    """可用模型清单（透传网关），客户端据此挑 LLM 模型。"""
    try:
        ids = _list_llm_models()
    except Exception as e:  # noqa: BLE001
        return {"object": "list", "data": [], "error": str(e)}
    return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "litellm"} for i in ids]}


@app.websocket("/v1/realtime")
async def realtime(
    ws: WebSocket,
    model: str = Query(default="realtime-asr"),
    llm_model: str = Query(default=""),
    llm_fallback: str = Query(default=""),
    api_key: str = Query(default=""),
):
    global _active
    # 鉴权：query 里的 api_key，或 Authorization: Bearer（浏览器 WS 无法自定义头）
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
    # 会话级模型：?llm_model= 优先；有的客户端把模型名塞在 ?model= 里（不是 ASR 名就当 LLM 用）
    _m = model.strip()
    _pick = llm_model.strip() or ("" if _m in ("", "realtime-asr", MODEL_NAME, "auto") else _m)
    state = {
        "llm_model": _pick or LLM_MODEL,
        "llm_fallback": llm_fallback.strip(),
        "history": [],
        "instructions": None,
        "modalities_audio": True,
        "reply_task": None,
        "running": False,      # 是否有一个回答回合正在跑
        "pending": None,       # 回合期间攒下的触发，本轮结束后补答
        "cancel": False,       # 收到 response.cancel：当前回合立刻收尾
        "speaking": False,     # 供 server_vad 事件用：现在是不是在说话
        # 默认 server_vad：静音 AUTO_REPLY_DELAY 秒就认为这一轮说完。客户端传 null = 手动模式
        "turn_detection": {
            "type": "server_vad",
            "silence_duration_ms": int(AUTO_REPLY_DELAY * 1000),
            "threshold": 0.5,
            "prefix_padding_ms": 300,
        },
    }

    await ws.send_json({
        "type": "session.created",
        "session": {
            "id": "sess_%d" % int(time.time() * 1000),
            "model": MODEL_NAME,
            "llm_model": state["llm_model"],
            "sample_rate": SR,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "voice": TTS_VOICE,
            "instructions": LLM_SYSTEM,
            "modalities": ["text", "audio"] if REPLY_AUDIO else ["text"],
            "object": "realtime.session",
            "turn_detection": state["turn_detection"],
            "input_audio_transcription": {"model": "sensevoice-asr", "language": "zh"},
            "temperature": 0.8,
            "max_response_output_tokens": MAX_REPLY_CHARS,
            "tools": [],
            "tool_choice": "auto",
        },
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

            # ---------------- 音频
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
                if state["turn_detection"] and not state["speaking"]:
                    state["speaking"] = True
                    await ws.send_json({
                        "type": "input_audio_buffer.speech_started",
                        "item_id": item_id,
                        "audio_start_ms": int(_stats["audio_sec"] * 1000),
                    })
                chunk_sec = samples.size / SR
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

                # 端点检测：一句话说完了 → completed → 交给模型回答
                if _recognizer.is_endpoint(stream):
                    if last_text:
                        await ws.send_json({
                            "type": "conversation.item.input_audio_transcription.completed",
                            "item_id": item_id,
                            "content_index": 0,
                            "transcript": last_text,
                        })
                        state["history"].append({"role": "user", "content": last_text})
                        if state["turn_detection"] and state["speaking"]:
                            state["speaking"] = False
                            await ws.send_json({
                                "type": "input_audio_buffer.speech_stopped",
                                "item_id": item_id,
                                "audio_end_ms": int(_stats["audio_sec"] * 1000),
                            })
                        await ws.send_json({"type": "input_audio_buffer.committed", "item_id": item_id})
                        _schedule_reply(ws, state, "endpoint")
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
                    state["history"].append({"role": "user", "content": last_text})
                _recognizer.reset(stream)
                last_text = ""
                item_id = "item_%d" % int(time.time() * 1000)
                await ws.send_json({"type": "input_audio_buffer.committed"})
                if state["history"]:
                    _schedule_reply(ws, state, "commit")

            elif typ == "input_audio_buffer.clear":
                _recognizer.reset(stream)
                last_text = ""
                await ws.send_json({"type": "input_audio_buffer.cleared"})

            # ---------------- 会话与文本
            elif typ == "session.update":
                sess = ev.get("session") or {}
                state["instructions"] = sess.get("instructions") or state["instructions"]
                _new_model = (sess.get("llm_model") or sess.get("model") or "").strip()
                if _new_model and _new_model not in ("realtime-asr", MODEL_NAME):
                    state["llm_model"] = _new_model
                mods = sess.get("modalities") or sess.get("output_modalities") or []
                if mods:
                    state["modalities_audio"] = "audio" in mods
                if "turn_detection" in sess:
                    # null 就是手动模式（客户端自己发 response.create），官方就是这么定义的
                    td = sess.get("turn_detection")
                    state["turn_detection"] = td if isinstance(td, dict) else None
                sess["llm_model"] = state["llm_model"]
                sess.setdefault("turn_detection", state["turn_detection"])
                await ws.send_json({"type": "session.updated", "session": sess})

            elif typ == "conversation.item.create":
                item = ev.get("item") or {}
                texts = []
                for part in item.get("content") or []:
                    if part.get("type") in ("input_text", "text") and part.get("text"):
                        texts.append(part["text"])
                if texts:
                    state["history"].append(
                        {"role": item.get("role", "user"), "content": " ".join(texts)}
                    )
                await ws.send_json({"type": "conversation.item.created", "item": item})

            elif typ == "response.cancel":
                if state.get("running"):
                    state["cancel"] = True       # 当前回合在下一个分片处收尾，发 status=cancelled
                    print("[cancel] 收到 response.cancel，标记取消", flush=True)
                else:
                    await ws.send_json({"type": "error", "error": {
                        "type": "invalid_request_error",
                        "message": "当前没有正在进行的回答，无法取消", "param": "response.cancel"}})

            elif typ == "response.create":
                _schedule_reply(ws, state, "response.create")

            elif typ == "conversation.item.truncate":
                await ws.send_json({"type": "conversation.item.truncated",
                                    "item_id": (ev.get("item_id") or "")})
            elif typ == "conversation.item.delete":
                await ws.send_json({"type": "conversation.item.deleted",
                                    "item_id": (ev.get("item_id") or "")})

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
        rt = state.get("reply_task")
        if rt and not rt.done():
            rt.cancel()
        _active -= 1
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    import uvicorn

    load_recognizer()  # 启动即加载，避免首个连接等 3.5s
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8801")), log_level="info")
