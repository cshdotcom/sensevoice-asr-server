#!/usr/bin/env python3
"""实时对话全链路测试（ASR → LLM → TTS 回放）

用法：
  BRIDGE_API_KEY=xxx python test_realtime_dialog.py <ws_url> <wav> [pace|fast] [text|audio]

检查四件事：
  1. 转写：conversation.item.input_audio_transcription.* 有没有出字
  2. 回答：response.audio_transcript.delta / response.text.delta 有没有内容（不是空）
  3. 语音：response.audio.delta 累计多少字节，按 24k/16bit 算出秒数
  4. 收尾：response.done 的 status / usage 字段
"""
import asyncio
import base64
import json
import os
import sys
import time
import wave

import websockets

SR = 16000
CHUNK_SEC = 0.32


def load_wav(path):
    with wave.open(path, "rb") as f:
        assert f.getframerate() == SR, f"采样率 {f.getframerate()}（要 16k）"
        assert f.getnchannels() == 1, f"声道 {f.getnchannels()}（要单声道）"
        return f.readframes(f.getnframes())


async def main():
    url = sys.argv[1]
    if "api_key=" not in url:
        k = os.environ.get("BRIDGE_API_KEY", "")
        if k:
            url += ("&" if "?" in url else "?") + "api_key=" + k
    wav = sys.argv[2]
    pace = sys.argv[3] if len(sys.argv) > 3 else "pace"
    modality = sys.argv[4] if len(sys.argv) > 4 else "audio"

    pcm = load_wav(wav)
    dur = len(pcm) / 2 / SR
    n = int(CHUNK_SEC * SR) * 2

    events = []
    done = asyncio.Event()

    async def recv_loop(ws):
        try:
            async for m in ws:
                events.append((time.time(), json.loads(m)))
        except Exception:  # noqa: BLE001
            pass
        finally:
            done.set()

    # 网关（LiteLLM）只认 Authorization: Bearer，query 里的 api_key 会被 403
    bearer = os.environ.get("AUTH_BEARER", "")
    hdrs = {"OpenAI-Beta": "realtime=v1"}
    if bearer:
        hdrs["Authorization"] = "Bearer " + bearer
    async with websockets.connect(url, max_size=None, ping_interval=20,
                                  additional_headers=hdrs) as ws:
        rt = asyncio.create_task(recv_loop(ws))
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {"modalities": [modality] if modality == "text" else ["text", "audio"],
                        "instructions": "用一句话回答。",
                        # 想让这个回合换模型：LLM_OVERRIDE=模型名（经网关也能生效，走消息体不被网关吞掉）
                        **({"model": os.environ["LLM_OVERRIDE"]} if os.environ.get("LLM_OVERRIDE") else {})},
        }))
        t0 = time.time()
        sent = 0
        for i in range(0, len(pcm), n):
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm[i:i + n]).decode(),
            }))
            sent += 1
            if pace == "pace":
                delay = t0 + sent * CHUNK_SEC - time.time()
                if delay > 0:
                    await asyncio.sleep(delay)
        push_done = time.time()
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        # 等 response.done（最多 45s），没有就报出来
        deadline = time.time() + 45
        while time.time() < deadline:
            if any(ev.get("type") == "response.done" for _, ev in events):
                break
            await asyncio.sleep(0.2)
        await asyncio.sleep(0.5)
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass
        rt.cancel()

    types = {}
    asr = ""
    reply = ""
    audio = bytearray()
    done_ev = None
    errs = []
    for t, ev in events:
        ty = ev.get("type", "?")
        types[ty] = types.get(ty, 0) + 1
        if ty == "conversation.item.input_audio_transcription.delta":
            asr += ev.get("delta", "")
        elif ty == "conversation.item.input_audio_transcription.completed":
            asr = ev.get("transcript", asr)
        elif ty == "response.audio_transcript.delta":
            reply += ev.get("delta", "")
        elif ty == "response.audio.delta":
            audio += base64.b64decode(ev.get("delta", ""))
        elif ty == "response.done":
            done_ev = ev
        elif ty == "error":
            errs.append(ev)

    print(f"音频 {dur:.2f}s / 推 {sent} 块 / 推完 {(push_done - t0):.2f}s / 模式 {pace} / 模态 {modality}")
    print("事件统计:", types)
    print(f"转写: 「{asr.strip() or '(空)'}」")
    print(f"回答: 「{reply.strip() or '(空)'}」  字数 {len(reply.strip())}")
    print(f"语音: {len(audio)} 字节 ≈ {len(audio) / 48000:.2f}s（24k/16bit 单声道）")
    if done_ev:
        print("response.done:", json.dumps(done_ev.get("response", {}).get("usage", {}), ensure_ascii=False))
    else:
        print("!! 没收到 response.done —— 客户端会一直等（这就是“没人回答”的现象）")
    for e in errs[:5]:
        print("错误:", json.dumps(e, ensure_ascii=False)[:300])

    ok = bool(reply.strip()) and done_ev is not None
    print("\n判定:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


asyncio.run(main())
