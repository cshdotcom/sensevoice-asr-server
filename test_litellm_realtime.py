#!/usr/bin/env python3
"""经 LiteLLM 网关打 /v1/realtime 的最小探针

用法：KEY=sk-xxx python lgw_test.py ws://litellm:4000/v1/realtime [/st/all.wav]
判定：能收到 session.created / delta 就算网关转发通了；收到 error 打印出来。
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
CHUNK = int(0.32 * SR) * 2  # 字节


def connect_kwargs(key):
    hdr = {"Authorization": f"Bearer {key}"} if key else {}
    if not hdr:
        return {}
    # websockets 14 起改名 additional_headers，旧版是 extra_headers
    return {"additional_headers": hdr, "_alt": {"extra_headers": hdr}}


async def main():
    url = sys.argv[1]
    wav = sys.argv[2] if len(sys.argv) > 2 else "/st/all.wav"
    key = os.environ.get("KEY", "")
    if "?" not in url:
        url += "?model=realtime-asr"

    with wave.open(wav, "rb") as f:
        pcm = f.readframes(f.getnframes())
    dur = len(pcm) / 2 / SR

    kw = connect_kwargs(key)
    alt = kw.pop("_alt", {})
    try:
        ws = await websockets.connect(url, max_size=None, **kw)
    except TypeError:
        ws = await websockets.connect(url, max_size=None, **alt)

    msgs = []
    t0 = time.time()

    async def recv():
        try:
            async for m in ws:
                msgs.append((round(time.time() - t0, 2), json.loads(m)))
        except Exception:  # noqa: BLE001
            pass

    task = asyncio.create_task(recv())
    try:
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {"input_audio_format": "pcm16", "modalities": ["text"]},
        }))
    except Exception as e:  # noqa: BLE001
        print("session.update 发送失败:", type(e).__name__, e)

    sent = 0
    for i in range(0, len(pcm), CHUNK):
        try:
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm[i:i + CHUNK]).decode(),
            }))
            sent += 1
        except Exception as e:  # noqa: BLE001
            print("推流中断:", type(e).__name__, e)
            break
    print(f"音频 {dur:.2f}s / 推了 {sent} 块 / 耗时 {time.time()-t0:.2f}s")

    try:
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
    except Exception as e:  # noqa: BLE001
        print("commit 失败:", type(e).__name__, e)

    await asyncio.sleep(6)
    try:
        await ws.close()
    except Exception:  # noqa: BLE001
        pass
    task.cancel()

    types = {}
    text = ""
    errs = []
    for t, ev in msgs:
        ty = ev.get("type", "?")
        types[ty] = types.get(ty, 0) + 1
        if ty.endswith(".delta"):
            text += ev.get("delta", "")
        elif ty.endswith(".completed"):
            text += ev.get("transcript", "") + " "
        elif ty == "error":
            errs.append(ev)
    print("收到消息类型:", types or "无")
    print("文本:", text.strip() or "(空)")
    for e in errs[:3]:
        print("错误:", json.dumps(e, ensure_ascii=False)[:300])


asyncio.run(main())
