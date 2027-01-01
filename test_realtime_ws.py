#!/usr/bin/env python3
"""实时转写 WS 客户端实测
================================================================================
测三件事：
  1. 首字延迟：从开始推流到收到第一个 delta 的毫秒数
  2. 跟不跟得上：按实时节奏（0.32s 音频 / 0.32s 推一次）推完，看有没有堆积
  3. 增量出字：delta 是否逐字追加，completed 是否在静音处断句

用法：
  python test_realtime_ws.py <ws_url> <wav> [pace|fast]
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
        assert f.getframerate() == SR, f"采样率 {f.getframerate()}"
        assert f.getnchannels() == 1, f"声道 {f.getnchannels()}"
        data = f.readframes(f.getnframes())
    return data  # 原始 PCM16LE


async def recv_loop(ws, events, done):
    try:
        async for m in ws:
            events.append((time.time(), json.loads(m)))
    except Exception:  # noqa: BLE001
        pass
    finally:
        done.set()


async def main():
    url = sys.argv[1]
    # key 从环境变量拼，避免命令行里嵌套引号被 shell 吃掉（踩过：403）
    if "api_key=" not in url:
        k = os.environ.get("BRIDGE_API_KEY", "")
        if k:
            url += ("&" if "?" in url else "?") + "api_key=" + k
    wav = sys.argv[2]
    pace = sys.argv[3] if len(sys.argv) > 3 else "pace"

    pcm = load_wav(wav)
    dur = len(pcm) / 2 / SR
    n = int(CHUNK_SEC * SR) * 2  # 字节数

    events = []
    done = asyncio.Event()

    async with websockets.connect(url, max_size=None, ping_interval=20) as ws:
        rt = asyncio.create_task(recv_loop(ws, events, done))
        t0 = time.time()
        sent = 0
        for i in range(0, len(pcm), n):
            chunk = pcm[i:i + n]
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(chunk).decode(),
            }))
            sent += 1
            if pace == "pace":
                # 按实时节奏推：第 k 块应在 k*0.32s 时刻发出
                target = t0 + sent * CHUNK_SEC
                delay = target - time.time()
                if delay > 0:
                    await asyncio.sleep(delay)

        push_done = time.time()
        # 收尾：commit 触发最后一句
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        await asyncio.sleep(1.5)
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            await asyncio.wait_for(rt, timeout=3)
        except Exception:  # noqa: BLE001
            pass

    # 统计
    first_delta = None
    deltas = []
    completed = []
    errors = []
    for t, ev in events:
        typ = ev.get("type", "")
        if typ.endswith(".delta"):
            if first_delta is None:
                first_delta = (t - t0) * 1000
            deltas.append((round(t - t0, 2), ev.get("delta", "")))
        elif typ.endswith(".completed"):
            completed.append(ev.get("transcript", ""))
        elif typ == "error":
            errors.append(ev)
    session = next((ev for _, ev in events if ev.get("type") == "session.created"), None)

    print(f"会话建立: {session}")
    print(f"音频 {dur:.2f}s，切片 {CHUNK_SEC}s，共 {sent} 块，模式 {pace}，"
          f"推完耗时 {(push_done - t0):.2f}s")
    print(f"**首字延迟 {first_delta:.0f} ms**" if first_delta else "首字延迟: 未出字")
    print(f"delta 事件 {len(deltas)} 条，completed {len(completed)} 句")
    print("\n增量出字（推流进度s → 新增文本）:")
    for a, d in deltas[:40]:
        print(f"  {a:>6.2f}s  +{d}")
    if len(deltas) > 40:
        print(f"  … 共 {len(deltas)} 条")
    print("\n断句结果:")
    for c in completed:
        print(f"  「{c}」")
    if errors:
        print("\n错误:")
        for e in errors:
            print(f"  {e}")

    total = " ".join(completed) if completed else "".join(d for _, d in deltas)
    print(f"\n最终全文：{total}")


if __name__ == "__main__":
    asyncio.run(main())
