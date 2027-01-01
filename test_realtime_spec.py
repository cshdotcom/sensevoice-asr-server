#!/usr/bin/env python3
"""OpenAI Realtime 协议一致性探针（自建服务专用）

跑三件事：
  1) 会话对象字段：session.created 里 object / turn_detection / input_audio_transcription
  2) 一个完整回合的事件顺序：response.created → output_item.added → content_part.added
     → audio.delta* → audio_transcript.done → content_part.done → output_item.done → response.done
  3) 两种控制语义：turn_detection=null 时不自作主张回答（只认 response.create）；
     response.cancel 之后这一回合以 status=cancelled 收尾

用法：
  BRIDGE_API_KEY=xxx python test_realtime_spec.py ws://127.0.0.1:8801/v1/realtime /st/all.wav
  AUTH_BEARER=sk-xxx python test_realtime_spec.py 'ws://litellm:4000/v1/realtime?model=realtime-asr' /st/all.wav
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
CHUNK_SEC = 0.032


def load_wav(path):
    with wave.open(path, "rb") as f:
        assert f.getframerate() == SR, f"采样率 {f.getframerate()}（要 16k）"
        assert f.getnchannels() == 1, f"声道 {f.getnchannels()}（要单声道）"
        return f.readframes(f.getnframes())


def connect_kwargs():
    hdrs = {"OpenAI-Beta": "realtime=v1"}
    if os.environ.get("AUTH_BEARER"):
        hdrs["Authorization"] = "Bearer " + os.environ["AUTH_BEARER"]
    return hdrs


def with_key(url):
    if "api_key=" in url or os.environ.get("AUTH_BEARER"):
        return url
    k = os.environ.get("BRIDGE_API_KEY", "")
    if k:
        url += ("&" if "?" in url else "?") + "api_key=" + k
    return url


async def push_audio(ws, pcm, pace=True):
    n = int(CHUNK_SEC * SR) * 2
    for i in range(0, len(pcm), n):
        await ws.send(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm[i:i + n]).decode(),
        }))
        if pace:
            await asyncio.sleep(CHUNK_SEC)


async def collect(ws, seconds, stop_on_done=True):
    """收 seconds 秒事件，遇到 response.done 且有文本就提前返回。"""
    evs = []
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, deadline - time.time()))
        except asyncio.TimeoutError:
            break
        ev = json.loads(raw)
        evs.append(ev)
        if stop_on_done and ev.get("type") == "response.done":
            break
    return evs


async def case_session(url):
    async with websockets.connect(with_key(url), max_size=None,
                                  additional_headers=connect_kwargs()) as ws:
        ev = json.loads(await ws.recv())
        sess = ev.get("session", {})
        need = ["object", "turn_detection", "input_audio_transcription", "modalities", "voice"]
        miss = [k for k in need if k not in sess]
        ok = ev.get("type") == "session.created" and not miss
        print(f"[1] session.created 字段  {'PASS' if ok else 'FAIL'}"
              f"  缺字段={miss or '无'}  turn_detection={sess.get('turn_detection')}")
        return ok


async def case_turn(url, wav):
    pcm = load_wav(wav)
    async with websockets.connect(with_key(url), max_size=None,
                                  additional_headers=connect_kwargs()) as ws:
        await ws.recv()
        await ws.send(json.dumps({"type": "session.update",
                                  "session": {"modalities": ["text", "audio"]}}))
        evs = await collect(ws, 5, stop_on_done=False)   # 吃 session.updated + 少量事件
        await push_audio(ws, pcm, pace=False)
        evs += await collect(ws, 40)
        types = [e.get("type") for e in evs]
        tail = evs[evs.index(next(e for e in evs if e.get("type") == "response.created")):] \
            if "response.created" in [e.get("type") for e in evs] else evs
        order = ["response.created", "response.output_item.added", "response.content_part.added",
                 "response.audio.delta", "response.audio_transcript.done",
                 "response.content_part.done", "response.output_item.done", "response.done"]
        tt = [e.get("type") for e in tail]
        pos = -1
        ok_order = True
        for name in order:
            try:
                pos = tt.index(name, pos + 1)
            except ValueError:
                ok_order = False
                break
        done = next((e for e in tail if e.get("type") == "response.done"), {})
        status = (done.get("response") or {}).get("status")
        text = ((done.get("response") or {}).get("output") or [{}])[0].get("content", [{}])[0].get("transcript")
        ok = ok_order and status == "completed" and bool(text)
        print(f"[2] 回合事件顺序  {'PASS' if ok else 'FAIL'}"
              f"  status={status}  文本={text!r}  事件={tt}")
        return ok


async def case_manual(url, wav):
    """turn_detection=null：不自动答；收到 response.create 才答。"""
    pcm = load_wav(wav)[: SR * 2 * 3]        # 取前 3 秒，够触发端点
    async with websockets.connect(with_key(url), max_size=None,
                                  additional_headers=connect_kwargs()) as ws:
        await ws.recv()
        await ws.send(json.dumps({"type": "session.update",
                                  "session": {"turn_detection": None, "modalities": ["text"]}}))
        await collect(ws, 3, stop_on_done=False)
        await push_audio(ws, pcm, pace=False)
        early = await collect(ws, 4)
        auto = any(e.get("type") == "response.created" for e in early)
        await ws.send(json.dumps({"type": "response.create"}))
        after = await collect(ws, 30)
        got = any(e.get("type") == "response.done" for e in after)
        ok = (not auto) and got
        print(f"[3] 手动模式(turn_detection=null)  {'PASS' if ok else 'FAIL'}"
              f"  自动开答={auto}  手动开答={got}")
        return ok


async def case_cancel(url, wav):
    """答到一半 response.cancel → 本回合 status=cancelled。"""
    pcm = load_wav(wav)
    async with websockets.connect(with_key(url), max_size=None,
                                  additional_headers=connect_kwargs()) as ws:
        await ws.recv()
        await ws.send(json.dumps({"type": "session.update",
                                  "session": {"modalities": ["text", "audio"]}}))
        await collect(ws, 3, stop_on_done=False)
        await push_audio(ws, pcm, pace=False)
        # 等 response.created 后立刻取消
        deadline = time.time() + 20
        while time.time() < deadline:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=25))
            if ev.get("type") == "response.created":
                break
        await ws.send(json.dumps({"type": "response.cancel"}))
        # 端点可能连着触发好几个回合，取消作用在“当前在跑”的那个上；
        # 只要取消之后收到 status=cancelled 的 response.done 就算生效。
        statuses = []
        errors = []
        deadline = time.time() + 25
        while time.time() < deadline:
            try:
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=max(0.1, deadline - time.time())))
            except asyncio.TimeoutError:
                break
            if ev.get("type") == "response.done":
                statuses.append((ev.get("response") or {}).get("status"))
                if "cancelled" in statuses:
                    break
            elif ev.get("type") == "error":
                errors.append((ev.get("error") or {}).get("message", ""))
                if "取消" in errors[-1]:
                    break
        # 官方语义两种都合法：正取消 → status=cancelled；此刻没有在跑的回合 → error
        ok = ("cancelled" in statuses) or any("取消" in e for e in errors)
        print(f"[4] response.cancel  {'PASS' if ok else 'FAIL'}"
              f"  done 状态序列={statuses}  错误={errors}")
        return ok


async def main():
    url = sys.argv[1]
    wav = sys.argv[2] if len(sys.argv) > 2 else "/st/all.wav"
    results = []
    results.append(await case_session(url))
    results.append(await case_turn(url, wav))
    results.append(await case_manual(url, wav))
    results.append(await case_cancel(url, wav))
    print("\n总判定:", "PASS" if all(results) else "FAIL",
          f"({sum(results)}/{len(results)})")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    asyncio.run(main())
