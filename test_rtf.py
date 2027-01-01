#!/usr/bin/env python3
"""真实 RTF 测量：三段内容不同（不会命中任何缓存），串行 + 并发各一轮。

用途：回答"能不能实时"。RTF<1 表示处理快于音频本身时长，>1 表示比实时慢。
"""
import glob, json, os, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

env = {}
for line in open("/mnt/4sd/litellm/litellm.env", encoding="utf-8", errors="ignore"):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
MK = env["LITELLM_MASTER_KEY"]
URL = "http://127.0.0.1:8901/v1/audio/transcriptions"
D = "/mnt/4sd/sensevoice/test/three"


def upload(path):
    b = "----y"
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{os.path.basename(path)}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + open(path, "rb").read() + \
           f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nsensevoice-asr\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "multipart/form-data; boundary=" + b, "Authorization": "Bearer " + MK})
    t0 = time.time()
    try:
        j = json.loads(urllib.request.urlopen(req, timeout=180).read().decode())
        dur = ((j.get("usage") or {}).get("seconds")) or 0
        return round(time.time() - t0, 2), dur, (j.get("text") or "")[:26]
    except Exception as e:
        return round(time.time() - t0, 2), 0, "ERR " + repr(e)[:60]


files = sorted(glob.glob(D + "/t*.mp3"))
print("=== 串行（每段内容不同）===", flush=True)
for p in files:
    sec, dur, txt = upload(p)
    print(f"{os.path.basename(p)} 耗时{sec:>5}s 音频{dur:>5}s RTF {round(sec/dur,2) if dur else '-':<5} {txt}", flush=True)

print("=== 再串行一次（同文件，看是否命中缓存）===", flush=True)
for p in files:
    sec, dur, txt = upload(p)
    print(f"{os.path.basename(p)} 耗时{sec:>5}s 音频{dur:>5}s RTF {round(sec/dur,2) if dur else '-':<5}", flush=True)

print("=== 3 路并发（内容不同）===", flush=True)
t0 = time.time()
with ThreadPoolExecutor(3) as ex:
    rs = list(ex.map(upload, files))
print("各条:", rs, "总", round(time.time() - t0, 2), "s", flush=True)
