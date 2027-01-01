#!/usr/bin/env python3
"""确认网关缓存是否以「音频内容」为 key，而不是只看文件名/参数。"""
import json, os, shutil, time, urllib.error, urllib.request

env = {}
for line in open("/mnt/4sd/litellm/litellm.env", encoding="utf-8", errors="ignore"):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
MK = env["LITELLM_MASTER_KEY"]
URL = "http://127.0.0.1:8901/v1/audio/transcriptions"
D = "/mnt/4sd/sensevoice/test/three"


def upload(path, fname=None):
    b = "----z"
    fname = fname or os.path.basename(path)
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{fname}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + open(path, "rb").read() + \
           f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nsensevoice-asr\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "multipart/form-data; boundary=" + b, "Authorization": "Bearer " + MK})
    t0 = time.time()
    try:
        j = json.loads(urllib.request.urlopen(req, timeout=180).read().decode())
        return round(time.time() - t0, 2), (j.get("text") or "")[:30]
    except Exception as e:
        return round(time.time() - t0, 2), "ERR " + repr(e)[:60]


print("== 1) 同内容同文件名（应命中缓存）==", flush=True)
print(upload(D + "/t1.mp3"), flush=True)
print(upload(D + "/t1.mp3"), flush=True)

print("== 2) 换内容、沿用同一文件名 t1.mp3（若返回第二段文本=没串味）==", flush=True)
same_name = "/tmp/t1_as_t2.mp3"
shutil.copy(D + "/t2.mp3", same_name)
print("  t2 内容冒充 t1.mp3 ->", upload(same_name, "t1.mp3"), flush=True)

print("== 3) 同内容换文件名（看是否按内容命中）==", flush=True)
print("  t3 改名 uploaded.mp3 ->", upload(D + "/t3.mp3", "uploaded.mp3"), flush=True)

print("== 4) 全新内容（必然真实推理）==", flush=True)
print("  t2 原名 ->", upload(D + "/t2.mp3"), flush=True)
