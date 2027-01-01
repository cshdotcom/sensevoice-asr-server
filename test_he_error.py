#!/usr/bin/env python3
"""复测：HE-AAC 失败时的新错误信息是否可诊断（含大小、容器头、两条路径原因）。"""
import json, os, time, urllib.error, urllib.request

KEY = ""
for line in open("/mnt/4sd/sensevoice/.env", encoding="utf-8", errors="ignore"):
    if line.startswith("SENSEVOICE_API_KEY="):
        KEY = line.split("=", 1)[1].strip().strip('"')

URL = "http://127.0.0.1:8301/v1/audio/transcriptions"


def post(path):
    b = "----h"
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{os.path.basename(path)}\"\r\n"
            f"Content-Type: audio/octet-stream\r\n\r\n").encode() + open(path, "rb").read() + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "multipart/form-data; boundary=" + b, "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        j = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())
        return "OK %.2fs" % (time.time() - t0), (j.get("text") or "")[:40]
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            raw = json.loads(raw)["detail"]["error"]["message"]
        except Exception:
            try:
                raw = json.loads(raw)["error"]["message"]
            except Exception:
                pass
        return "HTTP%d" % e.code, raw[:400]


for f in ["/mnt/4sd/sensevoice/test/fmt/a_he.m4a", "/mnt/4sd/sensevoice/test/fmt/a_lc.m4a"]:
    st, msg = post(f)
    print(f"\n{os.path.basename(f)} -> {st}\n  {msg}", flush=True)

print("\n版本:", flush=True)
try:
    print(json.loads(urllib.request.urlopen("http://127.0.0.1:8301/healthz",
          timeout=5).read()) if False else urllib.request.urlopen(
          urllib.request.Request("http://127.0.0.1:8301/healthz",
          headers={"Authorization": "Bearer " + KEY}), timeout=5).read().decode()[:160], flush=True)
except Exception as e:
    print("healthz err", e, flush=True)
