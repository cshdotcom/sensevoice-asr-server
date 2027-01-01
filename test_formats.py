#!/usr/bin/env python3
"""经 LiteLLM 网关（用户真实路径）逐一测手机常见音频格式，并顺带量 RTF。"""
import glob, json, os, time, urllib.error, urllib.request

env = {}
for line in open("/mnt/4sd/litellm/litellm.env", encoding="utf-8", errors="ignore"):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
MK = env["LITELLM_MASTER_KEY"]
URL = "http://127.0.0.1:8901/v1/audio/transcriptions"
D = "/mnt/4sd/sensevoice/test/fmt"


def probe_dur(p):
    return 0.0          # 宿主没有 ffprobe；时长改用服务端返回的 usage.seconds


def upload(path):
    b = "----x"
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{os.path.basename(path)}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + open(path, "rb").read() + \
           f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nsensevoice-asr\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "multipart/form-data; boundary=" + b,
        "Authorization": "Bearer " + MK})
    t0 = time.time()
    try:
        j = json.loads(urllib.request.urlopen(req, timeout=180).read().decode())
        dur = ((j.get("usage") or {}).get("seconds")) or j.get("duration") or 0
        return "OK", round(time.time() - t0, 2), (j.get("text") or "")[:40], dur
    except urllib.error.HTTPError as e:
        msg = e.read().decode()
        try:
            msg = json.loads(msg)["error"]["message"]
        except Exception:
            pass
        return "HTTP%d" % e.code, round(time.time() - t0, 2), msg[:110], 0
    except Exception as e:
        return "ERR", round(time.time() - t0, 2), repr(e)[:110], 0


print("=== 经网关 /v1/audio/transcriptions 逐格式实测 ===", flush=True)
print(f"{'文件':<14}{'结果':>8}{'耗时s':>7}{'音频s':>7}  RTF   文本/错误", flush=True)
for p in sorted(glob.glob(D + "/*")):
    if p.endswith(".tgz"):
        continue
    st, sec, txt, dur = upload(p)
    rtf = round(sec / dur, 2) if dur else "-"
    print(f"{os.path.basename(p):<14}{st:>8}{sec:>7.2f}{dur:>7.2f}  {str(rtf):<5} {txt}", flush=True)

print("\n=== 单路连续 3 次（看实时性/稳定性）===", flush=True)
for i in range(3):
    st, sec, txt, dur = upload(D + "/base.mp3")
    print(f"#{i+1} {st} {sec}s (音频{dur}s, RTF {round(sec/dur,2) if dur else '-'}) {txt}", flush=True)
