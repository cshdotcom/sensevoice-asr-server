#!/usr/bin/env python3
"""实时性实验：20s 语音切成 2s 块依次推送，量「能不能跟上说话速度」。

判定标准：
  单块处理耗时 < 块时长(2s) → 能跟上，可做伪实时（边说边出字）
  > 2s                     → 跟不上，只会越积越多，等于整段说完再出
"""
import glob, json, os, time, urllib.error, urllib.request

env = {}
for line in open("/mnt/4sd/litellm/litellm.env", encoding="utf-8", errors="ignore"):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
MK = env["LITELLM_MASTER_KEY"]
DIRECT = ""
for line in open("/mnt/4sd/sensevoice/.env", encoding="utf-8", errors="ignore"):
    if line.startswith("SENSEVOICE_API_KEY="):
        DIRECT = line.split("=", 1)[1].strip().strip('"')

URL_GW = "http://127.0.0.1:8901/v1/audio/transcriptions"
URL_SV = "http://127.0.0.1:8301/v1/audio/transcriptions"
D = "/mnt/4sd/sensevoice/test/chunks"


def post(url, key, path, with_model=False, ctype="audio/wav"):
    b = "----r"
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{os.path.basename(path)}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n").encode() + open(path, "rb").read()
    if with_model:
        body += f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nsensevoice-asr".encode()
    body += f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(url, data=body,
                                headers={"Content-Type": "multipart/form-data; boundary=" + b,
                                         "Authorization": "Bearer " + key})
    t0 = time.time()
    try:
        j = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())
        return round(time.time() - t0, 2), (j.get("text") or "").strip()
    except urllib.error.HTTPError as e:
        return round(time.time() - t0, 2), "HTTP%d %s" % (e.code, e.read().decode()[:60])
    except Exception as e:
        return round(time.time() - t0, 2), "ERR " + repr(e)[:60]


files = sorted(glob.glob(D + "/c*.wav"))
print(f"切片：{len(files)} 块 × 2s ≈ {len(files) * 2}s 音频", flush=True)
if not files:
    raise SystemExit("没有切片文件")

print("\n=== A. 整段 20s（对照：整段式延迟）===", flush=True)
sec, txt = post(URL_SV, DIRECT, D + "/all.wav")
print(f"  整段 20.28s -> 耗时 {sec}s，RTF {round(sec/20.28, 2)}，文本：{txt[:40]}", flush=True)

print("\n=== B. 2s 块串行推给 SenseVoice（模拟边说边传）===", flush=True)
print(f"{'块':<5}{'耗时s':>7}{'块长':>5}  {'跟得上':<7}文本", flush=True)
res = []
for i, p in enumerate(files):
    sec, txt = post(URL_SV, DIRECT, p)
    res.append(sec)
    print(f"c{i:<4}{sec:>7.2f}{2.0:>5.1f}  {'是' if sec < 2 else '否':<7}{txt[:40]}", flush=True)

print("\n=== C. 2s 块经网关（带 model 路由/限流/缓存）===", flush=True)
gw = []
for i, p in enumerate(files[:5]):
    sec, txt = post(URL_GW, MK, p, with_model=True)
    gw.append(sec)
    print(f"c{i} {sec}s {'跟得上' if sec < 2 else '跟不上'} | {txt[:34]}", flush=True)

avg = round(sum(res) / len(res), 2)
print("\n=== 结论 ===", flush=True)
print(f"直连平均单块耗时 {avg}s / 块长 2.0s → {'能跟上（伪实时可行）' if avg < 2 else '跟不上（必然累积延迟）'}", flush=True)
print(f"最小块耗时 {min(res)}s，最大 {max(res)}s；网关 5 块平均 {round(sum(gw)/len(gw),2)}s", flush=True)
print(f"整段 20s RTF {round(sec/20.28,2)} 仅作参考（退化到整句模式）", flush=True)
