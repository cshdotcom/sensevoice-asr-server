#!/usr/bin/env python3
"""整机抗压测试 v2：5 路并发 ASR 时，宝塔面板(8888)/网关(8901) 的响应延迟与 load。"""
import json, subprocess, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

SV = "http://127.0.0.1:8301"
KEY = ""
for line in open("/mnt/4sd/sensevoice/.env", encoding="utf-8", errors="ignore"):
    if line.startswith("SENSEVOICE_API_KEY="):
        KEY = line.split("=", 1)[1].strip().strip('"')
AUDIO = "/mnt/4sd/sensevoice/test/ok.mp3"
TARGETS = {"面板8888": "http://127.0.0.1:8888/", "网关8901": "http://127.0.0.1:8901/health/liveliness"}


def latency(url, timeout=20, key=None):
    h = {"Authorization": "Bearer " + key} if key else {}
    t0 = time.time()
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout)
        r.read(1000)
        return round((time.time() - t0) * 1000), r.status
    except urllib.error.HTTPError as e:      # 404 也算“面板活着”，照样记延迟
        return round((time.time() - t0) * 1000), e.code
    except Exception as e:
        return None, repr(e)[:50]


def asr(i):
    b = "----bench"
    data = open(AUDIO, "rb").read()
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a{i}.mp3\"\r\n"
            f"Content-Type: audio/mpeg\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(SV + "/v1/audio/transcriptions", data=body,
                                 headers={"Content-Type": "multipart/form-data; boundary=" + b,
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        j = json.loads(urllib.request.urlopen(req, timeout=240).read().decode())
        return round(time.time() - t0, 1)
    except Exception as e:
        return "ERR " + repr(e)[:40]


def load1():
    return float(open("/proc/loadavg").read().split()[0])


def avail():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) // 1024


print("== 基线（无负载）==", flush=True)
print({k: latency(v) for k, v in TARGETS.items()}, "load", load1(), "avail", avail(), flush=True)
print({k: latency(v) for k, v in TARGETS.items()}, flush=True)

print("== 5 路并发 ASR（每 1.2s 探两个站点）==", flush=True)
samples, stop = [], threading.Event()


def poll():
    while not stop.is_set():
        samples.append(({k: latency(v, timeout=15)[0] for k, v in TARGETS.items()},
                        round(load1(), 2), avail()))
        time.sleep(1.2)


th = threading.Thread(target=poll, daemon=True)
th.start()
t0 = time.time()
with ThreadPoolExecutor(max_workers=5) as ex:
    secs = list(ex.map(asr, range(1, 6)))
stop.set()
th.join(timeout=30)
print("ASR 各条耗时:", secs, "总", round(time.time() - t0, 1), "s", flush=True)
print("采样(延迟/load/可用MB):", flush=True)
for s in samples:
    print("  ", s, flush=True)
print("== 恢复后 ==", flush=True)
time.sleep(2)
print({k: latency(v) for k, v in TARGETS.items()}, "load", load1(), "avail", avail(), flush=True)
out = subprocess.run(["docker", "stats", "--no-stream", "--format",
                      "{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}"], capture_output=True, text=True).stdout
print("== 容器 ==\n" + out, flush=True)
