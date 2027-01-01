# SenseVoice-Small 自托管 ASR（OpenAI 兼容）— 宝塔服务器部署实况

部署位置：`/mnt/4sd/sensevoice`（4TB 数据盘，不占 28G 系统盘）
镜像：`sensevoice-asr:1.0.0`（本机构建，非拉取）
容器：`sensevoice`，healthy，**372MiB / 768MiB** 上限，空闲 CPU 0.35%

## 这套东西的定位

把 SenseVoice-Small 包成标准 `/v1/audio/transcriptions`，LiteLLM 里注册成 `sensevoice-asr`
一个模型名，客户端拿 LiteLLM 的 key 调就行 —— 和调 OpenAI Whisper 完全一样，**0 元**。

## 目录

```
/mnt/4sd/sensevoice
├── Dockerfile               # python:3.11-slim + sherpa-onnx + PyAV（无 torch）
├── docker-compose.yml       # 挂 litellm-net，只绑 127.0.0.1:8301 回环，带 CPU/内存闸门
├── server.py                # FastAPI + sherpa-onnx，OpenAI 兼容层
├── download_model.sh        # 从 hf-mirror 只下 int8 + tokens（约 240MB）
├── patch_litellm_model.py   # 把 sensevoice-asr 写进 LiteLLM config
├── test_gateway.py          # 在 litellm 容器里跑的端到端验证脚本
├── bench_cpu.py             # 整机抗压测试：并发转写时探面板/网关延迟与 load
├── models/
│   ├── model.int8.onnx      239,233,841 字节（实测核对过）
│   └── tokens.txt           315,894 字节
├── test/                    # 测试音频 ok.mp3 / t.m4a / t.webm / t.aac
└── logs/                    # 构建与启动日志
```

## 常用命令

```bash
cd /mnt/4sd/sensevoice
docker compose up -d                   # 改配置后重建重启（镜像不用重建）
docker compose up -d --build           # 改代码后连镜像一起重建
docker logs -f sensevoice              # 看日志（会打印模型加载耗时）
docker exec sensevoice curl -s http://127.0.0.1:8000/healthz
```

## 鉴权与端口（三层，缺一层都不安全）

| 层 | 机制 | 实测 |
|---|---|---|
| 公网 → LiteLLM | LiteLLM virtual key / master key，对外只开 8901→4000 | — |
| LiteLLM → SenseVoice | 内网 `http://sensevoice:8000`，config 里带 `api_key` | 容器内 healthz 200 |
| SenseVoice 自己 | `SENSEVOICE_API_KEY`，Bearer / X-API-Key 双支持，恒定时间比较 | 无 Key 返回 **401** |

**结论：不要对外开端口。** 8000 只在 `litellm-net` 内网可达；
`127.0.0.1:8301:8000` 只是给宿主机 curl 调试用，绑回环，公网打不进来。
真要给第三方直连，走 nginx 反代 + IP 白名单 + 限流，不要 `0.0.0.0` 裸奔。

Key 未配置时服务 **fail-closed**（除非 `ALLOW_NO_AUTH=1`），避免「以为开了鉴权」。

## 资源闸门：让这台低配机器带得动（本节是最容易被忽略、却最容易把整机拖死的地方）

宿主是 **4 核 Intel Celeron N3450 @1.10GHz + 3.4G 内存 + 4G swap**，上面还跑着宝塔面板、
MySQL、LiteLLM、Trilium、SftpGo、bing-search。ASR 一旦不设限，就是「一个服务换整机卡死」。

compose 里落地的是四道闸门：

```yaml
    cpus: 0.8              # 硬上限：最多 0.8 核，留 3.2 核给面板/Nginx/MySQL
    cpu_shares: 64         # 相对权重：默认 1024，压到 64 表示争抢时永远排在后面
    mem_limit: 768m        # 内存硬上限
    memswap_limit: 768m    # 等于 mem_limit ⇒ 禁止用 swap
    environment:
      SENSEVOICE_THREADS: "1"   # ONNX 每线程一份 arena，2 线程 RSS 明显更高
      OMP_NUM_THREADS: "1"
      MALLOC_ARENA_MAX: "2"
```

**为什么必须禁 swap**：实测未加限时进程 RSS 冲到 990MB、其中 **886MB 被换出到 swap**，
宿主 swap 打到 3.5G/4G，每次推理都要从磁盘把 900MB 读回来，直接表现为
`load average: 14.75 / 18.71 / 21.91`（4 核机器 load 20+ ≈ 已经卡死），
这时打开宝塔面板要等好几秒甚至超时。禁止 swap 后宁可容器 OOM 自动重启，
也不让整台机器陪着抖 —— 快速失败远好于全局抖动。

### 前后对比（同一台机器，同一份模型）

| 指标 | 未设限 | 0.8 核 / 768M / 禁 swap / shares 64 |
|---|---|---|
| 容器内存 | 994MiB / 1GiB（另有 886MB 在 swap） | **372MiB / 768MiB**，swap 0 |
| load（1 分钟） | 14.75 → 21.91（15 分钟均值） | **1.67**（并发压测时 1.8–2.2，反而更低） |
| 面板 8888 延迟 | 秒级、偶发超时 | 并发 5 路转写时 **7–27ms** |
| 网关 8901 延迟 | — | 并发期间 **5–24ms** |
| 5 路并发转写 | — | 全部成功，总 30.5s 处理 25.7s 音频（RTF≈1.19） |

压测复现方式（服务端跑，不占终端）：

```bash
systemd-run --unit=bench --setenv=PATH=/usr/local/bin:/usr/bin:/bin python3 -u /mnt/4sd/sensevoice/bench_cpu.py
journalctl -u bench --no-pager -o cat | tail -30
```

> 注意：宝塔面板根路径本身返回 404，`bench_cpu.py` 特意把 404 也算「面板活着」，
> 只记延迟，否则会误判成「面板挂了」。

## 能不能做实时转写（实测，两档位对比）

先说结论：**当前这套不支持真流式**。SenseVoice-Small 是非流式（offline）模型，一次吃整段音频、
出整段文本，接口只有 `POST /v1/audio/transcriptions`，没有 WebSocket / 增量分块。
能做的只有两种：**伪实时**（客户端每 1–2s 切一块推上来）和**说完再出**。

实测样本：20.28s 中文语音，切成 11 个 2s 块串行推送（内容和 RTF 都是真跑出来的）：

| 档位 | 整段 20s | 单个 2s 块 | 能否跟上说话速度 |
|---|---|---|---|
| eco（0.8 核 / 1 线程） | 25.47s，RTF **1.26** | 2.47–2.57s | **✗ 跟不上**，延迟会越积越多 |
| realtime（1.5 核 / 2 线程） | 14.54s，RTF **0.72** | 1.46–1.64s | **✓ 能跟上**，端到端延迟 ≈ 1.5s |

判定标准很硬：**块处理耗时必须小于块时长**，否则队列只会越拖越长。2s 块 + 1.5s 处理
= 每秒能处理 1.3s 音频，追得上是靠这点余量。

realtime 档的副作用也实测过（这才是敢开它的依据）：5 路并发转写时
`load average` 只到 **3.03**（4 核机器），宝塔面板 8888 延迟仍是 **8–35ms**，
可用内存 800MB+，容器 370MiB/768MiB —— 整机不卡，可以当默认档用。

真流式（200–500ms 级、真正边说边出字）要换模型：sherpa-onnx 的 streaming zipformer（中文）
配 WebSocket 端点，代价是常驻多占 200–300MB 内存 + 1–1.5 核持续推理，
这台 4 核 Celeron N3450 不建议——会把「保证网站不卡」这条直接破掉。

```bash
cd /mnt/4sd/sensevoice
./switch_profile.sh realtime     # 要快：1.5 核 / 2 线程 / shares 512
./switch_profile.sh eco          # 要稳：0.8 核 / 1 线程 / shares 64
```

**分块的代价**：切块会跨断句，识别质量下降（实测 c1 把「转写能力」听成「解能力」，
c3 把「能不能边说话边出文字」拆成两块丢了衔接）。所以实时字幕适合看大意，
正式转写仍应整段上传。

## 支持格式：wav / mp3 / flac / ogg / m4a / aac / webm / opus / amr

手机端录音多是 **m4a(H.264/AAC) 或 webm(Opus)**，而 `libsndfile` 只认前四种。
早期版本只测了 mp3/wav，用户拿 m4a 一调就报
`音频解码失败：Error opening <_io.BytesIO object>: Format not recognised.`（LiteLLM 400）。

修法是双解码路径：

1. 快路径 `soundfile`（wav/mp3/flac/ogg，无损快）
2. 失败则走 **PyAV** 兜底（`_av_decode`），在解码阶段直接重采样成 16k 单声道 float32，
   后续逻辑完全一致

版本坑：`av==19.1.0` 要求 Python ≥3.12，而容器是 3.11，必须降到 **`av==18.1.1`**。

六种容器实测（**经 LiteLLM 网关** 调用，走用户真实路径；eco 档 0.8 核）：

| 文件 | 编码 | 结果 | 耗时 | 音频 | RTF |
|---|---|---|---|---|---|
| a_lc.m4a | AAC-LC | OK | 6.03s | 5.16s | 1.17 |
| a_op.ogg | Opus | OK | 6.22s | 5.14s | 1.21 |
| a_webm.webm | Opus (MediaRecorder) | OK | 6.18s | 5.14s | 1.20 |
| a_3g.3gp | AAC 8k（安卓录音） | OK | 7.77s | 5.25s | 1.48 |
| a_wav.wav | PCM s16le | OK | 6.00s | 5.14s | 1.17 |
| base.mp3 | MP3 | OK | 5.94s | 5.14s | 1.16 |
| a_he.m4a | **HE-AAC(SBR)** | **HTTP 400** | — | — | — |

HE-AAC 失败不是代码写错，是**解码器能力边界**：PyAV 8.1.3 自带的 ffmpeg 8.1.3 在
`avcodec_open2("aac")` 上直接抛 `NotImplementedError(38, 'Function not implemented')`，
即这个构建的 native AAC 解码器不含 SBR 扩展。宿主机的 ffmpeg 同样报这句话。
影响面：iPhone 默认录音是 AAC-LC（能解），只有低码率 HE-AAC 录音会踩；
遇到就把文件转 AAC-LC 或 mp3 再传 —— 错误信息里现在会直接给出这个建议，
并附带**文件字节数 + 容器头 hex**（如 M4A 是 `0000001c66747970`），
不用再靠猜是「格式不支持」还是「文件本身坏了」。

## 性能基线

| 项 | 数值 |
|---|---|
| 模型加载 | 冷启 22.45s，热启 8.87–11.4s |
| 5.14s 音频转写 | 2.57–2.94s，RTF **0.49–0.57**（2 线程时） |
| 结论 | 约 2 倍实时，单句可用；长音频建议排队 |

转写准确性验证（闭环，不是猜的）：

- 规范化后的朗读音频 → `根号二约等于1.414，因为根号二的平方等于2。`
- 直接把 `$\sqrt{2}$` 交给 TTS 的音频 → `根号二约等于1.414，因为美元反斜杠SQRT2美元的平方等于2。`

后者正是「TTS 不认公式、把 LaTeX 当源码念」的铁证，也是公式口语化必须存在的原因。

## LiteLLM 侧注册（config.yaml，已写入并重启生效）

```yaml
model_list:
- model_name: sensevoice-asr
  litellm_params:
    model: openai/whisper-1
    api_base: http://sensevoice:8000/v1
    api_key: <SENSEVOICE_API_KEY>
    timeout: 120
```

调用：

```bash
curl -X POST http://127.0.0.1:8901/v1/audio/transcriptions \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -F model=sensevoice-asr -F file=@test/ok.mp3
```

网关实测返回（22 个模型里已包含 sensevoice-asr 与 tts-1）：

```json
{"text":"根号二约等于1.414，因为根号二的平方等于2。",
 "usage":{"type":"duration","seconds":5.14},"language":"zh","task":"transcribe","duration":5.14}
```

## 坑位记录

1. **基础镜像源**：`docker.m.daocloud.io/library/python:3.11-slim` 某层卡死 15 分钟不动；
   换 `docker.1ms.run` 后 **10.5 秒**拉完。
2. **模型源**：服务器 **连不上 GitHub**（sherpa 官方 release 拿不到），
   `hf-mirror.com` 可直连且能单文件下（约 9.5MB/s，240MB 用 23 秒），所以只下 int8，不下 894MB 的 fp32。
3. **不暴露端口**：compose 里只写 `expose`；调试才绑 `127.0.0.1`。
4. **language 字段**：SenseVoice 原生返回 `<|zh|>`，已在代码里清洗成 `zh`，否则 OpenAI 客户端拿到的语言是标签串。
5. **LiteLLM 默认发 verbose_json**：服务端必须回 verbose 结构（含 segments），否则 `response.segments` 为 None。
6. **LiteLLM 重启慢**：要跑 Prisma migration，这台机器约 4 分钟才 `Application startup complete`，期间 4000 端口 connection refused 属正常，别以为挂错了。
7. **`docker compose up -d --force-recreate` 是让资源限额生效的唯一方式**：`docker update` 改得了
   `--cpus/--cpu-shares`，但 compose 里声明的 `mem_limit/memswap_limit` 只有重建才落地。

## 换模型

把新模型的 `model.onnx`（或 int8）与 `tokens.txt` 放进 `models/`，重启容器即可，不用重建镜像。
