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
├── server.py                # 离线入口：FastAPI + sherpa-onnx，OpenAI 兼容层
├── realtime_server.py       # 流式入口：WebSocket /v1/realtime（OpenAI Realtime 子集）
├── download_model.sh        # 从 hf-mirror 只下 int8 + tokens（约 240MB）
├── download_stream_model.sh # 下流式模型（zh-14M 25MB / bilingual）
├── patch_litellm_model.py   # 把 sensevoice-asr 写进 LiteLLM config
├── test_gateway.py          # 在 litellm 容器里跑的端到端验证脚本
├── test_realtime_ws.py      # 流式 WS 客户端实测（首字延迟 / 跟不跟得上 / 增量出字）
├── .github/workflows/docker.yml  # CI：py_compile 门禁 + 构建推送 GHCR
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

## 能不能做实时转写（实测：伪实时 vs 真流式）

同一台 4 核 Celeron N3450、3.4GB 内存的机器上，两条路都跑过并留存了实测数据。

### 一、用 SenseVoice 硬凑「伪实时」（已不推荐）

SenseVoice-Small 是非流式（offline）模型，一次吃整段音频、出整段文本，接口只有
`POST /v1/audio/transcriptions`，没有 WebSocket / 增量分块。能做的只有**伪实时**
（客户端每 1–2s 切一块推上来）和**说完再出**。

实测样本：20.28s 中文语音，切成 11 个 2s 块串行推送：

| 档位 | 整段 20s | 单个 2s 块 | 能否跟上说话速度 |
|---|---|---|---|
| eco（0.8 核 / 1 线程） | 25.47s，RTF **1.26** | 2.47–2.57s | **✗ 跟不上**，延迟会越积越多 |
| realtime（1.5 核 / 2 线程） | 14.54s，RTF **0.72** | 1.46–1.64s | **✓ 能跟上**，端到端延迟 ≈ 1.5s |

判定标准很硬：**块处理耗时必须小于块时长**，否则队列只会越拖越长。

```bash
cd /mnt/4sd/sensevoice
./switch_profile.sh realtime     # 要快：1.5 核 / 2 线程 / shares 512
./switch_profile.sh eco          # 要稳：0.8 核 / 1 线程 / shares 64
```

**分块的代价**：切块会跨断句，识别质量下降（实测 c1 把「转写能力」听成「解能力」，
c3 把「能不能边说话边出文字」拆成两块丢了衔接）。所以伪实时只适合看大意。

### 二、真流式：`realtime_server.py`（WebSocket，已在跑）

LiteLLM 自己不做流式识别，它的 `/v1/realtime` 只是 **WebSocket 协议转发器**，上游必须是讲
OpenAI Realtime 协议的实时服务。所以本仓库提供一个讲该协议子集的本地 WS 服务
（`realtime_server.py`），再在 LiteLLM 里注册成 `mode: realtime` 的模型：

```yaml
- model_name: realtime-asr
  litellm_params:
    model: openai/realtime-asr
    api_base: ws://realtime-asr:8801/v1/realtime
  model_info:
    mode: realtime
```

链路上两段都在实测范围内：客户端 →（WS）→ LiteLLM `/v1/realtime` →（WS）→ 本服务。
网关转发实测：20.28s 音频按实时节奏推完，收到 `session.created` / 46 条 `delta` /
5 条 `completed`，首字 725ms，文本完整。验证脚本 `test_litellm_realtime.py`：

```bash
# 在能访问 litellm-net 的容器里跑（镜像自带 websockets）
KEY=sk-xxxx python test_litellm_realtime.py ws://litellm:4000/v1/realtime /st/all.wav
```

默认模型：**sherpa-onnx streaming zipformer 中文 14M（int8，25MB）**。实测（单线程）：

| 指标 | 实测值 | 说明 |
|---|---|---|
| 模型体积 | **25 MB** | encoder 21.6MB + decoder 1.9MB + joiner 1.8MB |
| RTF | **0.20** | 5 倍实时，1 线程就够 |
| 首字延迟 | **0.73 s** | 从推流到第一个 delta（按实时节奏推流实测；重测 0.96s 量级） |
| 内存峰值 | **105 MB** | 对比 SenseVoice offline 的 768MB 限额 |
| 模型加载 | 3.5 s | 启动即预热，首个连接不用等 |

> ⚠️ 旧版本文档曾写「真流式要常驻 200–300MB + 1–1.5 核，这台机器不建议」——那是按大模型估的。
> 实际 14M 版只占 25MB 模型、105MB 内存、单线程 RTF 0.20，**这台机器完全吃得下**，已作为常驻服务运行。

### 三、两个容器为什么不合一个

同一个镜像 `sensevoice-asr` 里有两个入口，跑成两个容器，因为两者**算法路线、协议、资源画像都不同**：

| | `sensevoice`（离线） | `realtime-asr`（流式） |
|---|---|---|
| 启动命令 | `python /app/server.py` | `python /srv/realtime_server.py` |
| 模型 | SenseVoice ONNX（约 239MB int8） | streaming zipformer（25MB int8） |
| 工作方式 | 整段编码，出带标点整句 | 分块增量解码，边说边出字 |
| 接口 | HTTP `POST /v1/audio/transcriptions` | WebSocket `/v1/realtime` |
| LiteLLM 类型 | `audio_transcription` | `mode: realtime` |
| 资源 | `--cpus 1.5 --memory 768m` | 单线程、无硬限额 |

拆开的好处是**故障与内存隔离**：流式那路连接打满或模型占内存，离线转写照常可用；
合并成一个进程会内存叠加、单点故障、升级互相牵制。

### 四、流式模型怎么选

| 选项 | 体积 | 适合 | 代价 |
|---|---|---|---|
| **streaming zipformer zh 14M int8**（默认） | 25 MB | 纯中文实时字幕、手机端、多路并发 | 中英混说会把英文按中文读；不带标点 |
| streaming zipformer bilingual zh-en int8 | ~100 MB | 说话夹英文术语、人名、代码词 | 内存 +70MB 量级，建议 2 线程 |
| streaming paraformer zh（FunASR） | ~230 MB | 中文准确率优先 | 4 核机器上会挤压面板/网关资源 |

**不推荐**：streaming Whisper（CPU 上跑不动）；也不要拿 SenseVoice 做流式（见上文伪实时数据）。

### 五、换流式模型：只改环境变量

模型文件名各家不同，所以全部参数化（见 `realtime_server.py` 头部注释）：

```bash
STREAM_MODEL_DIR=/models/stream     # 模型目录
STREAM_MODEL_TYPE=zipformer         # zipformer | paraformer
STREAM_ENCODER=encoder-epoch-99-avg-1.int8.onnx
STREAM_DECODER=decoder-epoch-99-avg-1.int8.onnx
STREAM_JOINER=joiner-epoch-99-avg-1.int8.onnx   # paraformer 不需要
STREAM_TOKENS=tokens.txt
STREAM_MODEL_NAME="sherpa-onnx streaming zipformer zh 14M int8"  # /healthz 回显名
STREAM_THREADS=1
STREAM_MAX_CONN=3
PORT=8801
```

换模型流程：

```bash
./download_stream_model.sh ./models/stream        # 默认下 zh-14M；传 bilingual 下中英混说版
docker rm -f realtime-asr
docker run -d --name realtime-asr --restart unless-stopped --network litellm-net \
  -p 127.0.0.1:8801:8801 -v "$PWD/models/stream":/models/stream:ro \
  -e PORT=8801 -e STREAM_THREADS=1 -e BRIDGE_API_KEY=<你的key> \
  ghcr.io/cshdotcom/sensevoice-asr:<tag>
```

### 六、健康检查的坑（已修）

镜像原先固定探 `http://127.0.0.1:8000/healthz`，但流式服务监听 `PORT=8801`，
于是容器一直 `unhealthy`（实测连续 74 次 `curl: (7) Failed to connect ... port 8000`），
服务其实是好的。现在健康检查写成 `${PORT}`，两个入口都能探对：

```dockerfile
HEALTHCHECK CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1
```

## 说完能回答：ASR → LLM → TTS 闭环

只做转写的 realtime 服务有个致命体验问题：**用户说完话，客户端永远等不到回答** ——
它只发 `input_audio_transcription.*`，既不调度模型也没有 `response.*` 事件，
客户端就停在那里转圈。本服务现在把「转写 → 大模型 → 语音」串成一个回合。

```
客户端 --WS--> LiteLLM :4000/v1/realtime --WS--> 本服务 :8801/v1/realtime
                                                  ├─ ASR  sherpa-onnx streaming（边说边出字）
                                                  ├─ LLM  LiteLLM /v1/chat/completions（流式出字）
                                                  └─ TTS  LiteLLM /v1/audio/speech → PyAV 解码重采样
```

一个回合的事件顺序：

```
response.created → response.output_item.added → response.content_part.added
  →（LLM 逐字）response.audio_transcript.delta / response.text.delta
  →（逐句合成）response.audio.delta ... response.audio.done
  → response.done
```

关键设计（这几条都是踩坑改出来的）：

| 问题 | 现象 | 做法 |
|---|---|---|
| 取消回合不发 done | 客户端停在「正在回答」，永远收不到 `response.done` | 不再取消在跑的回合；期间的新触发记为 `pending`，本轮结束后补一轮 |
| 回答跑成小作文 | 324 字 / 50 秒语音，语音助手没法用 | `LLM_MAX_TOKENS=120` + 提示词限 30 字 + 代码 `MAX_REPLY_CHARS=150` 硬截断 |
| TTS 串行拖时间 | 字出完了声音才慢慢来 | 逐句合成丢线程池并行，发送端保序等待，合成与出字并行 |
| 网关时间注入 | 回答变成「当前北京时间：2027-01-01 12:46:15 星期五」×4 | 请求带 `metadata.no_time_inject=true`，`time_injector` 见标记就跳过 |
| 桥接只出 mp3 | `response.audio.delta` 要 24k PCM16 | 服务端用 PyAV 解码 + `AudioResampler(format=s16, layout=mono, rate=24000)` |
| 回答模型被写死 | 想换模型只能改容器环境变量重启 | 会话级模型：`?llm_model=` / `session.update{model}` 随时切；`LLM_MODEL=auto` 按偏好顺序取网关当前真实可用的 |
| 模型编造日期 | 回答里冒出「当前时间：2022年11月15日」 | 提示词禁时间 + `_scrub_time()` 用户没问就整段删掉，再送给 TTS |
| 一句话被答三遍 | 边说边识别，每段 `completed` 都触发一次回答 | `AUTO_REPLY_DELAY=0.8`：静音 0.8s 才认作说完，期间新语音重新计时 |

环境变量（全部可调）：

```bash
LLM_BASE=http://litellm:4000/v1   LLM_MODEL=auto        # auto=按 LLM_PREFER 挑可用的
LLM_KEY=sk-xxx                    LLM_MAX_TOKENS=40     MAX_REPLY_CHARS=40
LLM_FALLBACK_MODEL=zai-org/GLM-5.3                     LLM_TIMEOUT=20
TTS_BASE=http://litellm:4000/v1   TTS_MODEL=tts-1       TTS_VOICE=zh-CN-XiaoxiaoNeural
REPLY_AUDIO=1                     AUTO_REPLY=1          AUTO_REPLY_DELAY=0.8
```

### 回答模型不写死：三种指定方式

```bash
# 1) 连接参数（最省事，逐会话生效）
ws://127.0.0.1:8801/v1/realtime?llm_model=zai-org/GLM-5.3&llm_fallback=deepseek-ai/DeepSeek-V3
# 2) 会话内切换（OpenAI Realtime 协议原样支持，随时换）
{"type":"session.update","session":{"model":"deepseek-ai/DeepSeek-V4.1-Flash"}}
# 3) 交给服务自己挑：LLM_MODEL=auto，按 LLM_PREFER 顺序 ∩ 网关当前可用模型，失败自动降级
curl http://127.0.0.1:8801/v1/models        # 先看网关有哪些模型可选
```

`session.created` / `session.updated` 的 `session.llm_model` 会回显当前生效的模型，
`response.done.usage.model` 记录这一回合实际用上的模型（含 `fallback_text` 兜底标记）。

### 经网关连接必须用 Bearer 头

LiteLLM 的 `/v1/realtime` **不认 URL 里的 `api_key`**，带 `?api_key=` 直接 403；
用 `Authorization: Bearer sk-...`（浏览器还可带 `OpenAI-Beta: realtime=v1`）即可。直连 8801 时
两种都行，所以浏览器客户端可以继续走 query 参数。

自测（四件事一起断言：转写有字、回答非空、音频字节、`response.done`）：

```bash
BRIDGE_API_KEY=xxx python test_realtime_dialog.py ws://127.0.0.1:8801/v1/realtime /st/all.wav pace audio
BRIDGE_API_KEY=xxx python test_realtime_dialog.py ws://127.0.0.1:8801/v1/realtime /st/all.wav fast text
# 走网关：模型名放 query，鉴权用 Bearer
AUTH_BEARER=sk-xxx python test_realtime_dialog.py 'ws://litellm:4000/v1/realtime?model=realtime-asr' /st/all.wav fast audio
```

`待检验`：模型选择很关键 —— `deepseek-ai/DeepSeek-V3` 有正常 content；同为它们库里的
`light` / `qwen/qwen4-35b-a3b` / `z-ai/glm-5.3-flash` 只回 `reasoning_content`，
`content` 是 `None`，接在语音链路上就是「转写出来了但没回答」。

## 协议一致性：对得上 OpenAI Realtime 的哪一档

结论：**是 OpenAI Realtime 协议的子集实现**，官方 SDK 常用的那套握手/回合/事件名都对齐，
但不等同官方全部能力（没有 function calling、没有官方模型名、ASR 是自建 SenseVoice）。

客户端能发（已实现）：

```text
session.update                 turn_detection / modalities / instructions / model
input_audio_buffer.append      base64 PCM16 16k 单声道
input_audio_buffer.commit      手动断句 → committed + 回答
input_audio_buffer.clear       → cleared
conversation.item.create       input_text 作为上下文
conversation.item.truncate     → truncated（只回执，不真截断音频）
conversation.item.delete       → deleted（只回执）
response.create                手动开答（turn_detection=null 时唯一入口）
response.cancel                取消在跑回合 → response.done status=cancelled
```

服务端会发：

```text
session.created / session.updated
input_audio_buffer.speech_started / speech_stopped / committed / cleared
conversation.item.input_audio_transcription.delta / .completed
conversation.item.created
response.created → output_item.added → content_part.added
  → audio_transcript.delta / text.delta（同一份文本两个事件名）→ audio.delta*
  → audio.done → audio_transcript.done → content_part.done → output_item.done
  → response.done（status: completed / cancelled / failed）
error
```

对得上官方的部分：事件名与字段（`response.done.response.output[0].content[0].transcript`）、
`turn_detection=null` 即手动模式、`response.cancel` 收尾语义、每个 added 都有对应 done。

明确不同（用之前要知道）：

| 项 | 我们 | 官方 |
|---|---|---|
| 模型名 | `realtime-asr`（自定义） | `gpt-4o-realtime-preview` 等 |
| 语音识别 | 自建 sherpa-onnx streaming zipformer（`mode: transcribe`） | Whisper / gpt-4o-transcribe |
| 回答模型 | 任意 LiteLLM 模型（`llm_model`） | 固定 realtime 模型 |
| 输出音频 | PCM16 24k base64 | PCM16 24k / g711 等，`output_audio_format` 可选 |
| 输入音频 | 只认 PCM16 16k | PCM16 / g711 / … |
| 工具调用 | 不支持（`tools` 字段只回传，不执行） | function calling |
| VAD | 端点检测 + 0.8s 静音防抖，参数只是回显 | 真 server_vad（阈值/前导静音生效） |

自测（4 条断言：会话字段、回合事件顺序、手动模式、取消）：

```bash
BRIDGE_API_KEY=xxx python test_realtime_spec.py ws://127.0.0.1:8801/v1/realtime /st/all.wav
AUTH_BEARER=sk-xxx python test_realtime_spec.py 'ws://litellm:4000/v1/realtime?model=realtime-asr' /st/all.wav
```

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

**离线（SenseVoice）**：把新模型的 `model.onnx`（或 int8）与 `tokens.txt` 放进 `models/`，
重启容器即可，不用重建镜像。

**流式（zipformer / paraformer）**：模型文件名各家不同，用环境变量指过去，不动代码：

```bash
STREAM_MODEL_TYPE=zipformer          # 或 paraformer
STREAM_ENCODER=encoder-epoch-99-avg-1.int8.onnx
STREAM_DECODER=decoder-epoch-99-avg-1.int8.onnx
STREAM_JOINER=joiner-epoch-99-avg-1.int8.onnx   # paraformer 不需要
STREAM_TOKENS=tokens.txt
STREAM_MODEL_NAME="sherpa-onnx streaming zipformer zh 14M int8"
```

`./download_stream_model.sh ./models/stream [zh|bilingual]` 会把对应模型下好并逐个校验字节数。
启动时会先检查必需文件是否存在，缺文件直接抛错（不会出现"起来了但每个请求都 500"）。

## 镜像与 CI

一次构建产出**一个镜像、两个入口**，用不同的 CMD/env 跑成两个容器：

| 容器 | 命令 | 端口 | 模型 |
|---|---|---|---|
| `sensevoice` | `python /app/server.py` | 8000 | SenseVoice offline |
| `realtime-asr` | `python /srv/realtime_server.py` | 8801 | streaming zipformer |

推 `main` 或打 `v*` tag 触发 `.github/workflows/docker.yml`，先跑 `py_compile` 门禁，
再构建并推送 `ghcr.io/cshdotcom/sensevoice-asr`（`latest` / tag / sha）。
