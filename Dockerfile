# SenseVoice-Small 自托管 ASR（OpenAI 兼容）
# CPU 即可，int8 模型约 240MB，单句推理 0.3s 量级（实测 RTF≈0.05）
#
# 基础镜像走 1ms.run 加速：实测 10.5 秒拉完，daocloud 同一层卡了 15 分钟
FROM docker.1ms.run/library/python:3.11-slim

# Debian 源换阿里云，避免 apt 卡在 deb.debian.org
RUN sed -i 's|deb.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources 2>/dev/null || true; \
    sed -i 's|deb.debian.org|mirrors.aliyun.com|g; s|security.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list 2>/dev/null || true

# onnxruntime 依赖 OpenMP 运行库；curl 用于 healthcheck
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

# soundfile 自带 libsndfile（已含 MP3 解码），因此不需要 ffmpeg
# 版本与本机实测通过的组合保持一致：sherpa-onnx 2.0.4 + soundfile 0.14.0
RUN pip install --no-cache-dir \
      sherpa-onnx==2.0.4 \
      soundfile==0.14.0 \
      av==18.1.1 \
      fastapi==0.115.6 \
      "uvicorn[standard]==0.34.0" \
      python-multipart==0.0.20 \
      numpy==1.26.4

WORKDIR /app
COPY server.py /app/server.py
# 流式入口同一个镜像带两套：离线跑 /app/server.py，流式跑 /srv/realtime_server.py
COPY realtime_server.py /srv/realtime_server.py

# 模型不打进镜像：挂载卷，换模型不用重建镜像
ENV SENSEVOICE_MODEL_DIR=/models \
    SENSEVOICE_THREADS=2 \
    SENSEVOICE_LANGUAGE=auto \
    STREAM_MODEL_DIR=/models/stream \
    STREAM_MODEL_TYPE=zipformer \
    STREAM_THREADS=1 \
    PORT=8000

EXPOSE 8000 8801

# 两个入口端口不同（离线 PORT=8000 / 流式 PORT=8801），所以探活必须用 $PORT，
# 写死 8000 会让流式容器永远 unhealthy（实测 74 次 connect refused 假警报）。
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1

CMD ["python", "/app/server.py"]
