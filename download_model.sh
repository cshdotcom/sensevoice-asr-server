#!/usr/bin/env bash
# 只下 int8 量化模型 + tokens（约 240MB），不下 fp32（894MB），省磁盘
# 源用 hf-mirror（服务器实测约 1MB/s 可直连；GitHub 在服务器不可达）
set -euo pipefail

MODEL_DIR="${1:-./models}"
REPO="csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
BASE="https://hf-mirror.com/${REPO}/resolve/main"

mkdir -p "$MODEL_DIR"

fetch() {   # fetch <文件名> <目标目录>
  local f="$1" dest="${2:-$MODEL_DIR}"
  if [ -f "$dest/$f" ]; then echo "已存在，跳过 $f"; return; fi
  echo ">>> 下载 $f"
  curl -fSL --retry 5 --retry-delay 3 -C - -o "$dest/$f" "$BASE/$f"
}

fetch tokens.txt
fetch model.int8.onnx

echo ">>> 校验"
ls -l "$MODEL_DIR"
# model.int8.onnx 应为 239,233,841 字节
test "$(stat -c%s "$MODEL_DIR/model.int8.onnx")" -eq 239233841 \
  && echo "OK 模型大小匹配（239,233,841 字节）" \
  || { echo "!! 模型大小不符，可能下载不完整，请重跑本脚本续传"; exit 1; }
