#!/usr/bin/env bash
# 下流式（实时）ASR 模型：sherpa-onnx streaming zipformer
#
# 用法：
#   ./download_stream_model.sh [目标目录] [档位]
#     档位 zh        默认。中文 14M int8，25MB，单线程 RTF 0.20（推荐）
#     档位 bilingual  中英混说版，文件体积大一个量级，需要 2 线程更稳
#
# 说明：
#   - 源用 hf-mirror.com（服务器实测可直连；GitHub 在服务器不可达）
#   - 只下 int8，不下 fp32
#   - 下载后逐个校验文件大小，不完整直接失败（比"起来了但每个请求 500"好排查）
set -uo pipefail

DEST="${1:-./models/stream}"
VARIANT="${2:-zh}"

case "$VARIANT" in
  zh)
    REPO="csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23"
    ENC="encoder-epoch-99-avg-1.int8.onnx";  ENC_SZ=21621684
    DEC="decoder-epoch-99-avg-1.int8.onnx";  DEC_SZ=1888682
    JOI="joiner-epoch-99-avg-1.int8.onnx";   JOI_SZ=1795562
    TOK="tokens.txt";                        TOK_SZ=48697
    ;;
  bilingual)
    # 中英混说：文件名与 zh-14M 不同，用 STREAM_* 环境变量指过去（见 README）
    REPO="csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"
    ENC="encoder-epoch-99-avg-1.int8.onnx";  ENC_SZ=0
    DEC="decoder-epoch-99-avg-1.int8.onnx";  DEC_SZ=0
    JOI="joiner-epoch-99-avg-1.int8.onnx";   JOI_SZ=0
    TOK="tokens.txt";                        TOK_SZ=0
    ;;
  *)
    echo "用法: $0 [目标目录] [zh|bilingual]"; exit 1 ;;
esac

BASE="https://hf-mirror.com/${REPO}/resolve/main"
mkdir -p "$DEST"

fetch() {  # fetch <文件名> <期望字节数，0=不校验>
  local f="$1" want="${2:-0}"
  if [ -f "$DEST/$f" ] && { [ "$want" -eq 0 ] || [ "$(stat -c%s "$DEST/$f")" -eq "$want" ]; }; then
    echo "已存在且大小正确，跳过 $f"; return
  fi
  echo ">>> 下载 $f"
  curl -fSL --retry 5 --retry-delay 3 -C - -o "$DEST/$f" "$BASE/$f" || return 1
  local got; got=$(stat -c%s "$DEST/$f")
  if [ "$want" -ne 0 ] && [ "$got" -ne "$want" ]; then
    echo "!! $f 大小 $got 与期望 $want 不符，可能没下完，重跑本脚本会续传"; return 1
  fi
}

fetch "$TOK" "$TOK_SZ" || exit 1
fetch "$ENC" "$ENC_SZ" || exit 1
fetch "$DEC" "$DEC_SZ" || exit 1
fetch "$JOI" "$JOI_SZ" || exit 1

echo ">>> 结果"
ls -l "$DEST"
echo "OK 流式模型就绪（$VARIANT）：$DEST"
