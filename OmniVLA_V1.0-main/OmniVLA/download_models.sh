#!/usr/bin/env bash
set -euo pipefail

# 使用国内镜像
export HF_ENDPOINT=https://hf-mirror.com
# 关闭 hf_transfer (避免有些环境不兼容)
export HF_HUB_ENABLE_HF_TRANSFER=0

cd /home/beijing202/HYM/OmniVLA/OmniVLA

REPOS=(
  "NHirose/omnivla-original"
  "NHirose/omnivla-original-balance"
  "NHirose/omnivla-finetuned-cast"
)

for repo in "${REPOS[@]}"; do
  name="${repo##*/}"
  echo ""
  echo "=========================================="
  echo "[$(date '+%F %T')] 开始下载: $repo -> $name"
  echo "=========================================="
  attempt=0
  max_attempts=20
  until huggingface-cli download "$repo" \
        --local-dir "$name" \
        --local-dir-use-symlinks False \
        --resume-download; do
    attempt=$((attempt + 1))
    if [ "$attempt" -ge "$max_attempts" ]; then
      echo "[$(date '+%F %T')] $repo 重试 $max_attempts 次仍失败，放弃"
      break
    fi
    echo "[$(date '+%F %T')] $repo 失败，10 秒后重试 ($attempt/$max_attempts)..."
    sleep 10
  done
  echo "[$(date '+%F %T')] 完成: $name"
  du -sh "$name"
done

echo ""
echo "=========================================="
echo "[$(date '+%F %T')] 全部下载完成"
echo "=========================================="
du -sh /home/beijing202/HYM/OmniVLA/OmniVLA/omnivla-*
