#!/bin/bash
# SenseVoice 运行档位切换：eco = 保系统（默认）；realtime = 允许更快的伪实时
# 用法: ./switch_profile.sh eco|realtime
set -e
cd /mnt/4sd/sensevoice

case "$1" in
  eco)      CPUS=0.8; SHARES=64;  THREADS=1; DESC="省电档：最多 0.8 核，1 线程，网站优先" ;;
  realtime) CPUS=1.5; SHARES=512; THREADS=2; DESC="实时档：最多 1.5 核，2 线程，转写更快但更吃 CPU" ;;
  *) echo "用法: $0 eco|realtime"; exit 1 ;;
esac

cp docker-compose.yml "logs/compose.bak-$(date +%H%M%S)"
sed -i "s/^    cpus: .*/    cpus: $CPUS/" docker-compose.yml
sed -i "s/^    cpu_shares: .*/    cpu_shares: $SHARES/" docker-compose.yml
sed -i "s/SENSEVOICE_THREADS: \"[0-9]*\"/SENSEVOICE_THREADS: \"$THREADS\"/" docker-compose.yml

echo "切到 $1：$DESC"
grep -E "^    cpus:|^    cpu_shares:|SENSEVOICE_THREADS:|OMP_NUM_THREADS:" docker-compose.yml
docker compose up -d --force-recreate

# 等模型加载
KEY=$(grep -m1 SENSEVOICE_API_KEY .env | cut -d= -f2- | tr -d '"')
for i in $(seq 1 20); do
  if docker exec sensevoice curl -s -m 2 -H "Authorization: Bearer $KEY" http://127.0.0.1:8000/healthz 2>/dev/null | grep -q '"ok":true'; then
    echo "已就绪（约 $((i*3))s）"
    docker inspect -f 'cpus={{.HostConfig.NanoCpus}} shares={{.HostConfig.CpuShares}}' sensevoice
    exit 0
  fi
  sleep 3
done
echo "等待超时，请查 docker logs sensevoice"
exit 2
