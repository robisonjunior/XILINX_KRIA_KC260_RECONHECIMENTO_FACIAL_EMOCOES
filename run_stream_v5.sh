#!/usr/bin/env bash
set -euo pipefail

sudo xmutil listapps | grep -q "kv260-smartcam.*0," || (sudo xmutil unloadapp 2>/dev/null || true; sudo xmutil loadapp kv260-smartcam)
(cd ~/kv260_build/xmodel_v5 && md5sum -c md5sum.txt)

sudo docker run --rm -it --net=host --privileged \
  -v ~/kv260_build:/workspace \
  -v /dev/dri:/dev/dri \
  -v /lib/firmware/xilinx/kv260-smartcam/kv260-smartcam.xclbin:/usr/lib/dpu.xclbin \
  -e MODEL_PATH=/workspace/xmodel_v5/emotion_kv260.xmodel \
  -e NORM_MODE=imagenet -e BGR_MODE=0 \
  -e EMA_ALPHA=0.40 -e EMO_TEMP=1.15 \
  -e EMO_BIAS='{"angry":0,"fear":0,"happy":0,"neutral":0,"sad":0,"surprise":0}' \
  -e CROP_SCALE=1.45 -e DET_THR=0.60 -e LOG_EMO=1 -e SAVE_CROP=0 \
  xilinx/smartcam:2022.1 \
  bash -c '
    python3 -m pip install --no-cache-dir --break-system-packages "numpy<2" "Pillow<11" 2>/dev/null || \
    python3 -m pip install --no-cache-dir "numpy<2" "Pillow<11"
    cd /workspace && python3 -u emotion_http_stream.py
  '
