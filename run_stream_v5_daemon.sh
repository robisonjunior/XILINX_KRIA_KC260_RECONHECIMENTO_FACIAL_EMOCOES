#!/usr/bin/env bash
set -euo pipefail

# Garante kv260-smartcam no slot 0
if ! sudo xmutil listapps | grep -q "kv260-smartcam.*0,"; then
  sudo xmutil unloadapp 2>/dev/null || true
  sudo xmutil loadapp kv260-smartcam
fi

# Valida integridade do xmodel v5 (hash validado: bdaebd51d639724c07e951004954a11a)
(cd ~/kv260_build/xmodel_v5 && md5sum -c md5sum.txt)

# Remove eventual instância residual com o mesmo nome antes de subir
sudo docker rm -f kv260_emotion_v5 2>/dev/null || true

exec sudo docker run --rm --name kv260_emotion_v5 --net=host --privileged \
  -v ~/kv260_build:/workspace \
  -v /dev/dri:/dev/dri \
  -v /lib/firmware/xilinx/kv260-smartcam/kv260-smartcam.xclbin:/usr/lib/dpu.xclbin \
  -e MODEL_PATH=/workspace/xmodel_v5/emotion_kv260.xmodel \
  -e NORM_MODE=imagenet -e BGR_MODE=0 \
  -e EMA_ALPHA=0.40 -e EMO_TEMP=1.15 \
  -e EMO_BIAS='{"angry":0,"fear":0,"happy":0,"neutral":0,"sad":0,"surprise":0}' \
  -e MAX_FACES=4 -e CROP_SCALE=1.45 -e DET_THR=0.60 -e LOG_EMO=1 -e SAVE_CROP=0 \
  xilinx/smartcam:2022.1 \
  bash -c '
    python3 -c "import numpy, PIL" 2>/dev/null || \
      (python3 -m pip install --no-cache-dir --break-system-packages "numpy<2" "Pillow<11" 2>/dev/null || \
       python3 -m pip install --no-cache-dir "numpy<2" "Pillow<11")
    cd /workspace && python3 -u emotion_http_stream.py
  '
