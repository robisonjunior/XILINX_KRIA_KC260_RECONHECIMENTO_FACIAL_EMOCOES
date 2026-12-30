# Resumo do Deploy v5 — Kria KV260

## 1. Identidade do deploy e integridade
* **Placa / Host:** Kria KV260 (`ubuntu@192.168.10.175`) com `kv260-smartcam` carregado no **slot 0** (`XRT_FLAT`).
* **Modelo ativo (v5):** `~/kv260_build/xmodel_v5/emotion_kv260.xmodel` (montado no container como `/workspace/xmodel_v5/emotion_kv260.xmodel`).
* **Arquitetura / Fingerprint:** `DPUCZDX8G_ISA1_B3136`, fingerprint **`0x101000016010406`** (corrigindo o `0x101000016010407` anterior).
* **MD5 verificado:** `bdaebd51d639724c07e951004954a11a` (`emotion_kv260.xmodel` em `~/kv260_build/xmodel_v5/md5sum.txt`).
* **Parâmetros de inferência no container (`xilinx/smartcam:2022.1`):**
  * `NORM_MODE=imagenet`, `BGR_MODE=0` (`in_fix=5`, `out_fix=4`)
  * `EMA_ALPHA=0.40`, `EMO_TEMP=1.15`, `CROP_SCALE=1.45`, `DET_THR=0.60`, `MAX_FACES=4`
  * `EMO_BIAS='{"angry":0,"fear":0,"happy":0,"neutral":0,"sad":0,"surprise":0}'`
  * `LOG_EMO=1`, `SAVE_CROP=0`
* **Endpoint HTTP:** `http://0.0.0.0:8080/stream.mjpg` (acesso na LAN via `http://192.168.10.175:8080/stream.mjpg`).

---

## 2. Executável principal e arquivos de apoio
* **Executável principal (v5 daemon + multi-rosto):** `~/kv260_build/run_stream_v5_daemon.sh`
  * Garante `kv260-smartcam` no slot `0` (`xmutil unloadapp` / `loadapp` se necessário).
  * Valida `md5sum -c md5sum.txt` em `~/kv260_build/xmodel_v5/`.
  * Remove container residual `kv260_emotion_v5` e sobe o `xilinx/smartcam:2022.1` com `-e MAX_FACES=4` e `MODEL_PATH=/workspace/xmodel_v5/emotion_kv260.xmodel`.
* **Código ajustado:** `~/kv260_build/emotion_http_stream.py` (respeita `MODEL_PATH` e faz *round-robin* de emoção entre rostos ativos).
* **Backups preservados (não apagar):**
  * Modelo **v4.2:** `~/kv260_build/xmodel/`
  * Scripts / versões anteriores: `run_stream_v4_2.sh`, `run_stream_v5.sh`, `run_stream_v5_daemon.sh.bak`, `emotion_http_stream.py.bak_v4_2`, `emotion_http_stream.py.bak_1face_20261230_1509`
* **Artefatos na EC2 / PC (se precisar recompilar):**
  * EC2 (`ubuntu@100.55.55.224`, sessão `tmux` `vitis_v4`): `/home/ubuntu/kv260_vitis_ai/compiled_v5_kv260_fp6/`
  * PC Windows: `C:\Users\robis\kv260_v5_xmodel\`

---

## 3. Como executar amanhã (passo a passo rápido)

### Conectar e rodar o executável
```bash
ssh ubuntu@192.168.10.175
cd ~/kv260_build/xmodel_v5 && md5sum -c md5sum.txt
~/kv260_build/run_stream_v5_daemon.sh
```

### Conferências rápidas após subir
* **Slot 0 e MD5:** `sudo xmutil listapps` deve mostrar `kv260-smartcam` no slot `0`, e o `md5sum` deve retornar `emotion_kv260.xmodel: OK`.
* **Visual / multi-rosto:** abrir `http://192.168.10.175:8080/stream.mjpg` e confirmar até 3–4 rostos detectados com `EMA` isolado por track.
* **Logs:** acompanhar `[EMO ...]` no stdout (cada linha alterna entre os rostos ativos em *round-robin*).

---

## 4. Pendências para fechar a persistência no boot
* **Serviço `systemd` (`kv260-emotion-v5.service`):** confirmar habilitação (`systemctl is-enabled kv260-emotion-v5.service`), ausência de pedido de senha do `sudo` para `xmutil`/`docker` no boot e fazer um teste de `sudo reboot`.
* **Ajuste fino opcional:** se `neutral` continuar baixo em repouso prolongado, testar um `EMO_BIAS` residual leve sem alterar o `.xmodel` v5.