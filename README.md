# Kria KV260 — Reconhecimento de Emoções Multi-Rosto em Tempo Real (v5)

Documentação de implantação em produção para um classificador de emoções **MobileNetV2** treinado sob medida (**v5**), executando na DPU da **AMD Xilinx Kria KV260** em conjunto com o detector facial **DenseBox** dentro do ambiente Docker `xilinx/smartcam:2022.1`.

## Imagem Completa do SD Card (Backup / Reprodução)

* **Download direto (ZIP):** [kria_kv260_v5_20261230.img.zip](https://junior-eletronica.s3.us-east-1.amazonaws.com/kria_kv260_v5_20261230/kria_kv260_v5_20261230.img.zip)
* **Checksum (SHA-256):** [kria_kv260_v5_20261230.img.zip.sha256](https://junior-eletronica.s3.us-east-1.amazonaws.com/kria_kv260_v5_20261230/kria_kv260_v5_20261230.img.zip.sha256)
* **URI S3:** `s3://junior-eletronica/kria_kv260_v5_20261230/kria_kv260_v5_20261230.img.zip`
* **Gravação no microSD:** extrair o `.img` e gravar com **balenaEtcher** ou **Win32 Disk Imager** (`Write`).

## 1. Visão Geral do Sistema e Principais Recursos

* **Hardware Alvo:** AMD Xilinx Kria KV260 Vision AI Starter Kit (`kv260-smartcam` carregado no **slot 0**, `XRT_FLAT`).
* **Arquitetura e Fingerprint da DPU:** `DPUCZDX8G_ISA1_B3136` — Fingerprint **`0x101000016010406`**.
* **Pipeline Multi-Rosto:** Suporte à detecção e rastreamento simultâneo de até **4 rostos** (`MAX_FACES=4`) com suavização **EMA** isolada por *track* e inferência de emoção em *round-robin* na DPU.
* **Integridade do Modelo:** Verificação automática de `md5sum` antes de iniciar o container (`bdaebd51d639724c07e951004954a11a`).
* **Fallback Seguro:** O modelo estável anterior (**v4.2**) e os scripts originais permanecem preservados em disco para reversão imediata.
* **Persistência no Boot:** Pronto para inicialização automática em segundo plano via `systemd` (`kv260-emotion-v5.service`).

## 2. Arquitetura Ponta a Ponta e Fluxo de Dados

```
[Câmera USB / MIPI: /dev/video0 (YUYV)]
                  │
                  ▼
      [emotion_http_stream.py]
    (Docker: xilinx/smartcam:2022.1)
                  │
                  ├──► [1. Detecção Facial — DPU]
                  │     Modelo: densebox_640_360.xmodel
                  │     Entrada: 640x360 | Limiar: DET_THR=0.60
                  │     Pós-proc: NMS (IoU 0.35)
                  │
                  ├──► [2. Rastreador Multi-Rosto (FaceTracker)]
                  │     Máx. tracks: MAX_FACES=4 | max_missed=6
                  │     Isola probabilidades EMA por ID de track (tid)
                  │
                  ├──► [3. Recorte e Pré-processamento (Round-Robin a cada 6 frames)]
                  │     Escala de recorte: CROP_SCALE=1.45 (quadrado com edge-padding)
                  │     Redimensionamento: 224x224 RGB | NORM_MODE=imagenet | BGR_MODE=0
                  │
                  ├──► [4. Classificação de Emoção — DPU]
                  │     Modelo: emotion_kv260.xmodel (v5, fp6)
                  │     Entrada/Saída: [1, 224, 224, 3] → [1, 7]
                  │     Ponto fixo: in_fix=5, out_fix=4
                  │     Pós-proc: Softmax (EMO_TEMP=1.15) + EMO_BIAS + EMA (0.40)
                  │
                  ▼
      [Codificação JPEG e Servidor HTTP]
        http://0.0.0.0:8080/stream.mjpg
```

## 3. Especificações Técnicas

### Hardware e Firmware

| Componente | Especificação |
| ----- | ----- |
| **Placa** | Kria KV260 (`ubuntu@192.168.10.175`) |
| **Aplicação Aceleradora** | `kv260-smartcam` (`slot 0`, `XRT_FLAT`) |
| **Montagem XCLBIN** | `/lib/firmware/xilinx/kv260-smartcam/kv260-smartcam.xclbin:/usr/lib/dpu.xclbin` |
| **Alvo DPU** | `DPUCZDX8G_ISA1_B3136` |
| **Fingerprint da DPU** | `0x101000016010406` |
| **Dispositivo de Vídeo** | `/dev/video0` (`YUYV`) |

### Modelo e Compilação (v5)

| Atributo | Valor |
| ----- | ----- |
| **Backbone** | MobileNetV2 (7 classes de emoção) |
| **Classes** | `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise` |
| **Caminho Compilado (Kria)** | `~/kv260_build/xmodel_v5/emotion_kv260.xmodel` |
| **Caminho no Container** | `/workspace/xmodel_v5/emotion_kv260.xmodel` |
| **Checksum MD5** | `bdaebd51d639724c07e951004954a11a` |
| **Compilador** | Vitis AI CPU `2.5.0.1260` (`vai_c_xir`) |
| **Subgrafos** | 3 subgrafos de dispositivo no total / 1 subgrafo de DPU |
| **Escalas Fix-Point** | `in_fix=5`, `out_fix=4` |

### Variáveis de Ambiente em Tempo de Execução

| Variável | Valor Padrão / Ativo | Descrição |
| ----- | ----- | ----- |
| `MODEL_PATH` | `/workspace/xmodel_v5/emotion_kv260.xmodel` | Caminho do `.xmodel` ativo (assume v4.2 se não definida) |
| `NORM_MODE` | `imagenet` | Esquema de normalização da entrada |
| `BGR_MODE` | `0` | Ordem dos canais (`0` = RGB, `1` = BGR) |
| `MAX_FACES` | `4` | Máximo de rostos rastreados e alternados no *round-robin* |
| `CROP_SCALE` | `1.45` | Fator de expansão da *bounding box* para recorte facial |
| `DET_THR` | `0.60` | Limiar de confiança do detector DenseBox |
| `EMA_ALPHA` | `0.40` | Fator de suavização temporal por *track* |
| `EMO_TEMP` | `1.15` | Escala de temperatura do *softmax* |
| `EMO_BIAS` | Todos `0` | JSON de viés por classe (linha de base neutra para v5) |
| `LOG_EMO` | `1` | Imprime o dicionário de probabilidades por inferência no *stdout* |
| `SAVE_CROP` | `0` | Salva recortes em disco (`1` = habilitado para coleta de dados PTQ) |

## 4. Estrutura de Diretórios (Kria KV260)

```
~/kv260_build/
├── emotion_http_stream.py                     # Runtime principal (MODEL_PATH + multi-rosto)
├── emotion_http_stream.py.bak_v4_2            # Backup anterior ao v5
├── emotion_http_stream.py.bak_1face_20261230_1509
├── run_stream_v5_daemon.sh                    # Lançador headless principal (slot 0 + v5 + MAX_FACES=4)
├── run_stream_v5_daemon.sh.bak                # Backup antes do MAX_FACES=4
├── run_stream_v5.sh                           # Lançador interativo v5 (-it)
├── run_stream_v4_2.sh                         # Lançador de fallback v4.2
├── xmodel_v5/
│   ├── emotion_kv260.xmodel                   # Modelo v5 ativo (fp6)
│   └── md5sum.txt                             # bdaebd51d639724c07e951004954a11a
└── xmodel/                                    # Modelo v4.2 de fallback seguro
    ├── emotion_kv260.xmodel
    └── md5sum.txt
```

**Artefatos Externos de Build:**

* **Host Compilador EC2:** `ubuntu@100.55.55.224` (sessão `tmux` `vitis_v4`), `/home/ubuntu/kv260_vitis_ai/compiled_v5_kv260_fp6/`
* **Espelho Local no Windows:** `C:\Users\robis\kv260_v5_xmodel\`

## 5. Início Rápido e Operação Diária

### Execução Manual

```bash
ssh ubuntu@192.168.10.175
cd ~/kv260_build/xmodel_v5 && md5sum -c md5sum.txt
~/kv260_build/run_stream_v5_daemon.sh
```

Abra o stream MJPEG ao vivo em um navegador na mesma rede local (LAN):

```
http://192.168.10.175:8080/stream.mjpg
```

### Checklist de Verificação

```bash
# Confirmar que o kv260-smartcam está carregado no slot 0
sudo xmutil listapps

# Verificar a integridade do modelo v5
(cd ~/kv260_build/xmodel_v5 && md5sum -c md5sum.txt)

# Verificar se o lançador inclui checagem do slot 0 e MAX_FACES=4
grep -nE "xmutil|MAX_FACES" ~/kv260_build/run_stream_v5_daemon.sh
```

Saída esperada:

* `kv260-smartcam` listado no slot `0`.
* `emotion_kv260.xmodel: OK`.
* Stream HTTP acessível na porta `8080` sem erros `CHECK fingerprint fail`.

## 6. Inicialização Automática no Boot (`systemd`)

Unidade de serviço: `/etc/systemd/system/kv260-emotion-v5.service`

```bash
# Verificar status e habilitação no boot
systemctl is-enabled kv260-emotion-v5.service
systemctl status kv260-emotion-v5.service

# Acompanhar logs ao vivo
sudo journalctl -u kv260-emotion-v5.service -f

# Comandos de controle
sudo systemctl restart kv260-emotion-v5.service
sudo systemctl stop kv260-emotion-v5.service
sudo systemctl disable kv260-emotion-v5.service
```

> **Nota:** Garanta que o `sudo` sem senha (`NOPASSWD`) esteja configurado para `xmutil` e `docker` para que o serviço execute de forma não interativa durante o boot.

## 7. Fluxo de Recompilação (Referência EC2)

Caso um futuro modelo quantizado/PTQ (`*_int.xmodel`) precise ser compilado para a DPU da KV260, sempre forneça o JSON explícito com o *fingerprint*:

```bash
sudo docker run --rm -it \
  -v /home/ubuntu/kv260_vitis_ai:/workspace \
  -w /workspace \
  xilinx/vitis-ai-cpu:2.5.0.1260 \
  bash -c '
    set -e
    export PATH="/opt/vitis_ai/conda/envs/vitis-ai-pytorch/bin:$PATH"
    mkdir -p /workspace/compiled_v5_kv260_fp6
    printf "{\"fingerprint\":\"0x101000016010406\"}\n" > /workspace/compiled_v5_kv260_fp6/arch.json
    vai_c_xir \
      -x /workspace/quantized_v5/MobileNetV2_int.xmodel \
      -a /workspace/compiled_v5_kv260_fp6/arch.json \
      -o /workspace/compiled_v5_kv260_fp6 \
      -n emotion_kv260
    (cd /workspace/compiled_v5_kv260_fp6 && md5sum emotion_kv260.xmodel > md5sum.txt)
  '
```

## 8. Solução de Problemas e Rollback

### Problemas Comuns

| Sintoma | Causa | Solução |
| ----- | ----- | ----- |
| `CHECK fingerprint fail ! model_fingerprint ...0407 dpu_fingerprint ...0406` | Compilado com o `arch.json` padrão do container | Recompile com `{"fingerprint":"0x101000016010406"}` explícito |
| Apenas 1 rosto detectado mesmo com várias pessoas | `MAX_FACES` não definida (padrão `1`) ou `DET_THR` alto | Confirme `-e MAX_FACES=4` no lançador; teste `DET_THR=0.45` se necessário |
| Logs parecem oscilar com 3+ rostos | Inferência em *round-robin* alterna entre rostos distintos | Comportamento normal; o estado EMA é isolado por ID de *track* (`tid`) |
| Serviço `systemd` falha no boot | `sudo` pedindo senha para `xmutil`/`docker` | Configure `NOPASSWD` ou ajuste as permissões da unidade |

### Rollback Instantâneo para v4.2

```bash
sudo systemctl stop kv260-emotion-v5.service 2>/dev/null || true
cd ~/kv260_build
cp emotion_http_stream.py.bak_v4_2 emotion_http_stream.py
~/kv260_build/run_stream_v4_2.sh
```
