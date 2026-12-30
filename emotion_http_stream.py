import glob
import http.server
import io
import json
import os
import socketserver
import subprocess
import threading
import time
import traceback
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import vart
import xir

LATEST_JPEG = None
FRAME_LOCK = threading.Lock()
DPU_LOCK = threading.Lock()
CLIENT_COUNT = 0

DET_MODEL_DEFAULT = (
    "/opt/xilinx/kv260-smartcam/share/vitis_ai_library/models/"
    "densebox_640_360/densebox_640_360.xmodel"
)


def load_runner(model_path):
    graph = xir.Graph.deserialize(model_path)
    root = graph.get_root_subgraph()
    dpu = [
        s for s in root.toposort_child_subgraph()
        if s.has_attr("device") and s.get_attr("device") == "DPU"
    ][0]
    runner = vart.Runner.create_runner(dpu, "run")
    in_t = runner.get_input_tensors()[0]
    out_tensors = runner.get_output_tensors()
    in_fix = in_t.get_attr("fix_point") if in_t.has_attr("fix_point") else 0
    return graph, runner, in_t, out_tensors, in_fix


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def nms_boxes(boxes, scores, iou_thr=0.35):
    if not boxes:
        return []
    order = np.argsort(scores)[::-1]
    keep = []
    for idx in order:
        b = boxes[idx]
        if all(iou(b, boxes[k]) < iou_thr for k in keep):
            keep.append(idx)
    return [boxes[i] for i in keep]


def detect_faces_densebox(runner, in_t, out_tensors, in_fix, rgb_img, score_thr=0.55):
    _, h, w, _ = in_t.dims
    src_w, src_h = rgb_img.size
    arr = np.asarray(rgb_img.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    mean = np.array([104.0, 117.0, 123.0], dtype=np.float32)
    norm = arr[..., ::-1] - mean
    quant = np.clip(np.round(norm * (2.0 ** in_fix)), -128, 127).astype(np.int8)[None, ...]

    inp = [np.ascontiguousarray(quant, dtype=np.int8)]
    outs = [np.empty(tuple(t.dims), dtype=np.int8) for t in out_tensors]
    with DPU_LOCK:
        job_id = runner.execute_async(inp, outs)
        runner.wait(job_id)

    score_map = None
    bbox_map = None
    for t, o in zip(out_tensors, outs):
        dims = list(t.dims)
        fix = t.get_attr("fix_point") if t.has_attr("fix_point") else 0
        arr_o = o[0].astype(np.float32) / (2.0 ** fix)
        if dims[-1] == 2 and score_map is None:
            score_map = arr_o
        elif dims[-1] == 4 and bbox_map is None:
            bbox_map = arr_o

    if score_map is None or bbox_map is None:
        return []

    gh, gw, _ = score_map.shape
    probs = np.exp(score_map - np.max(score_map, axis=-1, keepdims=True))
    probs /= np.maximum(1e-6, np.sum(probs, axis=-1, keepdims=True))
    fg = probs[..., 1]

    ys, xs = np.where(fg >= score_thr)
    if ys.size == 0:
        return []

    boxes = []
    scores = []
    stride_x = src_w / float(gw)
    stride_y = src_h / float(gh)
    for y, x in zip(ys, xs):
        dx0, dy0, dx1, dy1 = bbox_map[y, x]
        x1 = (x * stride_x) + dx0 * (src_w / float(w))
        y1 = (y * stride_y) + dy0 * (src_h / float(h))
        x2 = (x * stride_x) + dx1 * (src_w / float(w))
        y2 = (y * stride_y) + dy1 * (src_h / float(h))
        if max(abs(dx0), abs(dx1)) <= 2.0 and (x2 <= x1 or (x2 - x1) < 8):
            cx = (x + 0.5) / float(gw)
            cy = (y + 0.5) / float(gh)
            bw = max(0.08, abs(dx1 - dx0))
            bh = max(0.08, abs(dy1 - dy0))
            x1 = (cx - bw * 0.5) * src_w
            y1 = (cy - bh * 0.5) * src_h
            x2 = (cx + bw * 0.5) * src_w
            y2 = (cy + bh * 0.5) * src_h
        xi1 = max(0, min(src_w - 2, int(round(x1))))
        yi1 = max(0, min(src_h - 2, int(round(y1))))
        xi2 = max(xi1 + 24, min(src_w - 1, int(round(x2))))
        yi2 = max(yi1 + 24, min(src_h - 1, int(round(y2))))
        if (xi2 - xi1) >= 28 and (yi2 - yi1) >= 28:
            boxes.append((xi1, yi1, xi2, yi2))
            scores.append(float(fg[y, x]))

    return nms_boxes(boxes, scores, iou_thr=0.35)


def predict_emotion(
    runner,
    in_t,
    out_tensors,
    in_fix,
    crop_rgb,
    labels,
    norm_mode="imagenet",
    bgr_mode=False,
    prev_probs=None,
    ema_alpha=0.55,
):
    _, h, w, _ = in_t.dims
    arr = np.asarray(crop_rgb.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    if bgr_mode:
        arr = arr[..., ::-1]

    if norm_mode == "raw255":
        norm = arr
    elif norm_mode == "minus1_1":
        norm = (arr / 127.5) - 1.0
    else:
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = (arr / 255.0 - mean) / std

    quant = np.clip(np.round(norm * (2.0 ** in_fix)), -128, 127).astype(np.int8)[None, ...]
    inp = [np.ascontiguousarray(quant, dtype=np.int8)]
    out_t = out_tensors[0]
    out_fix = out_t.get_attr("fix_point") if out_t.has_attr("fix_point") else 0
    outs = [np.empty(tuple(out_t.dims), dtype=np.int8)]

    with DPU_LOCK:
        job_id = runner.execute_async(inp, outs)
        runner.wait(job_id)

    logits = outs[0][0].astype(np.float32) / (2.0 ** out_fix)
    _emo_temp = float(os.environ.get("EMO_TEMP", "1.0"))
    _emo_temp = _emo_temp if _emo_temp > 1e-6 else 1.0
    _raw_bias = os.environ.get("EMO_BIAS", "").strip()
    if _raw_bias:
        try:
            _parsed = json.loads(_raw_bias)
            if isinstance(_parsed, dict) and isinstance(labels, dict):
                _bias = np.array([float(_parsed.get(labels.get(str(i), labels.get(i, "")), 0.0)) for i in range(len(logits))], dtype=np.float32)
            elif isinstance(_parsed, list) and len(_parsed) == len(logits):
                _bias = np.array([float(x) for x in _parsed], dtype=np.float32)
            else:
                _bias = None
        except Exception:
            _parts = [float(x) for x in _raw_bias.split(",") if x.strip()]
            _bias = np.array(_parts, dtype=np.float32) if len(_parts) == len(logits) else None
        if _bias is not None:
            logits = logits + _bias
    scaled_logits = logits / _emo_temp
    probs = np.exp(scaled_logits - np.max(scaled_logits))
    probs /= np.sum(probs)

    if prev_probs is not None and prev_probs.shape == probs.shape:
        smooth_probs = (ema_alpha * probs) + ((1.0 - ema_alpha) * prev_probs)
    else:
        smooth_probs = probs

    idx = int(np.argmax(smooth_probs))
    label = labels.get(str(idx), str(idx)) if isinstance(labels, dict) else str(idx)

    if os.environ.get("LOG_EMO", "1") == "1":
        d = {labels.get(str(i), str(i)): round(float(smooth_probs[i]), 3) for i in range(len(smooth_probs))}
        ch = "BGR" if bgr_mode else "RGB"
        print(f"[EMO norm={norm_mode} ch={ch} in_fix={in_fix} out_fix={out_fix}] {d}", flush=True)

    return label, float(smooth_probs[idx]), smooth_probs


class FaceTracker:
    def __init__(self, alpha=0.55, size_alpha=0.35, max_missed=6, max_tracks=4):
        self.alpha = alpha
        self.size_alpha = size_alpha
        self.max_missed = max_missed
        self.max_tracks = max_tracks
        self.next_id = 1
        self.tracks = {}

    def update(self, detections):
        matched_tracks = set()
        matched_dets = set()
        pairs = []
        for tid, tr in self.tracks.items():
            for di, dbox in enumerate(detections):
                score = iou(tr["box"], dbox)
                if score >= 0.25:
                    pairs.append((score, tid, di))
        pairs.sort(reverse=True, key=lambda x: x[0])

        for _, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)
            tr = self.tracks[tid]
            ox1, oy1, ox2, oy2 = tr["box"]
            nx1, ny1, nx2, ny2 = detections[di]

            ocx, ocy = (ox1 + ox2) * 0.5, (oy1 + oy2) * 0.5
            ncx, ncy = (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5
            cx = ocx * (1.0 - self.alpha) + ncx * self.alpha
            cy = ocy * (1.0 - self.alpha) + ncy * self.alpha

            ow, oh = max(1, ox2 - ox1), max(1, oy2 - oy1)
            nw, nh = max(1, nx2 - nx1), max(1, ny2 - ny1)
            sw = ow * (1.0 - self.size_alpha) + nw * self.size_alpha
            sh = oh * (1.0 - self.size_alpha) + nh * self.size_alpha

            tr["box"] = (
                int(round(cx - sw * 0.5)),
                int(round(cy - sh * 0.5)),
                int(round(cx + sw * 0.5)),
                int(round(cy + sh * 0.5)),
            )
            tr["missed"] = 0
            tr["age"] += 1

        for di, dbox in enumerate(detections):
            if di not in matched_dets and len(self.tracks) < self.max_tracks:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    "box": dbox,
                    "missed": 0,
                    "label": "scanning",
                    "score": 0.0,
                    "probs": None,
                    "age": 0,
                }

        to_remove = []
        for tid, tr in self.tracks.items():
            if tid not in matched_tracks:
                tr["missed"] += 1
                if tr["missed"] > self.max_missed:
                    to_remove.append(tid)
        for tid in to_remove:
            del self.tracks[tid]
        return self.tracks


def draw_tracks(img, tracks):
    w, h = img.size
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    for tid, tr in tracks.items():
        x1, y1, x2, y2 = tr["box"]
        x1 = max(0, min(w - 2, int(x1)))
        y1 = max(0, min(h - 2, int(y1)))
        x2 = max(x1 + 2, min(w - 1, int(x2)))
        y2 = max(y1 + 2, min(h - 1, int(y2)))

        color = (0, 255, 0) if tr["missed"] == 0 else (255, 200, 0)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        txt = f"#{tid} {tr['label']} ({tr['score']:.2f})"
        box_h = 18
        if y1 >= box_h + 2:
            top = y1 - box_h
            bot = y1
        else:
            top = min(h - box_h - 1, max(0, y2))
            bot = min(h - 1, top + box_h)

        lx1 = max(0, min(w - 2, x1))
        lx2 = max(lx1 + 10, min(w - 1, lx1 + max(140, len(txt) * 7)))
        if bot > top and lx2 > lx1:
            draw.rectangle([lx1, top, lx2, bot], fill=(0, 0, 0))
            draw.text((lx1 + 4, top + 3), txt, fill=(255, 255, 255), font=font)
    return img


def read_exact(stream, n):
    chunks = []
    rem = n
    while rem > 0:
        data = stream.read(rem)
        if not data:
            return None
        chunks.append(data)
        rem -= len(data)
    return b"".join(chunks)


def build_cam_cmd(dev, mode, width, height, fps):
    if mode == "mjpeg":
        return [
            "gst-launch-1.0", "-q",
            "v4l2src", f"device={dev}", "!",
            "image/jpeg,width=640,height=480,framerate=15/1", "!",
            "jpegdec", "!", "videoconvert", "!", "videoscale", "!",
            f"video/x-raw,format=RGB,width={width},height={height}", "!",
            "fdsink", "fd=1",
        ]
    return [
        "gst-launch-1.0", "-q",
        "v4l2src", f"device={dev}", "!",
        f"video/x-raw,format=YUY2,width={width},height={height},framerate={fps}/1", "!",
        "videoconvert", "!",
        f"video/x-raw,format=RGB,width={width},height={height}", "!",
        "fdsink", "fd=1",
    ]


def list_calib_images(calib_dir="/workspace/calib"):
    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        files.extend(glob.glob(os.path.join(calib_dir, ext)))
    return sorted(set(files))


def run_calib_fallback(emo_runner, emo_in, emo_out, emo_fix, labels, width, height, norm_mode, bgr_mode):
    global LATEST_JPEG
    images = list_calib_images("/workspace/calib")
    if not images:
        time.sleep(1.0)
        return
    idx = 0
    while True:
        path = images[idx % len(images)]
        idx += 1
        src = Image.open(path).convert("RGB")
        canvas = Image.new("RGB", (width, height), (20, 20, 20))
        scale = min((width * 0.6) / max(1, src.width), (height * 0.8) / max(1, src.height))
        nw, nh = max(1, int(src.width * scale)), max(1, int(src.height * scale))
        resized = src.resize((nw, nh), Image.Resampling.BILINEAR)
        ox, oy = (width - nw) // 2, (height - nh) // 2
        canvas.paste(resized, (ox, oy))
        label, score, _ = predict_emotion(
            emo_runner, emo_in, emo_out, emo_fix, resized, labels, norm_mode, bgr_mode=bgr_mode
        )
        tracks = {1: {"box": (ox, oy, ox + nw, oy + nh), "missed": 0, "age": 2, "label": label, "score": score}}
        draw_tracks(canvas, tracks)
        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=65)
        with FRAME_LOCK:
            LATEST_JPEG = buf.getvalue()
        time.sleep(2.0)


def capture_loop(model_path, labels_path, width=640, height=360, fps=30):
    global LATEST_JPEG
    try:
        with open(labels_path, "r", encoding="utf-8") as f:
            labels = json.load(f)

        _eg, emo_runner, emo_in, emo_out, emo_fix = load_runner(model_path)
        print(f"[DPU-EMO] OK dims={emo_in.dims}->{emo_out[0].dims}", flush=True)

        det_model = os.environ.get("DET_MODEL", DET_MODEL_DEFAULT)
        det_runner = det_in = det_out = det_fix = None
        _dg = None
        if os.path.exists(det_model):
            _dg, det_runner, det_in, det_out, det_fix = load_runner(det_model)
            print(f"[DPU-DET] OK {det_model} dims={det_in.dims}", flush=True)
        else:
            print(f"[DPU-DET] Nao encontrado em {det_model}, usando ROI central", flush=True)

        cam_dev = os.environ.get("CAM_DEV", "/dev/video0")
        cam_mode = os.environ.get("CAM_MODE", "yuyv").lower()
        norm_mode = os.environ.get("NORM_MODE", "imagenet").lower()
        bgr_mode = os.environ.get("BGR_MODE", "0") == "1"
        ema_alpha = float(os.environ.get("EMA_ALPHA", os.environ.get("EMO_ALPHA", "0.55")))
        crop_scale = float(os.environ.get("CROP_SCALE", "1.35"))
        det_thr = float(os.environ.get("DET_THR", "0.55"))
        allow_fallback = os.environ.get("USE_CALIB_FALLBACK", "0") == "1"
        max_faces = int(os.environ.get("MAX_FACES", "1"))

        frame_bytes = width * height * 3
        tracker = FaceTracker(alpha=0.55, size_alpha=0.35, max_missed=6, max_tracks=max(1, max_faces))
        frame_idx = 0
        fails = 0

        while True:
            cmd = build_cam_cmd(cam_dev, cam_mode, width, height, fps)
            print(f"[CAM] Captura ao vivo em {cam_dev} ({cam_mode}) norm={norm_mode} bgr={int(bgr_mode)} ema={ema_alpha}", flush=True)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            got_frame = False
            try:
                while True:
                    raw = read_exact(proc.stdout, frame_bytes)
                    if raw is None:
                        break
                    got_frame = True
                    fails = 0
                    img = Image.frombytes("RGB", (width, height), raw)
                    frame_idx += 1

                    if frame_idx % 6 == 1:
                        if det_runner is not None:
                            dets = detect_faces_densebox(
                                det_runner, det_in, det_out, det_fix, img, score_thr=det_thr
                            )
                        else:
                            bw, bh = int(width * 0.28), int(height * 0.56)
                            x1, y1 = (width - bw) // 2, int(height * 0.16)
                            dets = [(x1, y1, x1 + bw, y1 + bh)]
                        tracks = tracker.update(dets)
                    else:
                        tracks = tracker.tracks

                    active_ids = [tid for tid, tr in tracks.items() if tr["missed"] == 0][:max_faces]
                    if active_ids and (frame_idx % 6 == 4):
                        tid = active_ids[(frame_idx // 6) % len(active_ids)]
                        tr = tracks[tid]
                        x1, y1, x2, y2 = tr["box"]
                        bw_box = max(2, int(x2 - x1))
                        bh_box = max(2, int(y2 - y1))
                        side = max(4, int(max(bw_box, bh_box) * crop_scale))
                        cx = (x1 + x2) * 0.5
                        cy = (y1 + y2) * 0.5
                        sx1 = int(round(cx - side * 0.5))
                        sy1 = int(round(cy - side * 0.5))
                        sx2 = sx1 + side
                        sy2 = sy1 + side

                        ix1 = max(0, sx1)
                        iy1 = max(0, sy1)
                        ix2 = min(width, sx2)
                        iy2 = min(height, sy2)
                        if ix2 > ix1 and iy2 > iy1:
                            patch = img.crop((ix1, iy1, ix2, iy2))
                            pad_l = ix1 - sx1
                            pad_t = iy1 - sy1
                            pad_r = sx2 - ix2
                            pad_b = sy2 - iy2
                            arr_p = np.asarray(patch, dtype=np.uint8)
                            arr_p = np.pad(arr_p, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
                            sq = Image.fromarray(arr_p, mode="RGB").resize((side, side), Image.Resampling.BILINEAR)
                        else:
                            sq = Image.new("RGB", (side, side), (114, 114, 114))

                        _save_label = os.environ.get("SAVE_LABEL", "").strip()
                        _save_every = int(os.environ.get("SAVE_EVERY", "5"))
                        _save_max = int(os.environ.get("SAVE_MAX", "30"))
                        if os.environ.get("SAVE_CROP", "1") == "1":
                            if _save_label:
                                if frame_idx % _save_every == 0:
                                    _out_dir = f"/workspace/stream_crops_v5/{_save_label}"
                                    os.makedirs(_out_dir, exist_ok=True)
                                    _cnt = len([_f for _f in os.listdir(_out_dir) if _f.endswith(".jpg")])
                                    if _cnt < _save_max:
                                        _fn = os.path.join(_out_dir, f"crop_{_cnt+1:03d}.jpg")
                                        sq.save(_fn, quality=92)
                                        print(f"[SAVE] {_save_label} {_cnt+1}/{_save_max} -> {_fn}", flush=True)
                                    elif _cnt == _save_max and frame_idx % (_save_every * 5) == 0:
                                        print(f"[SAVE] CONCLUIDO: {_save_max} fotos em {_out_dir} (Ctrl+C para parar)", flush=True)
                            elif frame_idx % 60 == 4:
                                sq.save("/workspace/debug_crop.jpg", quality=90)

                        label, score, smooth_probs = predict_emotion(
                            emo_runner, emo_in, emo_out, emo_fix,
                            sq,
                            labels,
                            norm_mode=norm_mode,
                            bgr_mode=bgr_mode,
                            prev_probs=tr.get("probs"),
                            ema_alpha=ema_alpha,
                        )
                        tr["label"] = label
                        tr["score"] = score
                        tr["probs"] = smooth_probs

                    draw_tracks(img, tracks)
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=65)
                    with FRAME_LOCK:
                        LATEST_JPEG = buf.getvalue()
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()

            if not got_frame:
                fails += 1
                print(f"[CAM] Falha em {cam_dev} (tentativa {fails})", flush=True)
                if allow_fallback and fails >= 3:
                    run_calib_fallback(
                        emo_runner, emo_in, emo_out, emo_fix, labels, width, height, norm_mode, bgr_mode
                    )
            time.sleep(0.5)
    except Exception:
        traceback.print_exc()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        global CLIENT_COUNT
        if self.path not in ("/", "/stream.mjpg"):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        with FRAME_LOCK:
            CLIENT_COUNT += 1
            cid = CLIENT_COUNT
        print(f"[HTTP] Cliente #{cid} conectado de {self.client_address}", flush=True)

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            while True:
                with FRAME_LOCK:
                    frame = LATEST_JPEG
                if frame is not None:
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header + frame + b"\r\n")
                    self.wfile.flush()
                time.sleep(0.12)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            print(f"[HTTP] Cliente #{cid} desconectou", flush=True)

    def log_message(self, *args):
        return


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    t = threading.Thread(
        target=capture_loop,
        args=(os.environ.get("MODEL_PATH", "/workspace/xmodel/emotion_kv260.xmodel"), "/workspace/checkpoints/labels.json"),
        daemon=True,
    )
    t.start()

    server = ThreadingHTTPServer(("0.0.0.0", 8080), Handler)
    print("[HTTP] Rodando em http://0.0.0.0:8080/stream.mjpg", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
