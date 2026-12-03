"""YOLO 池子识别：PoolYoloRecognizer（onnxruntime，CPU）。

默认识别路径：
  models/pool16.onnx   16 类统一模型（鹰/大王/小王/2/A/K/Q/J/10/9/8/7/6/5/4/3）

兼容路径：
  models/pool15.onnx   15 类牌角字形（大王/小王/2/A/K/Q/J/10/9/8/7/6/5/4/3）
  鹰章                彩色模板检测或 eagle.onnx

流程：池子 ROI → letterbox 到模型输入尺寸 → onnxruntime 推理 → 解码+NMS →
坐标映射回 ROI → Counter。

级联（pool_yolo_cascade=true，默认）：
  fast(320) 一线快模型先读；命中 大王/小王/鹰 或任一框置信度 < cascade_conf
  或"有字形但读空"时，用 fallback(默认 balanced=416) 复读整池并以其结果为准。
  两档共用同一份 pool16 训练权重的不同输入尺寸导出，无需第二个模型。

懒加载：模型文件缺失或 onnxruntime 未安装时 available=False，调用方回退模板匹配。
pool_yolo_model=auto 时优先 pool16，缺失则回退 pool15。
"""
import os
from collections import Counter

import cv2
import numpy as np

from .paths import MODELS_DIR
from .recognizer import glyph_blobs
from .vision_engine import roi_has_red, stroke_blue

MODEL_DIR = MODELS_DIR
POOL15_ONNX = os.path.join(MODEL_DIR, "pool15.onnx")
POOL16_ONNX = os.path.join(MODEL_DIR, "pool16.onnx")
EAGLE_ONNX = os.path.join(MODEL_DIR, "eagle.onnx")
IMGSZ = 640
CONF = 0.35
IOU = 0.45
EAGLE_TEMPLATE_THRESHOLD = 0.50
EAGLE_TEMPLATE_SCALES = np.linspace(0.50, 0.74, 4)

# 识别结果状态（供流式调度提交侧判定）：
#   empty     空池（无字形且无红），可直接确认
#   ok        有模型读数，可提交
#   suspicious 有字形/红色但两级模型都读空 —— 不提交，等待重试，
#             避免"漏牌永久丢失"（记牌器只做减法）
STATUS_EMPTY = "empty"
STATUS_OK = "ok"
STATUS_SUSPICIOUS = "suspicious"


def _letterbox(img, size=IMGSZ):
    """等比缩放 + 居中填充到 size×size，返回 (画布, scale, x0, y0)。"""
    h, w = img.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    x0, y0 = (size - nw) // 2, (size - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas, scale, x0, y0


def _variant_chain(variant, base, model_dir=MODEL_DIR):
    """按变体优先级给出候选 onnx 路径（fast=320 / balanced=416 / accurate=640）。"""
    fast = os.path.join(model_dir, f"{base}_fast.onnx")
    balanced = os.path.join(model_dir, f"{base}_balanced.onnx")
    accurate = os.path.join(model_dir, f"{base}.onnx")
    if variant == "accurate":
        return [accurate]
    if variant == "balanced":
        return [balanced, accurate]
    if variant == "fast":
        return [fast, accurate]
    return [accurate, balanced, fast]


class PoolYoloRecognizer:
    def __init__(self, config, recognizer=None, model_dir=MODEL_DIR):
        self.config = config
        self.recognizer = recognizer  # CardRecognizer，鹰模型缺失时回退 detect_eagles 用
        self.model_dir = model_dir
        self._sess15 = None
        self._sess_acc = None          # 级联兜底会话（仅 pool16 级联模式）
        self._sess_eagle = None
        self._sess_acc3 = None         # 640 精确模型（标红自动复核用，懒加载）
        self._imgsz = {}
        self._loaded_path = {}         # attr -> 实际加载的模型文件路径（判重/判级联生效）
        self._threads = 2
        self.model_kind = self._model_kind()
        self.keys = self._model_keys()
        self.eagle_mode = "model" if self.model_kind == "pool16" else self._eagle_mode()
        self.cascade = False
        self._cascade_conf = 0.5
        self._cascade_classes = set(("大王", "小王", "鹰"))
        self._init_sessions()

    # ---------- 加载 ----------
    def _model_kind(self):
        mode = (self.config.data.get("pool_yolo_model") or "auto").lower()
        if mode not in ("auto", "pool15", "pool16"):
            mode = "auto"
        if mode == "auto":
            pool16 = os.path.join(self.model_dir, "pool16.onnx")
            return "pool16" if os.path.exists(pool16) else "pool15"
        return mode

    def _model_keys(self):
        if self.model_kind == "pool16":
            return list(self.config.row_order)
        return [k for k in self.config.row_order if k != "鹰"]

    def _eagle_mode(self):
        mode = (self.config.data.get("pool_eagle_mode") or "template").lower()
        if mode not in ("template", "onnx", "off"):
            mode = "template"
        if self.config.mode == "无鹰" or "鹰" not in self.config.row_order:
            mode = "off"
        return mode

    def _variant(self, name, default="balanced"):
        v = (self.config.data.get(name) or default).lower()
        return v if v in ("accurate", "balanced", "fast") else default

    def _init_sessions(self):
        try:
            import onnxruntime as ort
        except Exception:
            print("[pool_yolo] onnxruntime 未安装，池子识别回退模板匹配")
            return
        variant = self._variant("pool_yolo_variant", "balanced")
        # 级联：fast 一线 + fallback 兜底（仅 pool16 统一模型支持）
        self.cascade = (bool(self.config.data.get("pool_yolo_cascade", True))
                        and self.model_kind == "pool16")
        if self.cascade:
            primary_variant = "fast"
            fallback_variant = self._variant("pool_yolo_fallback_variant", "balanced")
        else:
            primary_variant = variant
            fallback_variant = None
        try:
            self._cascade_conf = float(
                self.config.data.get("pool_yolo_cascade_conf", 0.5))
        except Exception:
            self._cascade_conf = 0.5
        classes = self.config.data.get("pool_yolo_cascade_classes")
        if isinstance(classes, (list, tuple)):
            self._cascade_classes = set(classes)
        providers = ort.get_available_providers()
        cpu_providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in providers else providers
        session_options = self._session_options(ort)

        session_specs = [("_sess15", _variant_chain(primary_variant, self.model_kind,
                                                    self.model_dir))]
        if self.cascade and fallback_variant:
            session_specs.append(("_sess_acc", _variant_chain(
                fallback_variant, self.model_kind, self.model_dir)))
        if self.eagle_mode == "onnx":
            session_specs.append(("_sess_eagle", _variant_chain(
                variant, "eagle", self.model_dir)))

        loaded = set()
        for attr, paths in session_specs:
            path = next((p for p in paths if os.path.exists(p)), None)
            if path is None or path in loaded:
                continue
            try:
                sess = ort.InferenceSession(
                    path, sess_options=session_options, providers=cpu_providers)
                setattr(self, attr, sess)
                self._loaded_path[attr] = path
                self._imgsz[attr] = self._session_imgsz(sess)
                loaded.add(path)
                thread_desc = self._threads if self._threads > 0 else "default"
                print(f"[pool_yolo] 加载 {os.path.basename(path)} "
                      f"imgsz={self._imgsz[attr]} threads={thread_desc}")
            except Exception as e:
                print(f"[pool_yolo] 加载 {path} 失败: {e}")
        # 兜底会话与一线会话同文件时级联退化为单档
        if (self.cascade and self._sess_acc is not None
                and self._loaded_path.get("_sess_acc") == self._loaded_path.get("_sess15")):
            self.cascade = False

    def _session_options(self, ort):
        opts = ort.SessionOptions()
        try:
            threads = int(self.config.data.get("pool_yolo_threads", 2) or 0)
        except Exception:
            threads = 2
        self._threads = threads
        if threads > 0:
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return opts

    def _session_imgsz(self, sess):
        shape = sess.get_inputs()[0].shape
        for dim in reversed(shape):
            if isinstance(dim, int) and dim > 0:
                return int(dim)
        return IMGSZ

    @property
    def available(self):
        return self._sess15 is not None

    def describe(self):
        if self.cascade and self._sess_acc is not None:
            acc = os.path.basename(self._loaded_path.get("_sess_acc", "?"))
            fast = os.path.basename(self._loaded_path.get("_sess15", "?"))
            return f"YOLO（pool16 级联 {fast} → {acc}）"
        if self.model_kind == "pool16":
            return "YOLO（pool16 单模型）"
        if self.eagle_mode == "onnx" and self._sess_eagle is not None:
            eagle = "eagle ONNX"
        elif self.eagle_mode == "template" and self.recognizer is not None:
            eagle = "鹰模板"
        elif self.eagle_mode == "off":
            eagle = "不识别鹰"
        else:
            eagle = "鹰不可用"
        return f"YOLO（pool15 + {eagle}）"

    # ---------- 推理 ----------
    def recognize(self, roi_bgr):
        """识别一块出牌池 ROI 图，返回完整 Counter（兼容旧接口，不含状态）。"""
        return self.recognize_status(roi_bgr)[0]

    def recognize_status(self, roi_bgr):
        """识别一块出牌池 ROI，返回 (Counter, status)。

        status: STATUS_EMPTY / STATUS_OK / STATUS_SUSPICIOUS（见模块常量注释）。
        """
        if roi_bgr is None or roi_bgr.size == 0:
            return Counter(), STATUS_EMPTY
        has_red = roi_has_red(roi_bgr)
        has_glyph = bool(glyph_blobs(roi_bgr))
        if not has_glyph and not has_red:
            return Counter(), STATUS_EMPTY
        cnt = Counter()
        run_main = has_glyph or (self.model_kind == "pool16" and has_red)
        if run_main:
            cnt, confs = self._detect_full(
                roi_bgr, self._sess15, len(self.keys), self.keys,
                self._imgsz.get("_sess15", IMGSZ))
            if self.cascade and self._sess_acc is not None:
                flagged = (any(k in self._cascade_classes for k in cnt)
                           or any(c < self._cascade_conf for c in confs)
                           or (not cnt and has_glyph))
                if flagged:
                    cnt2, _confs2 = self._detect_full(
                        roi_bgr, self._sess_acc, len(self.keys), self.keys,
                        self._imgsz.get("_sess_acc", IMGSZ))
                    cnt = cnt2  # 兜底结果整体替换，避免双模型重复计数
        if self.model_kind == "pool16":
            if not cnt and (has_glyph or has_red):
                return cnt, STATUS_SUSPICIOUS
            return cnt, STATUS_OK
        # pool15 兼容路径：鹰走独立通道
        if self.eagle_mode == "onnx" and self._sess_eagle is not None:
            if has_red:
                ecnt, _ = self._detect_full(
                    roi_bgr, self._sess_eagle, 1, ("鹰",),
                    self._imgsz.get("_sess_eagle", IMGSZ))
                cnt += ecnt
        elif self.eagle_mode == "template" and self.recognizer is not None and has_red:
            hits = self.recognizer.detect_eagles(
                roi_bgr, threshold=EAGLE_TEMPLATE_THRESHOLD,
                scales=EAGLE_TEMPLATE_SCALES)
            if hits:
                cnt["鹰"] += len(hits)
        if not cnt and (has_glyph or has_red):
            return cnt, STATUS_SUSPICIOUS
        return cnt, STATUS_OK

    def _detect(self, roi_bgr, sess, nc, keys, imgsz=IMGSZ):
        """旧接口：只返回 Counter（含大/小王笔画色判别）。"""
        return self._detect_full(roi_bgr, sess, nc, keys, imgsz)[0]

    def _load_accurate(self):
        """懒加载 640 精确模型（标红自动复核用）；不可用返回 None。"""
        if self._sess_acc3 is not None:
            return self._sess_acc3
        if self.model_kind != "pool16":
            return None
        path = os.path.join(self.model_dir, "pool16.onnx")
        if not os.path.exists(path):
            print("[pool_yolo] 复核模型 pool16.onnx 缺失，自动复核不可用")
            return None
        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
            cpu = (["CPUExecutionProvider"] if "CPUExecutionProvider" in providers
                   else providers)
            sess = ort.InferenceSession(
                path, sess_options=self._session_options(ort), providers=cpu)
            self._sess_acc3 = sess
            self._imgsz["_sess_acc3"] = self._session_imgsz(sess)
            print(f"[pool_yolo] 加载复核模型 pool16.onnx "
                  f"imgsz={self._imgsz['_sess_acc3']}")
        except Exception as e:
            print(f"[pool_yolo] 加载复核模型失败: {e}")
        return self._sess_acc3

    def recognize_accurate(self, roi_bgr):
        """640 精确模型复读（标红自动复核）。返回 (Counter, status) 或 None（不可用）。"""
        if roi_bgr is None or roi_bgr.size == 0:
            return Counter(), STATUS_EMPTY
        sess = self._load_accurate()
        if sess is None:
            return None
        has_red = roi_has_red(roi_bgr)
        has_glyph = bool(glyph_blobs(roi_bgr))
        if not has_glyph and not has_red:
            return Counter(), STATUS_EMPTY
        cnt, _confs = self._detect_full(
            roi_bgr, sess, len(self.keys), self.keys,
            self._imgsz.get("_sess_acc3", IMGSZ))
        if not cnt and (has_glyph or has_red):
            return cnt, STATUS_SUSPICIOUS
        return cnt, STATUS_OK

    def _detect_full(self, roi_bgr, sess, nc, keys, imgsz=IMGSZ):
        """解码 + NMS，返回 (Counter, [conf, ...])（conf 与计数框一一对应）。"""
        if sess is None:
            return Counter(), []
        canvas, scale, x0, y0 = _letterbox(roi_bgr, imgsz)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (imgsz, imgsz), swapRB=True)
        out = sess.run(None, {sess.get_inputs()[0].name: blob})[0]  # (1, 4+nc, N)
        preds = np.asarray(out[0])          # (4+nc, N)
        if preds.ndim != 2 or preds.shape[0] < 4 + nc:
            return Counter(), []
        scores = preds[4:4 + nc, :]         # (nc, N)
        cls_ids = np.argmax(scores, axis=0)
        confs = scores[cls_ids, np.arange(scores.shape[1])]
        keep = confs >= CONF
        if not keep.any():
            return Counter(), []
        box = preds[:4, keep]
        cx, cy, bw, bh = box[0], box[1], box[2], box[3]
        x1 = (cx - bw / 2 - x0) / scale
        y1 = (cy - bh / 2 - y0) / scale
        x2 = (cx + bw / 2 - x0) / scale
        y2 = (cy + bh / 2 - y0) / scale
        kcls = cls_ids[keep]
        kconf = confs[keep]
        # 过滤出画布外的框（padding 误检）
        h, w = roi_bgr.shape[:2]
        inb = ((x1 >= -5) & (y1 >= -5) & (x2 <= w + 5) & (y2 <= h + 5)
               & (x2 - x1 > 2) & (y2 - y1 > 2))
        x1, y1, x2, y2, kcls, kconf = x1[inb], y1[inb], x2[inb], y2[inb], kcls[inb], kconf[inb]
        if not len(kcls):
            return Counter(), []
        rects = [list(map(float, (xx1, yy1, xx2 - xx1, yy2 - yy1)))
                 for xx1, yy1, xx2, yy2 in zip(x1, y1, x2, y2)]
        idx = cv2.dnn.NMSBoxes(rects, list(map(float, kconf)), CONF, IOU)
        if isinstance(idx, tuple):
            idx = idx[0]
        if idx is None:
            idx = []
        idx = np.asarray(idx, dtype=np.intp).ravel() if len(idx) else []
        cnt = Counter()
        kept_confs = []
        for i in idx:
            key = keys[int(kcls[i])]
            if key in ("大王", "小王"):
                xx1 = max(0, int(x1[i]) - 3)
                yy1 = max(0, int(y1[i]) - 3)
                xx2 = min(w, int(x2[i]) + 3)
                yy2 = min(h, int(y2[i]) + 3)
                crop = roi_bgr[yy1:yy2, xx1:xx2]
                if crop.size:
                    key = "大王" if stroke_blue(crop) else "小王"
            cnt[key] += 1
            kept_confs.append(float(kconf[i]))
        return cnt, kept_confs
