# 出牌池识别提速（YOLO/ONNX）—— 交接文档（交给 Codex）

> 交付对象：Codex。以下是从代码 + 实测数据整理的当前状态、文件角色、待续工作。
> 项目：`D:\project\多乐够级记牌器`（Windows，venv 在 `.venv/Scripts/python.exe`，Python 3.12）
> 上一份交接：`docs/鹰牌识别交接_Codex.md`（王/鹰模板识别问题，已在本项目后续迭代中解决，模板识别 50/50 回归通过）。

---

## 0. 一句话现状

出牌池识别从「纯模板匹配」升级为「YOLO/ONNX 优先（模型就位自动启用，无模板兜底）」。**数据管线、训练脚本、推理集成、测速脚本全部就绪；训练本身暂缓**（用户拍板），数据集已生成并校验。Codex 的下一步是：补录含鹰/王的局 → 装 torch → `yolo_train.py --quick` 看趋势 → 全量训练 → 模型落位自动激活。

---

## 1. 背景与动因

实盘测速（`scripts/bench_pool.py`）：单池模板识别约 130–260ms，5 池冷启动全变时一轮约 **787ms**，有效全池轮询 ~1s。快速出牌时识别跟不上 → 漏牌（记牌器只做减法，漏记永久丢）。用户拍板「直接上 YOLO/ONNX」。

用户两个关键决策（务必遵守）：
1. **训练暂放**：先把数据管线 + 集成骨架 + 一键训练脚本全部就绪，训练由用户/Codex 后续触发。
2. **纯 YOLO，无模板兜底**：`models/pool15.onnx` 就位后池子识别全走 YOLO，不做 per-pool 模板回退。
3. **鹰单独处理 = 单独训 1 类 YOLO 模型**（不是彩色模板通道）。现有 `detect_eagles` 彩色模板降级为鹰模型的自动打标器，仅在「鹰模型缺失但 15 类就位」时兜底。

---

## 2. 环境与命令（Codex 必读）

- 解释器：`.\.venv\Scripts\python.exe`（Windows 下 `./.venv/Scripts/python.exe`）。
- 已装：`numpy 2.5.1`、`opencv-python 5.0.0.93`、`onnxruntime 1.28.0`。
- **未装**：`torch`、`ultralytics`（训练前才需要，CPU 版约 2GB）。推理不需要 torch。
- 回归门禁：`./.venv/Scripts/python.exe tests/rule_engine_test.py` → **当前 50/50 全绿**（模板路径默认，YOLO 不激活时不得破坏）。
- **Windows 控制台 GBK 编码坑**：脚本输出中文需 `sys.stdout.reconfigure(encoding="utf-8", errors="replace")`（`yolo_dataset.py`、`bench_pool.py`、`bench_yolo_latency.py`、`tests/rule_engine_test.py` 已加）。
- **中文路径坑**：`cv2.imread`/`cv2.VideoCapture` 读不了中文文件名 → 用 `app.vision_engine.imread_unicode(path)`（读 PNG 截图）。录屏文件名是 ASCII 无此问题。
- **训练素材采集**：主程序控制台按钮「采集训练素材（F8）」会把当前 5 个出牌池 ROI 直接保存为 PNG 到 `training_samples/pools/<timestamp>/`，不走 mp4；`scripts/yolo_dataset.py --report` 默认会读取这些 ROI 样本。
- **mss 颜色通道坑**：`mss` 返回 BGRA，必须转 `cv2.COLOR_BGRA2BGR`。历史版本误用 `RGBA2BGR` 会红蓝互换；旧 F8 样本可用 `scripts/fix_swapped_sample_colors.py` 修复。2026-08-06 修复前录下的 `recordings/*.mp4` 本身仍是红蓝互换，训练前建议跳过旧 mp4 或重新录。
- 下载大文件时**不要用后台 curl 写项目内文件**：本项目踩过 `onnxruntime 加载 error 13`，原因是后台 curl 进程攥着文件句柄。前台下载并等退出即可。

---

## 3. 识别架构：两条路径 + 切换机制

```
_recognize_pool_cached(label, img)        ← 全项目池子识别的唯一分发点（vision_engine.py:630）
   ├─ self._pool_yolo 可用 ─→ pool_yolo.PoolYoloRecognizer.recognize(img)
   │                          （纯 YOLO：pool15 ONNX + 鹰 ONNX，鹰由红色预筛门控）
   └─ 否则（默认）──────→ recognize_pool_img(img, threshold)  ← 原模板路径，保持不变
```

- 切换开关：`config.json` → `"pool_recognizer": "auto"`（现值）。`"template"` 强制模板。
- 启用条件：`VisionEngine.__init__`（vision_engine.py:170–179）懒加载 `PoolYoloRecognizer`，`available`（=`_sess15` 非空，即 `models/pool15.onnx` 存在且可加载）→ 设 `self._pool_yolo` 并打印 `[视觉] 池子识别：YOLO（pool15 + 鹰）`。
- **缩略图缓存保留**（vision_engine.py:180–183 `_read_cache`/`_region_thumb`/`_thumb_same`）：同一区域像素不变 → 识别结果必相同，直接复用。只有变化的池子才进 YOLO → 平时一轮只算 1–2 个池。
- 池子识别的三条调用链全部经此分发点：实盘轮询 `grab_pools_direct`、锁定预热 `_grab_baseline_pools`、全帧 `read_pools`。

---

## 4. 关键文件

| 文件 | 角色 |
|---|---|
| `app/vision_engine.py` | 池子识别核心。`roi_has_red`(:139) 鹰红色预筛；`_recognize_pool_detailed`(:467) 返回带坐标框；`recognize_pool_with_positions`(:611) 供自动打标；`recognize_pool_img`(:620) 模板路径返回 Counter；`_recognize_pool_cached`(:630) 分发点；`__init__`(:170) 建 YOLO 识别器 |
| `app/pool_yolo.py` | **新**。`PoolYoloRecognizer`：懒加载两个 ONNX session；`recognize(roi_bgr)->Counter`；`_detect` 解码（letterbox 640 → blob → 推理 → argmax → 置信 0.35 → 出画布过滤 → NMS IOU 0.45 → Counter）；`_letterbox`；`roi_has_red` 门控鹰模型 |
| `app/recognizer.py` | `CardRecognizer.recognize` / `detect_eagles`（模板）；鹰模型缺失时兜底 |
| `scripts/yolo_dataset.py` | **新**。自动打标数据集（录屏+截图 → data/pool15 + data/eagle） |
| `scripts/yolo_review.py` | **新**。把 YOLO 标签画回图片并生成 HTML 复核图集 |
| `scripts/yolo_review_server.py` | **新**。交互式网页复核服务：改牌型/删除框后自动更新当前标签与 `data/yolo_overrides.json` |
| `data/yolo_overrides.json` | **新**。人工标签修正覆盖文件；`yolo_dataset.py --clean` 重建时自动套用 |
| `data/yolo_review_status.json` | **新**。交互复核中“确认无误”的样本列表，默认从待处理列表隐藏 |
| `app/training_samples.py` | **新**。F8/按钮采集当前 5 个出牌池 ROI PNG，供 YOLO 数据集补样本 |
| `scripts/fix_swapped_sample_colors.py` | **新**。修复历史 F8 采样红蓝通道互换，默认备份后覆盖 |
| `scripts/yolo_train.py` | **新**。一键训练两模型 + 导出 ONNX → models/ |
| `scripts/bench_pool.py` | 模板路径延迟基准（基线 ~787ms/轮） |
| `scripts/bench_yolo_latency.py` | **新**。YOLO 路径延迟基准（换 `models/pool15.onnx` 即可测真实模型） |
| `scripts/replay.py` | 回放 + 事件日志（模板 vs YOLO A/B 对比用） |
| `config.json` | `pool_recognizer: auto`；`roi.played_pools` 5 池坐标；`row_order` 类顺序 |
| `models/` | `pool15.onnx` + `eagle.onnx`（训练导出后放入，激活 YOLO）；当前仅 `yolov8n_coco.onnx` |
| `tests/rule_engine_test.py` | 回归门禁，50/50 |
| `data/yolo/` | 已生成数据集（pool15 + eagle + 两个 yaml） |

**⚠️ `models/yolov8n_coco.onnx` 是 COCO 测速替身（nc=80，无牌类），千万别改名成 `pool15.onnx`**——类完全对不上，会静默错检。

---

## 5. 关键代码位置速查

- 分发点：`app/vision_engine.py:630-643`（`_recognize_pool_cached`：`if self._pool_yolo is not None: cnt = self._pool_yolo.recognize(img) else: cnt = self.recognize_pool_img(img, threshold)`）
- YOLO 建识别器：`app/vision_engine.py:170-179`
- 类顺序（决定训练/推理一致性，两套模型 + 数据集共用，**改不得**）：
  `POOL15_KEYS = [k for k in config.row_order if k != "鹰"]`
  = `["大王","小王","2","A","K","Q","J","10","9","8","7","6","5","4","3"]`（15 类，id 0–14）
  鹰 = id 0（独立模型）
- 鹰模型门控：`roi_has_red(bgr, min_px=40)`（vision_engine.py:139，HSV 双段红，s>60/v>70）→ 有红才跑 eagle session；绝大帧数无红直接跳过。
- 自动打标：`recognize_pool_with_positions` 返回 `[(x,y,w,h,key)]`，来自 `_recognize_pool_detailed`（普通字形按 `merge_h_blobs` 每块一个框、王窄列整列框、鹰用 `detect_eagles` 命中框）；JOKER 残字高置信命中现在也会吐可见字形框，并与窄列王框做冲突合并，避免含王/鹰样本漏掉大王训练标签。

---

## 6. 数据集现状（已生成并校验）

`data/yolo/`（构建命令：`./.venv/Scripts/python.exe scripts/yolo_dataset.py --report`）：

```
pool15：正样本图 480，空标签负样本 65（上限 60） → 共 545 张
  各类字形框数：大王 24 / 小王 20 / 2 77 / A 94 / K 87 / Q 85 / J 126 / 10 133
              / 9 243 / 8 162 / 7 108 / 6 122 / 5 151 / 4 135 / 3 35
eagle ：正样本图 14（⚠️ 明显偏少），负样本 366（红池 210 + 普通 106 + 空 50）
```

- 划分：per-sample 随机，`--seed 42`、`--val-frac 0.1`。**图片/标签文件数严格一致**：
  pool15 train 481/481、val 64/64；eagle train 328/328、val 52/52。
- 打标质量：状态需连续 `--stable 2` 帧稳定才入集（滤动画中间帧）；按每池 Counter 签名去重；含王的帧必留（王类稀少）。
- 数据来源：`recordings/*.mp4` 3 段（889/2377/1389 帧）+ `screenshots/*.png` 8 张；后续新增的 `training_samples/pools/**/*.png` 会作为已裁好的出牌池 ROI 读入。
- yaml：`data/yolo/pool15.yaml`（nc:15）、`eagle.yaml`（nc:1）已生成，供训练。
- **风险**：鹰正样本仅 14 张，训 1 类检测器大概率不够（建议 ≥30–50）。大王/小王 24/20 贴着 <20 告警线。缓解见 §10。

---

## 7. 训练（暂缓，用户未拍板）

`scripts/yolo_train.py`（一键训练 + 导出，无重型依赖）：

```
# 首次装依赖（CPU torch 约 2GB）：
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ultralytics onnxruntime

# 看趋势（每模型 25 epoch，CPU 约 3-6 分钟/epoch）：
./.venv/Scripts/python.exe scripts/yolo_train.py --quick
# 全量（60 epoch，隔夜挂机）：
./.venv/Scripts/python.exe scripts/yolo_train.py
# 只训某个：--train pool15|eagle --epochs 40
```

- 输出：`yolov8n.pt` 基座微调 → `runs/<name>/weights/best.pt` → `export(format="onnx", opset=12, imgsz=640)` → 复制到 `models/pool15.onnx` / `models/eagle.onnx`。
- 落位后**重启记牌器自动切 YOLO**（`pool_recognizer: auto` + `available` 检查）。
- 验证：`python tests/rule_engine_test.py`（50/50 不回归）+ `python scripts/replay.py recordings/game_xxx.mp4`（模板 vs YOLO 事件日志 A/B）+ `python scripts/bench_yolo_latency.py models/pool15.onnx`（延迟对比）。

---

## 8. 实测数据（对比基线）

| 路径 | 单池冷识别 | 5 池全变一轮 | 说明 |
|---|---|---|---|
| 模板（现状，`bench_pool.py`） | ~130–260ms | ~787ms | 鹰 58–75 + 王循环 45 + 字形 13–19 |
| YOLO（`bench_yolo_latency.py`，yolov8n COCO 替身 nc=80） | 86–108ms | ~474ms | 上家95/下家108/对门93/上联邦86/下联邦92 |

- YOLO 路径比模板快 2–3 倍；真实模型 nc=15 后处理更省，只会更快。
- 生产有缩略图缓存：平时一轮只有 1–2 个池变 → 实际每轮 ~100–200ms，漏牌直接缓解。
- 目标（方案里）：全池轮询降到 200ms 内（最坏全变 474ms 未达标，但缓存下典型场景已达标；imgsz 640→416 可再快约 2 倍，牌角小有风险，训完可 A/B）。

---

## 9. 本轮已完成清单

- [x] `app/pool_yolo.py` 推理集成（onnxruntime CPU，两模型，鹰红门控）
- [x] `vision_engine.py` 重构：`recognize_pool_img` → `recognize_pool_with_positions`（带坐标）+ `_recognize_pool_detailed`；行为不变（模板路径测试保持绿）
- [x] 接线 `_recognize_pool_cached` 分发 + `config.json` `pool_recognizer: auto`
- [x] `scripts/yolo_dataset.py` 自动打标 + `--report`/`--preview`（预览计数 bug 已修，`--preview 3` 出 3 张含框图）
- [x] 数据集全量生成 + 校验（图/标签数一致、框全部在界内）
- [x] `scripts/yolo_train.py` 一键训练 + 导出
- [x] `scripts/bench_yolo_latency.py` + `models/yolov8n_coco.onnx` 测速（~474ms/轮）
- [x] F8/按钮直接采集 5 个出牌池 ROI PNG + `yolo_dataset.py --pool-samples` 默认读入
- [x] `yolo_dataset.py --stats-only` 快速统计现有数据集，不重扫录屏；`--clean` 可干净重建，避免跳过旧素材时残留历史样本
- [x] `scripts/yolo_review.py --only-positive` 生成标注复核图集：`data/yolo/review/index.html`
- [x] `data/yolo_overrides.json` 支持人工修正（如 `pool15_labels` 按从左到右重写类别，`add_px` 追加漏框），避免手改生成标签后被 `--clean` 覆盖
- [x] `scripts/yolo_review_server.py` 本地交互复核：网页里可下拉改类别、删除框，或输入“从左到右整手”（如 `大王 大王 大王 J`）快速套用；也可选择牌型后点击图中漏掉的牌角/鹰章自动补框。保存后自动按模型拆分标签（鹰写 eagle，其它牌写 pool15），并写当前标签和 `data/yolo_overrides.json`
- [x] 交互复核支持“确认无误，移出列表”，写入 `data/yolo_review_status.json`；默认只显示未确认样本，可勾选“显示已确认”找回
- [x] `tests/rule_engine_test.py` 50/50 保持全绿
- [ ] **训练本身未跑**（用户拍板暂放）

---

## 10. 待续工作（Codex，按优先级）

1. **补样本（强烈建议先做）**：开局时多按「采集训练素材（F8）」保存原色出牌池 PNG，尤其是含鹰/大王/小王的局面；也可录 1–2 段含鹰/王炸的新局（注意 2026-08-06 修复前旧 mp4 偏色）。之后建议先用 `scripts/yolo_dataset.py --clean --recordings "__none__" --report` 基于截图+F8 样本干净重建，再用 `scripts/yolo_dataset.py --stats-only` 看统计，把鹰正样本从 14 提到 ≥30–50（大王/小王也尽量 >30）。鹰出现频率低，只能靠更多素材；若素材不足再实现粘贴增广（方案里预留，未实现）。
2. **装 torch + ultralytics**（CPU 版 2GB），`python scripts/yolo_train.py --quick`（25 epoch）看趋势。
3. 趋势 OK → 全量 60 epoch（隔夜）。导出 `models/pool15.onnx` + `models/eagle.onnx`。
4. 重启记牌器 → 自动切 YOLO。验证：`rule_engine_test.py` 50/50、`replay.py` 事件 A/B、`bench_yolo_latency.py` 延迟。
5. 可选优化（训完再做）：`imgsz` 640→416 A/B；ONNX 量化；`replay.py` 对 `POOL_GT` 截图门禁。

---

## 11. 决策记录

- **纯 YOLO 无模板兜底**（用户选最快）：模型漏检即漏牌，靠训练质量 + 验收门禁把关，不做 per-pool 回退。
- **训练暂放**：管线/脚本/集成先就绪，训练由用户决定时机。
- **鹰 = 单独 1 类 YOLO 模型**（用户明确纠正过）：与 15 类分开训、分开推理，结果合并。`detect_eagles` 只作打标器/兜底。
- 预训练扑克模型**不能直接用于本游戏**：实测池子里是 19×30px 的平铺小牌角块，可下载的扑克模型全是整卡照片/合成域（52 类或 13 类 rank-only），类域双不匹配。仍需少量微调（几百张唯一帧 + 几十 epoch + COCO 打底足够）。

---

## 12. 约束（务必遵守）

- **纯视觉**：禁止 ReadProcessMemory、禁止模拟键鼠点击。只能截图 + 图像处理 + 人工录入。
- **轻量 CPU**：直播中跑（Coffee Lake / Intel Iris Xe）。onnxruntime CPU 推理已达标（~90ms/池）。
- 底层牌型主键固定：`CARD_KEYS = [鹰, 大王, 小王, 2, A, K, Q, J, 10, 9, 8, 7, 6, 5, 4, 3]`；`POOL15_KEYS` = 去掉鹰后顺序，**训练/推理/数据集三者必须一致**。
- 改完必须跑 `tests/rule_engine_test.py`（50/50 全绿）；涉及识别改动再用 `scripts/replay.py` 回放验证。
- Windows：脚本输出中文用 GBK 规避（reconfigure）；读中文路径截图用 `imread_unicode`。
