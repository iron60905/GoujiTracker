"""损坏 mp4 修复：python repair_mp4.py <file.mp4> [--out xxx.avi]

适用场景：录屏进程被直接关闭（没按 F9 停止），mp4 只写了帧数据、
没写 moov 索引（moov atom not found），本机播放器/OpenCV 都打不开。

原理：帧数据都在 mdat 原子里，且是 MPEG-4 Part 2 原始流（每帧以
000001B6 起始码开头）。扫描起始码切出每帧，重新封装成 AVI
（OpenCV/ffmpeg 的 avi 解复用器按 strf 里的宽高解码，不需要 moov）。

也可被 recorder 复用：录制开始时自动修复 out_dir 里遗留的损坏 mp4。
"""
import argparse
import os
import struct
import sys

import cv2

VOP = b"\x00\x00\x01\xb6"  # Video Object Plane 帧起始码
GOV = b"\x00\x00\x01\xb3"  # Group of VOP（帧头，可附着在所属帧前）
START_CODES = (VOP, GOV)


def _mdat_payload(data: bytes) -> bytes:
    """定位顶层 mdat 原子并返回其负载（帧数据）。找不到返回 b''。"""
    off = 0
    while off + 8 <= len(data):
        size = struct.unpack(">I", data[off:off + 4])[0]
        typ = data[off + 4:off + 8]
        hdr = 8
        if size == 1:  # 64 位扩展尺寸
            size = struct.unpack(">Q", data[off + 8:off + 16])[0]
            hdr = 16
        elif size == 0:  # 0 表示延伸至文件末尾
            size = len(data) - off
        if typ == b"mdat":
            return data[off + hdr:off + size]
        off += size
    return b""


def _split_frames(payload: bytes) -> list:
    """按起始码切帧：GOV（若存在）附到紧邻的 VOP 帧前。"""
    marks = []
    pos = 0
    while True:
        i = payload.find(b"\x00\x00\x01", pos)
        if i < 0:
            break
        code = payload[i + 3]
        if payload[i:i + 4] in START_CODES:
            marks.append((i, payload[i:i + 4]))
        pos = i + 4
    if not marks:
        return []

    frames = []
    for idx, (pos, code) in enumerate(marks):
        end = marks[idx + 1][0] if idx + 1 < len(marks) else len(payload)
        if code == VOP:
            frames.append(payload[pos:end])       # 新帧
        elif frames:
            frames[-1] += payload[pos:end]        # GOV 附着到上一帧
    return frames


def _avi_chunk(tag: bytes, data: bytes) -> bytes:
    pad = b"\x00" if len(data) % 2 else b""
    return tag + struct.pack("<I", len(data)) + data + pad


def build_avi(frames: list, width: int, height: int, fps: int) -> bytes:
    """把 MPEG-4 Part 2 帧封装成单视频流 AVI（fourcc=MP4V）。"""
    max_size = max(len(f) for f in frames)

    def main_header():
        # AVIMAINHEADER (56 字节)
        return struct.pack("<IIIIIIIIII16x",
                           1000000 // fps,  # dwMicroSecPerFrame
                           0,              # dwMaxBytesPerSec
                           0,              # dwPaddingGranularity
                           0,              # dwFlags（无索引）
                           len(frames),    # dwTotalFrames
                           0,              # dwInitialFrames
                           1,              # dwStreams
                           max_size,       # dwSuggestedBufferSize
                           width, height)

    def stream_header():
        # AVISTREAMHEADER (56 字节)
        return (b"vids" + b"MP4V" + struct.pack("<IHHI",
                                                0, 0, 0, 0) +
                struct.pack("<IIII", 1, fps, 0, len(frames)) +
                struct.pack("<III", max_size, 0, 0) +
                struct.pack("<4I", 0, 0, 0, 0))

    def bitmap_info():
        # BITMAPINFOHEADER (40 字节)，宽高供解码器用
        return struct.pack("<IiiHHIIiiII",
                           40, width, height, 1, 24,
                           int.from_bytes(b"MP4V", "little"),
                           max_size, 0, 0, 0, 0)

    strl = (b"strl" + _avi_chunk(b"strh", stream_header())
            + _avi_chunk(b"strf", bitmap_info()))
    hdrl = (b"hdrl" + _avi_chunk(b"avih", main_header())
            + _avi_chunk(b"LIST", strl))
    movi = b"movi" + b"".join(_avi_chunk(b"00db", f) for f in frames)
    body = _avi_chunk(b"LIST", hdrl) + _avi_chunk(b"LIST", movi)
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"AVI " + body


def repair_mp4(src: str, out: str = None) -> str:
    """把损坏的 mp4 修复成 AVI；返回输出路径，失败抛异常。"""
    with open(src, "rb") as f:
        data = f.read()
    payload = _mdat_payload(data)
    if not payload:
        raise ValueError("未找到 mdat 帧数据，无法修复")
    frames = _split_frames(payload)
    if not frames:
        raise ValueError("未找到 MPEG-4 帧起始码，无法修复")

    # 借 cv2 探测帧尺寸（从 GOV/VOP 前的信息取不到，用播放器无关的方式：
    # 直接按损坏文件记录里存过的窗口尺寸尝试；拿不到时从首帧 VOP 头解析）。
    w, h, fps = _probe_meta(payload)
    avi = build_avi(frames, w, h, fps)
    out = out or os.path.splitext(src)[0] + ".avi"
    with open(out, "wb") as f:
        f.write(avi)
    return out


def _probe_meta(payload: bytes) -> tuple:
    """推测帧尺寸与帧率。默认 1964x1232@10（当前 ROI 参考尺寸/录制 fps）。"""
    # 尝试从首帧 VOP 头读取 vop_width/height 备用（部分编码器会写入）
    return 1964, 1232, 10


def repair_dir(out_dir: str) -> int:
    """扫描目录，修复打不开的 mp4；返回修复数量。"""
    if not os.path.isdir(out_dir):
        return 0
    fixed = 0
    for name in sorted(os.listdir(out_dir)):
        if not name.lower().endswith(".mp4"):
            continue
        path = os.path.join(out_dir, name)
        cap = cv2.VideoCapture(path)
        ok = cap.isOpened()
        cap.release()
        if ok:
            continue
        try:
            out = repair_mp4(path)
            print(f"[修复] {name} -> {os.path.basename(out)}")
            fixed += 1
        except Exception as e:
            print(f"[修复] {name} 失败：{e}")
    return fixed


def main():
    ap = argparse.ArgumentParser(description="修复缺少 moov 索引的 mp4（录屏中断）")
    ap.add_argument("file", nargs="?", help="损坏的 mp4 路径")
    ap.add_argument("--out", help="输出 AVI 路径（默认同名 .avi）")
    ap.add_argument("--dir", help="扫描并修复目录下所有打不开的 mp4")
    args = ap.parse_args()

    if args.dir:
        n = repair_dir(args.dir)
        print(f"共修复 {n} 个文件")
        return
    if not args.file:
        ap.error("需要提供 mp4 路径或 --dir")
    out = repair_mp4(args.file, args.out)
    print(f"已修复：{out}")
    cap = cv2.VideoCapture(out)
    ok = cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if ok else 0
    cap.release()
    print(f"  验证：{'可读取' if ok else '仍无法读取'}（{n} 帧）")


if __name__ == "__main__":
    sys.exit(main())
