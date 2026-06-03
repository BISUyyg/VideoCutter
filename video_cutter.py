"""
视频切分工具 — 根据时间段将视频切分为多个片段。

支持的时间段格式:
  范围式（用 - 连接起止时间）:
    "00:00-00:15, 00:15-00:32"      逗号+空格分割
    "0:00-0:15,0:15-0:32"           逗号分割
    "00:00-00:15 00:15-00:32"       空格分割

  点列式（连续两个时间点构成一个片段）:
    "00:00, 00:15, 00:32"           逗号+空格分割
    "0:00,0:15,0:32"                逗号分割
    "00:00 00:15 00:32"             空格分割
    "0:00 0:15 0:32"                空格分割

  支持 HH:MM:SS 格式: "1:23:45-1:30:00"

用法:
  python video_cutter.py <视频路径> "<时间段>"
  python video_cutter.py <视频路径> "<时间段>" <输出目录>
  python video_cutter.py <视频路径> "<时间段>" <输出目录> <输出前缀>

测试:
  python video_cutter.py ./TestVideo/TaiJi_all.mp4 "0:00-0:15, 0:15-0:32"
"""

import re
import subprocess
import sys
import shutil
from pathlib import Path

import cv2
import imageio_ffmpeg


# ---------------------------------------------------------------------------
# 时间解析
# ---------------------------------------------------------------------------

def parse_time(time_str: str) -> int:
    """将时间字符串解析为秒数。支持 M:S, MM:SS, H:MM:SS, HH:MM:SS。"""
    time_str = time_str.strip()
    parts = time_str.split(':')
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + int(s)
    elif len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + int(s)
    else:
        raise ValueError(f"无法解析时间: '{time_str}'（期望 M:SS 或 H:MM:SS 格式）")


def format_time(seconds: int) -> str:
    """将秒数格式化为 MM:SS 或 HH:MM:SS（显示用）。"""
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_time_filename(seconds: int) -> str:
    """将秒数格式化为文件名安全的 MM-SS 或 HH-MM-SS。"""
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}-{m:02d}-{s:02d}"
    return f"{m:02d}-{s:02d}"


# ---------------------------------------------------------------------------
# 时间段解析
# ---------------------------------------------------------------------------

def parse_segments(input_str: str) -> list[tuple[int, int]]:
    """
    解析多种时间段格式，返回 [(start_seconds, end_seconds), ...] 列表。
    """
    input_str = input_str.strip()
    if not input_str:
        raise ValueError("时间字符串为空")

    # 检测是否为范围格式（包含 '-'）
    has_range = '-' in input_str

    # 用正则统一分割：逗号（可带空格）或空白字符
    parts = re.split(r',\s*|\s+', input_str)
    parts = [p.strip() for p in parts if p.strip()]

    if not parts:
        raise ValueError("未能解析出任何时间段")

    segments: list[tuple[int, int]] = []

    if has_range:
        # 范围格式：每个 part 是 "start-end"
        for part in parts:
            if '-' in part:
                start_str, end_str = part.split('-', 1)
                start = parse_time(start_str.strip())
                end = parse_time(end_str.strip())
                if end <= start:
                    print(f"警告: 结束时间小于等于开始时间，已跳过: "
                          f"{format_time(start)}-{format_time(end)}")
                    continue
                segments.append((start, end))
            else:
                print(f"警告: 忽略非范围段 '{part}'（缺少 '-' 连接符）")
    else:
        # 点列格式：连续两个时间点构成一个片段
        times = [parse_time(p) for p in parts]
        if len(times) < 2:
            raise ValueError("点列格式至少需要两个时间点才能形成片段")
        for i in range(len(times) - 1):
            start, end = times[i], times[i + 1]
            if end <= start:
                print(f"警告: 时间点未递增，已跳过: "
                      f"{format_time(start)} → {format_time(end)}")
                continue
            segments.append((start, end))

    return segments


# ---------------------------------------------------------------------------
# 视频切分（OpenCV）
# ---------------------------------------------------------------------------

def cut_video_opencv(
    input_path: str | Path,
    segments: list[tuple[int, int]],
    output_dir: str | Path,
    output_prefix: str = "segment",
) -> list[Path]:
    """
    使用 OpenCV 逐帧切分视频。精确到帧，无需外部依赖。
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / fps if fps > 0 else 0

    # 按兼容性顺序尝试编码器
    ext = input_path.suffix.lower()
    if ext in ('.avi',):
        codec_priority = ['XVID', 'DIVX', 'MJPG', 'mp4v']
    else:
        codec_priority = ['mp4v', 'avc1', 'XVID', 'MJPG']

    def _open_writer(path, w, h, f):
        """尝试用优先列表中的编码器打开 VideoWriter。"""
        for codec_name in codec_priority:
            fourcc = cv2.VideoWriter_fourcc(*codec_name)
            writer = cv2.VideoWriter(str(path), fourcc, f, (w, h))
            if writer.isOpened():
                return writer, codec_name
        return None, None

    print(f"视频信息: {width}x{height}, {fps:.2f} fps, "
          f"{total_frames} 帧, 时长 {format_time(int(duration_sec))}")

    output_files: list[Path] = []

    for i, (start_sec, end_sec) in enumerate(segments):
        start_frame = int(start_sec * fps)
        end_frame = int(end_sec * fps)
        # 确保不超出视频范围
        start_frame = max(0, min(start_frame, total_frames - 1))
        end_frame = max(start_frame + 1, min(end_frame, total_frames))
        segment_frames = end_frame - start_frame

        output_path = output_dir / (
            f"{output_prefix}_{i+1:03d}_"
            f"{format_time_filename(start_sec)}-{format_time_filename(end_sec)}{ext}"
        )

        print(f"[{i+1}/{len(segments)}] {format_time(start_sec)} -> {format_time(end_sec)} "
              f"({segment_frames} 帧, 时长 {format_time(end_sec - start_sec)})")
        print(f"  -> {output_path.name}")

        writer, used_codec = _open_writer(output_path, width, height, fps)
        if writer is None:
            print(f"  [跳过] 所有编码器均失败，无法写入此片段")
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        written = 0
        for _ in range(segment_frames):
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
            written += 1

        writer.release()
        print(f"  [OK] {written} 帧 (编码: {used_codec})")
        output_files.append(output_path)

    cap.release()
    return output_files


def cut_video_ffmpeg(
    input_path: str | Path,
    segments: list[tuple[int, int]],
    output_dir: str | Path,
    output_prefix: str = "segment",
    *,
    ffmpeg_exe: str = "ffmpeg",
) -> list[Path]:
    """
    使用 ffmpeg 切分视频（stream copy，速度极快）。

    参数:
        ffmpeg_exe: ffmpeg 可执行文件路径，默认从 PATH 查找。
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ext = input_path.suffix
    output_files: list[Path] = []

    for i, (start, end) in enumerate(segments):
        duration = end - start
        output_path = output_dir / (
            f"{output_prefix}_{i+1:03d}_"
            f"{format_time_filename(start)}-{format_time_filename(end)}{ext}"
        )

        cmd = [
            ffmpeg_exe, '-y',
            '-ss', str(start),
            '-i', str(input_path),
            '-t', str(duration),
            '-c', 'copy',
            '-avoid_negative_ts', 'make_zero',
            str(output_path),
        ]

        print(f"[{i+1}/{len(segments)}] {format_time(start)} -> {format_time(end)} "
              f"(时长 {format_time(duration)})")
        print(f"  -> {output_path.name}")

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            # stream copy 失败时自动回退到重编码
            print(f"  [!] stream copy 失败，尝试重编码...")
            re_cmd = [
                ffmpeg_exe, '-y',
                '-ss', str(start),
                '-i', str(input_path),
                '-t', str(duration),
                '-c:v', 'libx264', '-c:a', 'aac',
                '-avoid_negative_ts', 'make_zero',
                str(output_path),
            ]
            re_result = subprocess.run(re_cmd, capture_output=True, text=True)
            if re_result.returncode != 0:
                last_line = re_result.stderr.strip().split('\n')[-1] if re_result.stderr else '未知错误'
                print(f"  [FAIL] 失败: {last_line}")
                continue
            else:
                print(f"  [OK] 完成（重编码）")
        else:
            print(f"  [OK] 完成")

        output_files.append(output_path)

    return output_files


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    video_path = sys.argv[1]
    time_input = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else './output'
    output_prefix = sys.argv[4] if len(sys.argv) > 4 else 'segment'

    if not Path(video_path).exists():
        print(f"错误: 视频文件不存在: {video_path}", file=sys.stderr)
        sys.exit(1)

    # 解析时间段
    try:
        segments = parse_segments(time_input)
    except ValueError as e:
        print(f"解析错误: {e}", file=sys.stderr)
        sys.exit(1)

    if not segments:
        print("错误: 未解析出任何有效片段。", file=sys.stderr)
        sys.exit(1)

    # 打印摘要
    print(f"视频: {video_path}")
    print(f"解析到 {len(segments)} 个片段:")
    for i, (s, e) in enumerate(segments):
        print(f"  {i+1}. {format_time(s)} → {format_time(e)} (时长 {format_time(e - s)})")
    print(f"\n输出目录: {output_dir}")

    # 选择切分引擎：ffmpeg（系统）> ffmpeg（imageio 内置）> OpenCV
    ffmpeg_exe = shutil.which('ffmpeg')
    if ffmpeg_exe:
        print(f"引擎: ffmpeg (系统: {ffmpeg_exe})\n")
        output_files = cut_video_ffmpeg(
            video_path, segments, output_dir, output_prefix,
            ffmpeg_exe=ffmpeg_exe,
        )
    else:
        try:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            print(f"引擎: ffmpeg (imageio 内置)\n")
            output_files = cut_video_ffmpeg(
                video_path, segments, output_dir, output_prefix,
                ffmpeg_exe=ffmpeg_exe,
            )
        except Exception:
            print("引擎: OpenCV (逐帧编码)\n")
            output_files = cut_video_opencv(
                video_path, segments, output_dir, output_prefix,
            )

    # 总结
    print(f"\n{'='*50}")
    print(f"完成! 成功生成 {len(output_files)}/{len(segments)} 个片段")
    if output_files:
        print(f"输出目录: {Path(output_dir).resolve()}")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
