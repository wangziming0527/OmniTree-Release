import argparse
import concurrent.futures
import subprocess
from pathlib import Path

import numpy as np
from tqdm import tqdm


def append_segment(segments, start_f, end_f, min_frames):
    if end_f >= start_f and (end_f - start_f + 1) >= min_frames:
        segments.append((int(start_f), int(end_f)))


def compute_frame_hist(cv2, frame, resize_width=0):
    if resize_width and resize_width > 0 and frame.shape[1] > resize_width:
        scale = resize_width / frame.shape[1]
        frame = cv2.resize(frame, (resize_width, max(1, int(frame.shape[0] * scale))))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def detect_valid_segments(
    video_path,
    min_frames=50,
    diff_threshold=0.3,
    vid_stride=1,
    boundary_mode="discard",
    resize_width=320,
):
    """
    Detect shot/scene transitions via HSV histogram comparison.

    When vid_stride > 1, cuts are evaluated only on sampled frames while
    unsampled frames inside the same segment are retained.
    When boundary_mode="discard", unsampled frames between two sampled frames
    spanning a cut are discarded.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_stride = max(1, int(vid_stride))

    prev_hist = None
    prev_sample_f = None
    segment_start = 0
    segments = []
    frame_idx = 0
    last_seen_f = -1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        last_seen_f = frame_idx
        hist = compute_frame_hist(cv2, frame, resize_width=resize_width)

        if prev_hist is not None:
            diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            if diff > diff_threshold:
                if boundary_mode == "discard" and prev_sample_f is not None and frame_idx - prev_sample_f > 1:
                    # K and K+stride belong to different scenes; discard intermediate unsampled frames.
                    prev_end = prev_sample_f
                    next_start = frame_idx
                else:
                    # Legacy boundary: split right before the current sampled frame.
                    prev_end = frame_idx - 1
                    next_start = frame_idx

                append_segment(segments, segment_start, prev_end, min_frames)
                segment_start = next_start

        prev_hist = hist
        prev_sample_f = frame_idx

        # Skip unsampled frames; grab() avoids full frame decoding and is lighter than read().
        for _ in range(vid_stride - 1):
            if not cap.grab():
                break
            frame_idx += 1
            last_seen_f = frame_idx
        frame_idx += 1

    cap.release()

    if total_frames <= 0:
        total_frames = last_seen_f + 1
    if total_frames > 0:
        append_segment(segments, segment_start, total_frames - 1, min_frames)

    return segments, fps


def split_video_with_ffmpeg(input_path, segments, output_dir, fps, mode="reencode", preset="fast", crf=23, overwrite=False):
    """Split video clips using FFmpeg. Defaults to re-encoding for accurate frame boundaries."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    for idx, (start_f, end_f) in enumerate(segments):
        start_time = start_f / fps
        duration = (end_f - start_f + 1) / fps

        out_filename = f"{input_path.stem}_seg{idx:03d}_{start_f}_{end_f}.mp4"
        out_filepath = output_dir / out_filename
        if out_filepath.exists() and not overwrite:
            continue

        base_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", str(start_time), "-i", str(input_path), "-t", str(duration),
        ]
        if mode == "copy":
            cmd = base_cmd + ["-map", "0:v:0", "-an", "-c:v", "copy", "-avoid_negative_ts", "make_zero", str(out_filepath)]
        else:
            cmd = base_cmd + ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-an", str(out_filepath)]
        subprocess.run(cmd, check=True)


def process_single_video(video_path, args, output_dir):
    """Worker wrapper for multiprocessing a single video."""
    segments, fps = detect_valid_segments(
        video_path,
        min_frames=args.min_frames,
        diff_threshold=args.diff_threshold,
        vid_stride=args.vid_stride,
        boundary_mode=args.boundary_mode,
        resize_width=args.resize_width,
    )

    if not segments:
        return f"Skipped: {video_path.name} (no valid segments)"

    split_video_with_ffmpeg(
        video_path,
        segments,
        output_dir,
        fps,
        mode=args.ffmpeg_mode,
        preset=args.ffmpeg_preset,
        crf=args.crf,
        overwrite=args.overwrite,
    )
    return f"Done: {video_path.name} ({len(segments)} segments)"


def main():
    parser = argparse.ArgumentParser(description="Scene-change video splitter (multi-core CPU)")
    parser.add_argument("-i", "--input_dir", type=str, required=True, help="Input video directory")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--min_frames", type=int, default=50, help="Minimum valid segment length in frames (default: 50)")
    parser.add_argument("--diff_threshold", type=float, default=0.35, help="Histogram difference threshold for scene cuts (default: 0.35)")
    parser.add_argument("--vid_stride", type=int, default=1, help="Frame sampling stride for scene detection (2/3/4 for speedup)")
    parser.add_argument(
        "--boundary_mode",
        choices=["discard", "expand"],
        default="discard",
        help="Boundary handling when vid_stride > 1: discard drops intermediate frames; expand keeps them in the preceding clip.",
    )
    parser.add_argument("--resize_width", type=int, default=320, help="Resize width before histogram calculation (0 keeps original resolution)")
    parser.add_argument("--ffmpeg_mode", choices=["reencode", "copy"], default="reencode", help="copy is faster but less accurate; reencode gives exact cuts")
    parser.add_argument("--ffmpeg_preset", type=str, default="fast")
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output clips")
    parser.add_argument("-w", "--workers", type=int, default=4, help="Number of parallel worker processes (default: 4)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mp4_files = sorted({p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"})

    if not mp4_files:
        print(f"No .mp4 files found in {input_dir}.")
        return

    print(f"Found {len(mp4_files)} unique videos; launching {args.workers} worker processes...")
    print(
        f"vid_stride={args.vid_stride}, boundary_mode={args.boundary_mode}, "
        f"resize_width={args.resize_width}, ffmpeg_mode={args.ffmpeg_mode}"
    )

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_single_video, vp, args, output_dir) for vp in mp4_files]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(mp4_files), desc="Overall progress"):
            try:
                message = future.result()
            except Exception as exc:
                tqdm.write(f"[Failed] {exc}")
            else:
                tqdm.write(message)


if __name__ == "__main__":
    main()
