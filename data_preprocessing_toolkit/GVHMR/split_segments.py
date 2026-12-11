import argparse
import multiprocessing as mp
import os
import subprocess
import traceback
from collections import defaultdict
from pathlib import Path
from queue import Empty

import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent


def get_video_meta(video_path):
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return length, width, height, fps


def get_chunked_action_segments(
    video_path,
    yolo_model,
    min_track_len=50,
    max_jump_ratio=0.2,
    trim_edges=5,
    max_lost_frames=5,
    vid_stride=1,
    imgsz=640,
    device=0,
    boundary_mode="discard",
):
    """
    Timeline-chunked subject action extraction: split out invalid intervals into chunks,
    then select and filter the primary subject independently within each chunk.
    yolo_model is kept resident per worker to avoid repeated model reloads.
    """
    meta = get_video_meta(video_path)
    if meta is None:
        return [], 30.0

    total_frames, width, height, fps = meta
    img_diagonal = np.sqrt(width**2 + height**2)
    gap_threshold = max(max_lost_frames, vid_stride * 2)

    results = yolo_model.track(
        str(video_path),
        classes=0,
        persist=False,
        verbose=False,
        tracker="bytetrack.yaml",
        stream=True,
        vid_stride=vid_stride,
        imgsz=imgsz,
        device=device,
    )

    valid_frames_dict = defaultdict(list)

    # Stage 1: Bounding-box filtering
    for out_idx, result in enumerate(results):
        f_id = out_idx * vid_stride
        if result.boxes is None or result.boxes.id is None:
            continue

        track_ids = result.boxes.id.int().cpu().tolist()
        boxes = result.boxes.xyxy.cpu().numpy()

        for t_id, box in zip(track_ids, boxes):
            box_w = box[2] - box[0]
            box_h = box[3] - box[1]

            # Filter out overly small detections or cropped half-body subjects
            if box_h < height * 0.2:
                continue

            aspect_ratio = box_h / (box_w + 1e-6)
            top_dist = box[1]
            bottom_dist = height - box[3]
            if aspect_ratio < 1.5 and (bottom_dist < height * 0.05 or top_dist < height * 0.05):
                continue

            valid_frames_dict[f_id].append({"t_id": t_id, "box": box, "area": box_w * box_h})

    if not valid_frames_dict:
        return [], fps

    # Stage 2: Split timeline across invalid frame gaps into chunks
    sorted_fids = sorted(valid_frames_dict.keys())
    chunks = []
    cur_chunk_fids = [sorted_fids[0]]

    for i in range(1, len(sorted_fids)):
        if sorted_fids[i] - sorted_fids[i - 1] > gap_threshold:
            chunks.append(cur_chunk_fids)
            cur_chunk_fids = []
        cur_chunk_fids.append(sorted_fids[i])
    if cur_chunk_fids:
        chunks.append(cur_chunk_fids)

    final_intervals = []

    # Stage 3: Filter each chunk independently
    for chunk_fids in chunks:
        chunk_id_data = defaultdict(lambda: {"fids": [], "boxes": [], "areas": []})
        for f_id in chunk_fids:
            for det in valid_frames_dict[f_id]:
                t_id = det["t_id"]
                chunk_id_data[t_id]["fids"].append(f_id)
                chunk_id_data[t_id]["boxes"].append(det["box"])
                chunk_id_data[t_id]["areas"].append(det["area"])

        if not chunk_id_data:
            continue

        # Select primary subject by frame count * mean bounding-box area
        best_id = None
        best_score = -1
        for t_id, data in chunk_id_data.items():
            score = len(data["fids"]) * np.mean(data["areas"])
            if score > best_score:
                best_score = score
                best_id = t_id

        p_fids = chunk_id_data[best_id]["fids"]
        p_boxes = chunk_id_data[best_id]["boxes"]

        # Split on spatial discontinuities or lost-track gaps
        sub_segments = []
        cur_sub = [p_fids[0]]

        for i in range(1, len(p_fids)):
            f_prev, f_curr = p_fids[i - 1], p_fids[i]
            b_prev, b_curr = p_boxes[i - 1], p_boxes[i]

            gap = f_curr - f_prev
            c_prev = ((b_prev[0] + b_prev[2]) / 2, (b_prev[1] + b_prev[3]) / 2)
            c_curr = ((b_curr[0] + b_curr[2]) / 2, (b_curr[1] + b_curr[3]) / 2)
            dist = np.sqrt((c_curr[0] - c_prev[0]) ** 2 + (c_curr[1] - c_prev[1]) ** 2)

            if gap > gap_threshold or (dist / img_diagonal) > max_jump_ratio:
                sub_segments.append(cur_sub)
                cur_sub = []

            cur_sub.append(f_curr)

        if cur_sub:
            sub_segments.append(cur_sub)

        # Edge trimming and minimum track length filtering
        for s_fids in sub_segments:
            if len(s_fids) > 2 * trim_edges:
                if trim_edges > 0:
                    s_fids = s_fids[trim_edges:-trim_edges]

                if boundary_mode == "expand":
                    start_f = max(0, int(s_fids[0] - vid_stride // 2))
                    end_f = min(total_frames - 1, int(s_fids[-1] + vid_stride // 2))
                else:
                    start_f = int(s_fids[0])
                    end_f = int(s_fids[-1])
                temporal_length = end_f - start_f + 1
                if temporal_length >= min_track_len:
                    final_intervals.append((start_f, end_f))

    final_intervals.sort(key=lambda x: x[0])
    return final_intervals, fps


def split_video_with_ffmpeg(input_path, segments, output_dir, fps, mode="reencode", preset="fast", crf=23, overwrite=False):
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    for idx, (start_f, end_f) in enumerate(segments):
        start_time = start_f / fps
        duration = (end_f - start_f + 1) / fps

        out_filename = f"{input_path.stem}_act{idx:03d}_{start_f}_{end_f}.mp4"
        out_filepath = output_dir / out_filename
        if out_filepath.exists() and not overwrite:
            continue

        base_cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", str(start_time), "-i", str(input_path), "-t", str(duration)]
        if mode == "copy":
            # Very fast, but cuts only near keyframes and is not frame-accurate.
            cmd = base_cmd + ["-map", "0:v:0", "-an", "-c:v", "copy", "-avoid_negative_ts", "make_zero", str(out_filepath)]
        else:
            # More accurate frame boundaries at the cost of CPU re-encoding.
            cmd = base_cmd + ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-an", str(out_filepath)]
        subprocess.run(cmd, check=True)


def process_single_video(video_path, yolo_model, output_dir, opts, device):
    segments, fps = get_chunked_action_segments(
        video_path,
        yolo_model,
        min_track_len=opts["min_track_len"],
        max_jump_ratio=opts["max_jump_ratio"],
        trim_edges=opts["trim_edges"],
        max_lost_frames=opts["max_lost_frames"],
        vid_stride=opts["vid_stride"],
        imgsz=opts["imgsz"],
        device=device,
        boundary_mode=opts["boundary_mode"],
    )

    if not segments:
        return 0, f"Skipped: {video_path.name} (no valid action segments detected)"

    split_video_with_ffmpeg(
        video_path,
        segments,
        output_dir,
        fps,
        mode=opts["ffmpeg_mode"],
        preset=opts["ffmpeg_preset"],
        crf=opts["crf"],
        overwrite=opts["overwrite"],
    )
    return len(segments), f"Done: {video_path.name} ({len(segments)} segments)"


def parse_gpus(gpus):
    if gpus.strip().lower() == "cpu":
        return ["cpu"]
    gpu_ids = []
    for item in gpus.split(','):
        item = item.strip()
        if item:
            gpu_ids.append(int(item))
    if not gpu_ids:
        raise ValueError("--gpus must contain at least one GPU id, or use --gpus cpu")
    return gpu_ids


def worker_loop(worker_idx, gpu_id, task_queue, result_queue, opts):
    if gpu_id == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        device = "cpu"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        device = 0
    os.environ.setdefault("OMP_NUM_THREADS", str(opts["cpu_threads"]))
    os.environ.setdefault("MKL_NUM_THREADS", str(opts["cpu_threads"]))
    os.chdir(PROJECT_ROOT)

    try:
        from ultralytics import YOLO

        yolo_model = YOLO(opts["yolo_model"])
        while True:
            item = task_queue.get()
            if item is None:
                break
            video_path = Path(item)
            try:
                n_segments, message = process_single_video(video_path, yolo_model, opts["output_dir"], opts, device)
                result_queue.put(("video", True, str(video_path), worker_idx, gpu_id, n_segments, message))
            except Exception:
                result_queue.put(("video", False, str(video_path), worker_idx, gpu_id, 0, traceback.format_exc()))
    except Exception:
        result_queue.put(("worker_error", False, "", worker_idx, gpu_id, 0, traceback.format_exc()))


def collect_mp4_files(input_dir):
    return sorted(p for p in Path(input_dir).iterdir() if p.is_file() and p.suffix.lower() == ".mp4")


def parse_args():
    parser = argparse.ArgumentParser(description="Timeline-chunked primary-subject action extractor (resident YOLO workers)")
    parser.add_argument("-i", "--input_dir", type=str, required=True, help="Input video directory")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("-w", "--workers", type=int, default=None, help="Total workers; defaults to one per GPU")
    parser.add_argument("--workers_per_gpu", type=int, default=1, help="Workers launched per GPU when --workers is omitted")
    parser.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs (e.g., '0,1,2,3') or 'cpu'")
    parser.add_argument("--cpu_threads", type=int, default=1, help="OpenMP/MKL CPU threads per worker")
    parser.add_argument("--yolo_model", type=str, default="inputs/checkpoints/yolo/yolov8x.pt", help="Path to YOLO checkpoint (e.g., yolov8s.pt for faster inference)")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference resolution (e.g., 480 for faster processing)")
    parser.add_argument("--vid_stride", type=int, default=1, help="YOLO frame sampling stride (2/3/4 for speedup)")
    parser.add_argument(
        "--boundary_mode",
        choices=["discard", "expand"],
        default="discard",
        help="Boundary recovery when vid_stride > 1: discard drops unknown edge frames; expand pads half a stride outward.",
    )
    parser.add_argument("--min_track_len", type=int, default=50)
    parser.add_argument("--max_jump_ratio", type=float, default=0.2)
    parser.add_argument("--trim_edges", type=int, default=5)
    parser.add_argument("--max_lost_frames", type=int, default=5)
    parser.add_argument("--ffmpeg_mode", choices=["reencode", "copy"], default="reencode", help="copy is fast but not frame-accurate; reencode is accurate")
    parser.add_argument("--ffmpeg_preset", type=str, default="fast")
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output segments")
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    mp4_files = collect_mp4_files(input_dir)
    if not mp4_files:
        print(f"No .mp4 files found in {input_dir}.")
        return

    yolo_model = Path(args.yolo_model).expanduser()
    if not yolo_model.is_absolute():
        yolo_model = (PROJECT_ROOT / yolo_model).resolve()
    if not yolo_model.exists():
        raise FileNotFoundError(f"YOLO model not found: {yolo_model}")

    gpu_ids = parse_gpus(args.gpus)
    if args.workers is None:
        num_workers = len(gpu_ids) * args.workers_per_gpu
    else:
        num_workers = args.workers
    if num_workers < 1:
        raise SystemExit("--workers must be >= 1")

    opts = {
        "output_dir": output_dir,
        "yolo_model": str(yolo_model),
        "cpu_threads": args.cpu_threads,
        "imgsz": args.imgsz,
        "vid_stride": max(1, args.vid_stride),
        "boundary_mode": args.boundary_mode,
        "min_track_len": args.min_track_len,
        "max_jump_ratio": args.max_jump_ratio,
        "trim_edges": args.trim_edges,
        "max_lost_frames": args.max_lost_frames,
        "ffmpeg_mode": args.ffmpeg_mode,
        "ffmpeg_preset": args.ffmpeg_preset,
        "crf": args.crf,
        "overwrite": args.overwrite,
    }

    print(f"Found {len(mp4_files)} videos.")
    print(f"YOLO model: {yolo_model}")
    print(f"Launching {num_workers} resident workers on GPUs: {gpu_ids}")
    print(
        f"vid_stride={opts['vid_stride']}, imgsz={opts['imgsz']}, "
        f"boundary_mode={opts['boundary_mode']}, ffmpeg_mode={opts['ffmpeg_mode']}\n"
    )

    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()

    for video_path in mp4_files:
        task_queue.put(str(video_path))
    for _ in range(num_workers):
        task_queue.put(None)

    workers = []
    for worker_idx in range(num_workers):
        gpu_id = gpu_ids[worker_idx % len(gpu_ids)]
        proc = ctx.Process(target=worker_loop, args=(worker_idx, gpu_id, task_queue, result_queue, opts))
        proc.start()
        workers.append(proc)

    failures = []
    completed = 0
    total_segments = 0
    try:
        with tqdm(total=len(mp4_files), desc="Extraction progress") as pbar:
            while completed < len(mp4_files):
                try:
                    kind, success, path, worker_idx, gpu_id, n_segments, message = result_queue.get(timeout=5)
                except Empty:
                    if not any(proc.is_alive() for proc in workers):
                        break
                    continue

                if kind == "worker_error":
                    failures.append((f"worker-{worker_idx}@gpu-{gpu_id}", message))
                    tqdm.write(f"\n[Worker error] worker={worker_idx}, gpu={gpu_id}\n{message}")
                    continue

                completed += 1
                total_segments += n_segments
                pbar.update(1)
                if not success:
                    failures.append((path, message))
                    tqdm.write(f"\n[Failed] worker={worker_idx}, gpu={gpu_id}, video={Path(path).name}\n{message}")
    finally:
        for proc in workers:
            proc.join(timeout=5)
        for proc in workers:
            if proc.is_alive():
                proc.terminate()
                proc.join()

    if completed != len(mp4_files):
        failures.append(("batch", f"Only completed {completed}/{len(mp4_files)} videos; at least one worker exited early."))
    print(f"\nCompleted videos: {completed}/{len(mp4_files)}, extracted segments: {total_segments}")
    if failures:
        print(f"Failed count: {len(failures)}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
