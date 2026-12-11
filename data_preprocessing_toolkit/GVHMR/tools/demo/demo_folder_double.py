import argparse
import multiprocessing as mp
import os
import shutil
import sys
import traceback
from pathlib import Path
from queue import Empty

from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_gpus(gpus):
    gpu_ids = []
    for item in gpus.split(','):
        item = item.strip()
        if item:
            gpu_ids.append(int(item))
    if not gpu_ids:
        raise ValueError("--gpus must contain at least one GPU id")
    return gpu_ids


def collect_videos(folder, recursive=False):
    folder = Path(folder)
    iterator = folder.rglob('*') if recursive else folder.iterdir()
    return sorted(p for p in iterator if p.is_file() and p.suffix.lower() == '.mp4')



def build_frame_side_tracks(track_history, video_path, num_subjects, min_track_len, min_track_coverage, min_box_height_ratio):
    """Build pseudo tracks by choosing left/right detections frame by frame.

    This is useful for side-by-side sparring videos where YOLO/ByteTrack may switch
    identities during partial overlap. The output follows screen side rather than
    long-term person identity.
    """
    import numpy as np
    from hmr4d.utils.video_io_utils import get_video_lwh

    if num_subjects != 2:
        return []

    length, width, height = get_video_lwh(video_path)
    side_data = {
        'left': {'frame_ids': [], 'boxes': [], 'areas': []},
        'right': {'frame_ids': [], 'boxes': [], 'areas': []},
    }

    for frame_id, detections in enumerate(track_history):
        frame_boxes = []
        for det in detections:
            box = np.asarray(det['bbx_xyxy'], dtype=np.float32)
            box_w = float(box[2] - box[0])
            box_h = float(box[3] - box[1])
            if box_w <= 1 or box_h <= height * min_box_height_ratio:
                continue
            cx = float((box[0] + box[2]) * 0.5)
            area = box_w * box_h
            frame_boxes.append({'box': box, 'cx': cx, 'area': area})

        if not frame_boxes:
            continue

        left_boxes = [b for b in frame_boxes if b['cx'] < width * 0.5]
        right_boxes = [b for b in frame_boxes if b['cx'] >= width * 0.5]
        chosen = {}
        if left_boxes and right_boxes:
            chosen['left'] = max(left_boxes, key=lambda b: b['area'])
            chosen['right'] = max(right_boxes, key=lambda b: b['area'])
        elif len(frame_boxes) >= 2:
            # During overlap both centers can drift to the same half. Keep the two
            # strongest boxes and assign them by x order for this frame.
            strongest = sorted(frame_boxes, key=lambda b: b['area'], reverse=True)[:2]
            strongest = sorted(strongest, key=lambda b: b['cx'])
            chosen['left'], chosen['right'] = strongest[0], strongest[1]
        else:
            side = 'left' if frame_boxes[0]['cx'] < width * 0.5 else 'right'
            chosen[side] = frame_boxes[0]

        for side, item in chosen.items():
            side_data[side]['frame_ids'].append(frame_id)
            side_data[side]['boxes'].append(item['box'])
            side_data[side]['areas'].append(item['area'])

    tracks = []
    for side in ('left', 'right'):
        data = side_data[side]
        if len(data['frame_ids']) < min_track_len:
            continue
        if length > 0 and len(data['frame_ids']) / length < min_track_coverage:
            continue
        boxes_np = np.asarray(data['boxes'], dtype=np.float32)
        areas_np = np.asarray(data['areas'], dtype=np.float32)
        mean_cx = float(((boxes_np[:, 0] + boxes_np[:, 2]) * 0.5).mean())
        tracks.append(
            {
                'track_id': f'frame_{side}',
                'frame_ids': data['frame_ids'],
                'boxes': boxes_np,
                'score': float(areas_np.sum() / max(width * height, 1)),
                'mean_area': float(areas_np.mean() / max(width * height, 1)),
                'mean_cx': mean_cx,
                'side': side,
                'length': length,
                'width': width,
                'height': height,
            }
        )

    return sorted(tracks, key=lambda item: item['mean_cx'])

def build_track_candidates(track_history, video_path, min_track_len, min_track_coverage):
    import numpy as np
    from hmr4d.utils.preproc import Tracker
    from hmr4d.utils.video_io_utils import get_video_lwh

    length, width, height = get_video_lwh(video_path)
    id_to_frame_ids, id_to_bbx_xyxys, id_sorted = Tracker.sort_track_length(track_history, video_path)

    candidates = []
    for track_id in id_sorted:
        frame_ids = id_to_frame_ids[track_id]
        boxes = id_to_bbx_xyxys[track_id]
        if len(frame_ids) < min_track_len:
            continue
        if length > 0 and len(frame_ids) / length < min_track_coverage:
            continue

        boxes_np = np.asarray(boxes)
        wh = boxes_np[:, 2:] - boxes_np[:, :2]
        area_sum = float((wh[:, 0] * wh[:, 1]).sum() / max(width * height, 1))
        mean_area = float((wh[:, 0] * wh[:, 1]).mean() / max(width * height, 1))
        mean_cx = float(((boxes_np[:, 0] + boxes_np[:, 2]) * 0.5).mean())
        score = area_sum
        candidates.append(
            {
                'track_id': track_id,
                'frame_ids': frame_ids,
                'boxes': boxes_np,
                'score': score,
                'mean_area': mean_area,
                'mean_cx': mean_cx,
                'side': 'left' if mean_cx < width * 0.5 else 'right',
                'length': length,
                'width': width,
                'height': height,
            }
        )

    return sorted(candidates, key=lambda item: item['score'], reverse=True)


def fallback_select(candidates, num_subjects, min_center_separation):
    selected = []
    for cand in candidates:
        width = cand['width']
        min_sep_px = min_center_separation * width
        if all(abs(cand['mean_cx'] - prev['mean_cx']) >= min_sep_px for prev in selected):
            selected.append(cand)
            if len(selected) >= num_subjects:
                return sorted(selected, key=lambda item: item['mean_cx'])

    # If strict spatial separation did not find enough tracks, fill with the next strongest tracks.
    selected_ids = {item['track_id'] for item in selected}
    for cand in candidates:
        if cand['track_id'] in selected_ids:
            continue
        selected.append(cand)
        if len(selected) >= num_subjects:
            break
    return sorted(selected, key=lambda item: item['mean_cx'])


def select_subject_tracks(
    track_history,
    video_path,
    num_subjects=2,
    strategy='side',
    min_track_len=30,
    min_track_coverage=0.25,
    min_center_separation=0.15,
    min_box_height_ratio=0.15,
):
    if strategy == 'frame_side':
        tracks = build_frame_side_tracks(
            track_history,
            video_path,
            num_subjects,
            min_track_len,
            min_track_coverage,
            min_box_height_ratio,
        )
        if tracks:
            return tracks

    candidates = build_track_candidates(track_history, video_path, min_track_len, min_track_coverage)
    if not candidates:
        return []

    if strategy == 'side' and num_subjects == 2:
        left = [c for c in candidates if c['side'] == 'left']
        right = [c for c in candidates if c['side'] == 'right']
        if left and right:
            return sorted([left[0], right[0]], key=lambda item: item['mean_cx'])

    return fallback_select(candidates, num_subjects, min_center_separation)


def save_track_bbx(cfg, track):
    import torch
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from hmr4d.utils.net_utils import moving_average_smooth
    from hmr4d.utils.seq_utils import get_frame_id_list_from_mask, frame_id_to_mask, linear_interpolate_frame_ids, rearrange_by_mask

    frame_ids = torch.tensor(track['frame_ids']).long()
    boxes = torch.tensor(track['boxes']).float()
    length = int(track['length'])

    mask = frame_id_to_mask(frame_ids, length)
    bbx_xyxy = rearrange_by_mask(boxes, mask)
    missing_frame_id_list = get_frame_id_list_from_mask(~mask)
    bbx_xyxy = linear_interpolate_frame_ids(bbx_xyxy, missing_frame_id_list)
    bbx_xyxy = moving_average_smooth(bbx_xyxy, window_size=5, dim=0)
    bbx_xyxy = moving_average_smooth(bbx_xyxy, window_size=5, dim=0)
    bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()

    bbx_path = Path(cfg.paths.bbx)
    bbx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'bbx_xyxy': bbx_xyxy, 'bbx_xys': bbx_xys, 'track_id': track['track_id'], 'side': track['side']}, bbx_path)


def process_video_double(mp4_path, tracker, model, preprocessors, render_cache, opts):
    import torch
    from hmr4d.utils.video_io_utils import get_video_lwh
    from tools.demo.demo import build_demo_cfg, run_demo

    mp4_path = Path(mp4_path)
    track_history = tracker.track(str(mp4_path))
    tracks = select_subject_tracks(
        track_history,
        mp4_path,
        num_subjects=opts['num_subjects'],
        strategy=opts['track_strategy'],
        min_track_len=opts['min_track_len'],
        min_track_coverage=opts['min_track_coverage'],
        min_center_separation=opts['min_center_separation'],
        min_box_height_ratio=opts['min_box_height_ratio'],
    )

    if opts['require_two'] and len(tracks) < 2:
        raise RuntimeError(f'{mp4_path.name}: expected two subjects, selected {len(tracks)}')
    if not tracks:
        return model, 0, 'no valid person tracks'

    shared_slam = None
    subject_count = 0
    summaries = []
    for subject_idx, track in enumerate(tracks):
        suffix = f"person{subject_idx:02d}_{track['side']}"
        video_name = f"{mp4_path.stem}_{suffix}"
        cfg = build_demo_cfg(
            video=mp4_path,
            output_root=opts['output_root'],
            static_cam=opts['static_cam'],
            use_dpvo=opts['use_dpvo'],
            f_mm=opts['f_mm'],
            verbose=opts['verbose'],
            video_name=video_name,
            copy_video=opts['copy_video'],
        )
        save_track_bbx(cfg, track)

        if shared_slam is not None and not opts['static_cam']:
            slam_path = Path(cfg.paths.slam)
            slam_path.parent.mkdir(parents=True, exist_ok=True)
            if not slam_path.exists():
                shutil.copy2(shared_slam, slam_path)

        model = run_demo(
            cfg,
            model=model,
            preprocessors=preprocessors,
            render_cache=render_cache,
            render=not opts['skip_render'],
        )
        if not opts['static_cam'] and shared_slam is None and Path(cfg.paths.slam).exists():
            shared_slam = Path(cfg.paths.slam)

        subject_count += 1
        summaries.append(f"{suffix}:track={track['track_id']},score={track['score']:.2f}")

        if opts['reload_model_per_subject']:
            del model
            model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return model, subject_count, '; '.join(summaries)


def worker_loop(worker_idx, gpu_id, task_queue, result_queue, opts):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    os.environ.setdefault('OMP_NUM_THREADS', str(opts['cpu_threads']))
    os.environ.setdefault('MKL_NUM_THREADS', str(opts['cpu_threads']))
    os.chdir(PROJECT_ROOT)

    try:
        import torch
        from hmr4d.utils.preproc import Tracker

        if torch.cuda.is_available():
            torch.cuda.set_device(0)

        tracker = Tracker()
        model = None
        preprocessors = {} if opts['reuse_preprocess_models'] else None
        render_cache = {}

        while True:
            mp4_path = task_queue.get()
            if mp4_path is None:
                break

            try:
                model, subject_count, summary = process_video_double(
                    mp4_path,
                    tracker=tracker,
                    model=model,
                    preprocessors=preprocessors,
                    render_cache=render_cache,
                    opts=opts,
                )
                if opts['reload_model_per_video']:
                    del model
                    model = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                result_queue.put(('video', True, str(mp4_path), worker_idx, gpu_id, subject_count, summary))
            except Exception:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                result_queue.put(('video', False, str(mp4_path), worker_idx, gpu_id, 0, traceback.format_exc()))
    except Exception:
        result_queue.put(('worker_error', False, '', worker_idx, gpu_id, 0, traceback.format_exc()))


def parse_args():
    parser = argparse.ArgumentParser(description='Batch GVHMR demo for two-person side-by-side scenes.')
    parser.add_argument('-f', '--folder', type=str, required=True)
    parser.add_argument('-d', '--output_root', type=str, default='outputs/demo_double')
    parser.add_argument('-s', '--static_cam', action='store_true')
    parser.add_argument('--gpus', type=str, default='0', help="GPU ID list, e.g. '0,1,2,3'")
    parser.add_argument('--workers', type=int, default=None, help='Total worker processes. Default: one worker per GPU.')
    parser.add_argument('--workers_per_gpu', type=int, default=1, help='Used only when --workers is not set.')
    parser.add_argument('--cpu_threads', type=int, default=1, help='CPU threads per worker for OpenMP/MKL.')
    parser.add_argument('--recursive', action='store_true', help='Search mp4 files recursively.')
    parser.add_argument('--use_dpvo', action='store_true', help='Forward --use_dpvo to demo.py.')
    parser.add_argument('--f_mm', type=int, default=None, help='Forward --f_mm to demo.py.')
    parser.add_argument('--verbose', action='store_true', help='Forward --verbose to demo.py.')
    parser.add_argument('--skip_render', action='store_true', help='Only save hmr4d_results.pt, skip mp4 rendering.')
    parser.add_argument('--copy_video', action='store_true', help='Copy each input video into each subject output folder.')
    parser.add_argument('--num_subjects', type=int, default=2, help='Number of subject tracks to process per video.')
    parser.add_argument(
        '--track_strategy',
        choices=['side', 'top', 'frame_side'],
        default='side',
        help='side chooses strongest left/right track ids; frame_side chooses left/right boxes per frame for overlap/id-switch cases; top chooses strongest separated tracks.',
    )
    parser.add_argument('--min_track_len', type=int, default=30, help='Minimum detected frames for a track.')
    parser.add_argument('--min_track_coverage', type=float, default=0.25, help='Minimum detected-frame ratio for a track.')
    parser.add_argument('--min_center_separation', type=float, default=0.15, help='Fallback minimum x-center separation as a ratio of image width.')
    parser.add_argument('--min_box_height_ratio', type=float, default=0.15, help='Minimum detection box height ratio used by frame_side.')
    parser.add_argument('--require_two', action='store_true', help='Fail a video unless two subject tracks are selected.')
    parser.add_argument(
        '--reuse_preprocess_models',
        action='store_true',
        help='Keep VitPose and HMR2 feature extractor loaded in each worker. Faster, but uses more VRAM.',
    )
    parser.add_argument(
        '--reload_model_per_video',
        action='store_true',
        help='Unload the GVHMR model after each video. Slower, but lowers peak VRAM.',
    )
    parser.add_argument(
        '--reload_model_per_subject',
        action='store_true',
        help='Unload the GVHMR model after each subject. Slowest, lowest VRAM.',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    gpu_ids = parse_gpus(args.gpus)
    videos = collect_videos(args.folder, recursive=args.recursive)
    if not videos:
        raise SystemExit(f'No mp4 files found in {args.folder}')

    if args.workers is None:
        num_workers = len(gpu_ids) * args.workers_per_gpu
    else:
        num_workers = args.workers
    if num_workers < 1:
        raise SystemExit('--workers must be >= 1')

    opts = {
        'output_root': args.output_root,
        'static_cam': args.static_cam,
        'use_dpvo': args.use_dpvo,
        'f_mm': args.f_mm,
        'verbose': args.verbose,
        'skip_render': args.skip_render,
        'copy_video': args.copy_video,
        'num_subjects': args.num_subjects,
        'track_strategy': args.track_strategy,
        'min_track_len': args.min_track_len,
        'min_track_coverage': args.min_track_coverage,
        'min_center_separation': args.min_center_separation,
        'min_box_height_ratio': args.min_box_height_ratio,
        'require_two': args.require_two,
        'reuse_preprocess_models': args.reuse_preprocess_models,
        'reload_model_per_video': args.reload_model_per_video,
        'reload_model_per_subject': args.reload_model_per_subject,
        'cpu_threads': args.cpu_threads,
    }

    ctx = mp.get_context('spawn')
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()

    for video in videos:
        task_queue.put(str(video.resolve()))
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
    total_subjects = 0
    print(f'Found {len(videos)} videos. Started {num_workers} workers on GPUs {gpu_ids}.')
    try:
        with tqdm(total=len(videos), desc='GVHMR double folder') as pbar:
            while completed < len(videos):
                try:
                    item = result_queue.get(timeout=5)
                except Empty:
                    if not any(proc.is_alive() for proc in workers):
                        break
                    continue

                kind, success, path, worker_idx, gpu_id, subject_count, message = item
                if kind == 'worker_error':
                    failures.append((f'worker-{worker_idx}@gpu-{gpu_id}', message))
                    tqdm.write(f'\n[Worker error] worker={worker_idx}, gpu={gpu_id}\n{message}')
                    continue

                completed += 1
                total_subjects += subject_count
                pbar.update(1)
                if success:
                    tqdm.write(f'[OK] worker={worker_idx}, gpu={gpu_id}, video={Path(path).name}, subjects={subject_count}: {message}')
                else:
                    failures.append((path, message))
                    tqdm.write(f'\n[Failed] worker={worker_idx}, gpu={gpu_id}, video={Path(path).name}\n{message}')
    finally:
        for proc in workers:
            proc.join(timeout=5)
        for proc in workers:
            if proc.is_alive():
                proc.terminate()
                proc.join()

    if completed != len(videos):
        failures.append(('batch', f'Only completed {completed}/{len(videos)} videos; at least one worker exited early.'))
    print(f'Finished {completed}/{len(videos)} videos, produced {total_subjects} subject runs.')
    if failures:
        print(f'Finished with {len(failures)} failure(s).')
        raise SystemExit(1)
    print('All videos finished successfully.')


if __name__ == '__main__':
    main()
