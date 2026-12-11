import argparse
import multiprocessing as mp
import os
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


def worker_loop(worker_idx, gpu_id, task_queue, result_queue, opts):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    os.environ.setdefault('OMP_NUM_THREADS', str(opts['cpu_threads']))
    os.environ.setdefault('MKL_NUM_THREADS', str(opts['cpu_threads']))
    os.chdir(PROJECT_ROOT)

    try:
        import torch
        from tools.demo.demo import build_demo_cfg, run_demo

        if torch.cuda.is_available():
            torch.cuda.set_device(0)

        model = None
        preprocessors = {} if opts['reuse_preprocess_models'] else None
        render_cache = {}

        while True:
            mp4_path = task_queue.get()
            if mp4_path is None:
                break

            mp4_path = Path(mp4_path)
            try:
                cfg = build_demo_cfg(
                    video=mp4_path,
                    output_root=opts['output_root'],
                    static_cam=opts['static_cam'],
                    use_dpvo=opts['use_dpvo'],
                    f_mm=opts['f_mm'],
                    verbose=opts['verbose'],
                )
                model = run_demo(
                    cfg,
                    model=model,
                    preprocessors=preprocessors,
                    render_cache=render_cache,
                    render=not opts['skip_render'],
                )
                if opts['reload_model_per_video']:
                    del model
                    model = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                result_queue.put(('video', True, str(mp4_path), worker_idx, gpu_id, ''))
            except Exception:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                result_queue.put(('video', False, str(mp4_path), worker_idx, gpu_id, traceback.format_exc()))
    except Exception:
        result_queue.put(('worker_error', False, '', worker_idx, gpu_id, traceback.format_exc()))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--folder', type=str, required=True)
    parser.add_argument('-d', '--output_root', type=str, default=None)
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
    parser.add_argument(
        '--reuse_preprocess_models',
        action='store_true',
        help='Keep Tracker, VitPose and HMR2 feature extractor loaded in each worker. Faster, but uses more VRAM.',
    )
    parser.add_argument(
        '--reload_model_per_video',
        action='store_true',
        help='Unload the GVHMR model after each video. Slower, but lowers peak VRAM during preprocessing.',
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
        'reuse_preprocess_models': args.reuse_preprocess_models,
        'reload_model_per_video': args.reload_model_per_video,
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
    print(f'Found {len(videos)} videos. Started {num_workers} workers on GPUs {gpu_ids}.')
    try:
        with tqdm(total=len(videos), desc='GVHMR folder') as pbar:
            while completed < len(videos):
                try:
                    item = result_queue.get(timeout=5)
                except Empty:
                    if not any(proc.is_alive() for proc in workers):
                        break
                    continue

                kind, success, path, worker_idx, gpu_id, message = item
                if kind == 'worker_error':
                    failures.append((f'worker-{worker_idx}@gpu-{gpu_id}', message))
                    tqdm.write(f'\n[Worker error] worker={worker_idx}, gpu={gpu_id}\n{message}')
                    continue

                completed += 1
                pbar.update(1)
                if not success:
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
    if failures:
        print(f'Finished with {len(failures)} failure(s).')
        raise SystemExit(1)
    print('All videos finished successfully.')


if __name__ == '__main__':
    main()
