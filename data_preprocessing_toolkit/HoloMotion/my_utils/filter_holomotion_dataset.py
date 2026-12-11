#!/usr/bin/env python3
"""Filter HoloMotion NPZ clips or packed HDF5 datasets.

The script accepts either:
- a directory of HoloMotion NPZ clips, usually produced by gmr_to_holomotion;
- a packed HDF5 root containing manifest.json, or a parent directory with one
  or more such roots.

It writes a new dataset directory. By default the output keeps accepted clips.
With --invert, the output keeps rejected clips instead.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

try:
    import h5py
except Exception:  # pragma: no cover - h5py is only required for HDF5 mode.
    h5py = None


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "holomotion_filter_config.yaml"

ALIASES: Dict[str, Tuple[str, ...]] = {
    "dof_pos": ("ref_dof_pos", "dof_pos"),
    "dof_vel": ("ref_dof_vel", "dof_vel", "dof_vels"),
    "global_translation": ("ref_global_translation", "global_translation"),
    "global_rotation_quat": (
        "ref_global_rotation_quat",
        "global_rotation_quat",
    ),
    "global_velocity": ("ref_global_velocity", "global_velocity"),
    "global_angular_velocity": (
        "ref_global_angular_velocity",
        "global_angular_velocity",
    ),
}

TIME_SERIES_ALIASES = {
    name for aliases in ALIASES.values() for name in aliases
}


@dataclass
class EvaluationResult:
    motion_key: str
    source: str
    accepted: bool
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    repaired_segments: int = 0
    repaired_frames: int = 0
    butterworth_applied: bool = False
    keyword: Optional[str] = None
    selected: bool = False


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def set_nested(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    cur = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def set_threshold_value(cfg: Dict[str, Any], path: str, value: float) -> None:
    thresholds = cfg.setdefault("kinematic_filter", {}).setdefault("thresholds", {})
    spec = thresholds.setdefault(path, {"op": ">"})
    if not isinstance(spec, dict):
        spec = {"op": ">"}
        thresholds[path] = spec
    spec["value"] = float(value)


def resolve_path(path: str | os.PathLike[str]) -> Path:
    return Path(path).expanduser().resolve()


def resolve_existing_file(path_like: str | os.PathLike[str]) -> Optional[Path]:
    raw = Path(path_like).expanduser()
    candidates: List[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend([Path.cwd() / raw, REPO_ROOT / raw, REPO_ROOT.parent / raw])
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved
    return None


def rel_display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except Exception:
        return str(path)


def pick_array(
    arrays: Mapping[str, np.ndarray], canonical_name: str
) -> Tuple[Optional[str], Optional[np.ndarray]]:
    for key in ALIASES.get(canonical_name, (canonical_name,)):
        if key in arrays:
            return key, arrays[key]
    return None, None


def parse_metadata(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    try:
        if isinstance(value, np.ndarray):
            if value.shape == ():
                value = value.item()
            else:
                value = str(value)
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if isinstance(value, str):
            return json.loads(value)
        if isinstance(value, Mapping):
            return dict(value)
    except Exception:
        return {"raw_metadata": str(value)}
    return {"raw_metadata": str(value)}


def motion_key_from_metadata(
    metadata: Mapping[str, Any],
    fallback: str,
) -> str:
    for field in ("motion_key", "raw_motion_key", "display_motion_id", "name"):
        value = metadata.get(field)
        if isinstance(value, str) and value:
            return value
    return fallback


def motion_name_candidates(
    motion_key: str,
    metadata: Mapping[str, Any],
    source: str,
) -> List[str]:
    out = [motion_key, source, Path(source).stem]
    for field in (
        "motion_key",
        "raw_motion_key",
        "display_motion_id",
        "name",
        "source_filename",
        "source_file",
    ):
        value = metadata.get(field)
        if isinstance(value, str) and value:
            out.append(value)
    return list(dict.fromkeys(out))


def keyword_hit(
    candidates: Sequence[str],
    cfg: Mapping[str, Any],
    extra_keywords: Sequence[str],
) -> Optional[str]:
    if not bool(cfg.get("enabled", True)):
        return None
    keywords = list(cfg.get("keywords", []) or []) + list(extra_keywords)
    if not keywords:
        return None
    case_insensitive = bool(cfg.get("case_insensitive", True))
    haystack = " ".join(candidates)
    if case_insensitive:
        haystack = haystack.lower()
        keywords = [k.lower() for k in keywords]
    for kw in keywords:
        if kw and kw in haystack:
            return kw
    return None


def load_robot_dof_names(robot_config_path: Optional[str]) -> List[str]:
    if not robot_config_path:
        return []
    path = resolve_existing_file(robot_config_path)
    if path is None:
        print(f"[WARN] robot_config not found: {robot_config_path}")
        return []
    if not path.is_file():
        return []
    try:
        cfg = load_yaml(path)
        robot = cfg.get("robot", {})
        names = robot.get("dof_names", [])
        if isinstance(names, list):
            return [str(x) for x in names]
    except Exception:
        return []
    return []


def infer_fps(metadata: Mapping[str, Any], cfg: Mapping[str, Any]) -> float:
    for field in ("motion_fps", "fps", "mocap_frame_rate", "mocap_framerate"):
        value = metadata.get(field)
        try:
            if value is not None:
                fps = float(value)
                if fps > 0.0:
                    return fps
        except Exception:
            pass
    return float(cfg.get("motion", {}).get("default_fps", 50.0))


def finite_difference_time(a: np.ndarray, dt: float) -> np.ndarray:
    if a.shape[0] < 2 or dt <= 0.0:
        return np.zeros_like(a, dtype=np.float32)
    return np.gradient(
        a.astype(np.float64, copy=False),
        dt,
        axis=0,
        edge_order=2 if a.shape[0] >= 3 else 1,
    ).astype(np.float32, copy=False)


def quat_normalize_xyzw(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    norm = np.where(norm == 0.0, 1.0, norm)
    return (q / norm).astype(np.float32, copy=False)


def quat_hemisphere_align_xyzw(q: np.ndarray) -> np.ndarray:
    if q.shape[0] == 0:
        return q.astype(np.float32, copy=True)
    aligned = q.astype(np.float32, copy=True)
    prev = aligned[0]
    for idx in range(1, aligned.shape[0]):
        dots = np.sum(prev * aligned[idx], axis=-1)
        mask = dots < 0.0
        if np.any(mask):
            aligned[idx, mask] = -aligned[idx, mask]
        prev = aligned[idx]
    return aligned


def quat_conjugate_xyzw(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., :3] = -out[..., :3]
    return out


def quat_multiply_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    av = a[..., :3]
    aw = a[..., 3:4]
    bv = b[..., :3]
    bw = b[..., 3:4]
    vec = aw * bv + bw * av + np.cross(av, bv)
    scalar = aw * bw - np.sum(av * bv, axis=-1, keepdims=True)
    return np.concatenate([vec, scalar], axis=-1)


def angular_velocity_from_quat_xyzw(q: np.ndarray, q_dot: np.ndarray) -> np.ndarray:
    prod = quat_multiply_xyzw(quat_conjugate_xyzw(q), q_dot)
    return (2.0 * prod[..., :3]).astype(np.float32, copy=False)


def lowpass_time(a: np.ndarray, fps: float, cutoff_hz: float, order: int) -> np.ndarray:
    try:
        from scipy.signal import butter, filtfilt
    except Exception as exc:
        raise RuntimeError(
            "scipy is required for --enable-butterworth-filter"
        ) from exc

    t = int(a.shape[0])
    if t < 3 or fps <= 0.0 or cutoff_hz <= 0.0:
        return a.astype(np.float32, copy=True)
    nyquist = 0.5 * float(fps)
    wn = min(float(cutoff_hz) / nyquist, 0.999)
    if wn <= 0.0:
        return a.astype(np.float32, copy=True)
    flat = a.astype(np.float64, copy=False).reshape(t, -1)
    b, a_coefs = butter(int(order), wn, btype="low", analog=False)
    maxlen = max(len(b), len(a_coefs))
    padlen_required = max(3 * (maxlen - 1), 3 * maxlen)
    if t <= padlen_required:
        return a.astype(np.float32, copy=True)
    filtered = filtfilt(b, a_coefs, flat, axis=0, method="pad")
    return filtered.reshape(a.shape).astype(np.float32, copy=False)


def summary(arr: np.ndarray) -> Dict[str, float]:
    if arr.size == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "q25": 0.0,
            "q75": 0.0,
        }
    values = arr.astype(float, copy=False)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
    }


def deep_get(container: Mapping[str, Any], path: str) -> Optional[float]:
    cur: Any = container
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    if isinstance(cur, (int, float, np.integer, np.floating)):
        return float(cur)
    return None


def eval_rule(value: float, op: str, threshold: float) -> bool:
    if op == ">":
        return value > threshold
    if op == ">=":
        return value >= threshold
    if op == "<":
        return value < threshold
    if op == "<=":
        return value <= threshold
    if op == "==":
        return value == threshold
    if op == "!=":
        return value != threshold
    raise ValueError(f"Unsupported threshold op: {op}")


def find_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for idx, val in enumerate(mask.astype(bool).tolist()):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def float_list(value: Any) -> List[float]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return [float(value)]


def run_dicts(mask: np.ndarray, min_length: int) -> List[Dict[str, int]]:
    return [
        {"start": int(start), "end": int(end), "length": int(end - start + 1)}
        for start, end in find_runs(mask)
        if end - start + 1 >= min_length
    ]


def detect_big_jump_runs(
    arrays: Mapping[str, np.ndarray],
    cfg: Mapping[str, Any],
) -> Tuple[List[Tuple[int, int]], Dict[str, float]]:
    glitch_cfg = cfg.get("glitch", {})
    dof_thresh = math.radians(float(glitch_cfg.get("dof_jump_threshold_deg", 45.0)))
    body_thresh = float(glitch_cfg.get("body_jump_threshold_m", 0.45))
    _, dof_pos = pick_array(arrays, "dof_pos")
    _, global_translation = pick_array(arrays, "global_translation")

    t_candidates = []
    if dof_pos is not None and dof_pos.ndim >= 2:
        t_candidates.append(int(dof_pos.shape[0]))
    if global_translation is not None and global_translation.ndim >= 3:
        t_candidates.append(int(global_translation.shape[0]))
    if not t_candidates:
        return [], {"max_dof_step_rad": 0.0, "max_body_step_m": 0.0}

    t = min(t_candidates)
    if t < 2:
        return [], {"max_dof_step_rad": 0.0, "max_body_step_m": 0.0}

    bad = np.zeros(t - 1, dtype=bool)
    max_dof_step = 0.0
    max_body_step = 0.0
    if dof_pos is not None and dof_pos.shape[0] >= t:
        dof_diff = np.abs(np.diff(dof_pos[:t], axis=0))
        dof_step = np.nanmax(dof_diff.reshape(t - 1, -1), axis=1)
        max_dof_step = float(np.nanmax(dof_step)) if dof_step.size else 0.0
        bad |= dof_step >= dof_thresh
    if global_translation is not None and global_translation.shape[0] >= t:
        body_diff = np.linalg.norm(np.diff(global_translation[:t], axis=0), axis=-1)
        body_step = np.nanmax(body_diff.reshape(t - 1, -1), axis=1)
        max_body_step = float(np.nanmax(body_step)) if body_step.size else 0.0
        bad |= body_step >= body_thresh
    return find_runs(bad), {
        "max_dof_step_rad": max_dof_step,
        "max_dof_step_deg": math.degrees(max_dof_step),
        "max_body_step_m": max_body_step,
    }


def copy_arrays(arrays: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        if isinstance(value, np.ndarray):
            out[key] = np.array(value, copy=True)
    return out


def interpolate_time_window(arr: np.ndarray, left: int, right: int) -> None:
    if right <= left + 1:
        return
    span = float(right - left)
    for frame in range(left + 1, right):
        alpha = float(frame - left) / span
        arr[frame] = (1.0 - alpha) * arr[left] + alpha * arr[right]


def repair_short_glitches(
    arrays: Mapping[str, np.ndarray],
    runs: Sequence[Tuple[int, int]],
    cfg: Mapping[str, Any],
) -> Tuple[Dict[str, np.ndarray], int, int]:
    glitch_cfg = cfg.get("glitch", {})
    if not bool(glitch_cfg.get("repair_short_glitches", True)):
        return copy_arrays(arrays), 0, 0
    max_span = int(glitch_cfg.get("max_repair_span_frames", 3))
    if max_span <= 0:
        return copy_arrays(arrays), 0, 0

    out = copy_arrays(arrays)
    if not out:
        return out, 0, 0
    t = min(v.shape[0] for v in out.values() if isinstance(v, np.ndarray) and v.ndim >= 1)
    repaired_segments = 0
    repaired_frames = 0

    for start_edge, end_edge in runs:
        span_edges = end_edge - start_edge + 1
        if span_edges > max_span:
            continue
        left = start_edge
        right = end_edge + 2
        if left < 0 or right >= t:
            continue
        frames_this = max(0, right - left - 1)
        if frames_this == 0:
            continue
        for key, arr in out.items():
            if key == "metadata" or key == "frame_flag":
                continue
            if key not in TIME_SERIES_ALIASES:
                continue
            if not isinstance(arr, np.ndarray) or arr.ndim < 1 or arr.shape[0] <= right:
                continue
            if not np.issubdtype(arr.dtype, np.floating):
                continue
            interpolate_time_window(arr, left, right)
            if "rotation_quat" in key:
                arr[:] = quat_normalize_xyzw(arr)
        repaired_segments += 1
        repaired_frames += frames_this

    return out, repaired_segments, repaired_frames


def apply_butterworth(
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> Tuple[Dict[str, np.ndarray], bool]:
    butter_cfg = cfg.get("butterworth_filter", {})
    if not bool(butter_cfg.get("enabled", False)):
        return copy_arrays(arrays), False
    out = copy_arrays(arrays)
    fps = infer_fps(metadata, cfg)
    cutoff = float(butter_cfg.get("cutoff_hz", 3.0))
    order = int(butter_cfg.get("order", 4))
    dt = 1.0 / fps if fps > 0.0 else 0.0

    dof_key, dof_pos = pick_array(out, "dof_pos")
    dof_vel_key, _ = pick_array(out, "dof_vel")
    if dof_key and dof_pos is not None:
        smoothed = lowpass_time(dof_pos, fps, cutoff, order)
        out[dof_key] = smoothed
        if dof_vel_key:
            out[dof_vel_key] = finite_difference_time(smoothed, dt)

    trans_key, trans = pick_array(out, "global_translation")
    vel_key, _ = pick_array(out, "global_velocity")
    if trans_key and trans is not None:
        smoothed = lowpass_time(trans, fps, cutoff, order)
        out[trans_key] = smoothed
        if vel_key:
            out[vel_key] = finite_difference_time(smoothed, dt)

    rot_key, rot = pick_array(out, "global_rotation_quat")
    ang_vel_key, _ = pick_array(out, "global_angular_velocity")
    if rot_key and rot is not None:
        aligned = quat_hemisphere_align_xyzw(rot)
        smoothed = quat_normalize_xyzw(lowpass_time(aligned, fps, cutoff, order))
        out[rot_key] = smoothed
        if ang_vel_key:
            q_dot = finite_difference_time(smoothed, dt)
            out[ang_vel_key] = angular_velocity_from_quat_xyzw(smoothed, q_dot)
    return out, True


def has_nonfinite(arrays: Mapping[str, np.ndarray]) -> bool:
    for key, arr in arrays.items():
        if key == "metadata":
            continue
        if isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                return True
    return False


def infer_frame_count(
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
) -> int:
    for canonical_name in (
        "dof_pos",
        "global_translation",
        "global_rotation_quat",
        "global_velocity",
        "global_angular_velocity",
        "dof_vel",
    ):
        _, arr = pick_array(arrays, canonical_name)
        if isinstance(arr, np.ndarray) and arr.ndim >= 1:
            return int(arr.shape[0])
    for key, arr in arrays.items():
        if key == "metadata":
            continue
        if isinstance(arr, np.ndarray) and arr.ndim >= 1:
            return int(arr.shape[0])
    for field in ("num_frames", "length", "clip_length", "n_frames"):
        try:
            value = metadata.get(field)
            if value is not None:
                return int(value)
        except Exception:
            pass
    return 0


def check_length_filter(
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> Tuple[bool, Dict[str, int]]:
    length_cfg = cfg.get("length_filter", {})
    if not bool(length_cfg.get("enabled", True)):
        return False, {}
    min_frames = int(length_cfg.get("min_frames", 100))
    frame_count = infer_frame_count(arrays, metadata)
    hit = frame_count < min_frames
    return hit, {"num_frames": int(frame_count), "min_frames": int(min_frames)}


def check_ik_singularity(
    arrays: Mapping[str, np.ndarray],
    dof_names: Sequence[str],
    cfg: Mapping[str, Any],
) -> Tuple[bool, Dict[str, Any]]:
    singular_cfg = cfg.get("ik_singularity", {})
    if not bool(singular_cfg.get("enabled", True)):
        return False, {}
    _, dof_pos = pick_array(arrays, "dof_pos")
    if dof_pos is None or dof_pos.ndim != 2:
        return True, {"reason": "missing_dof_pos_for_ik_singularity"}

    name_to_idx = {name: idx for idx, name in enumerate(dof_names)}
    fallback = singular_cfg.get("fallback_indices", {}) or {}
    mode = str(singular_cfg.get("mode", "stuck_at_limit")).lower()
    profile = str(singular_cfg.get("profile", "loose")).lower()
    if profile not in {"strict", "loose"}:
        raise ValueError(f"Invalid ik_singularity.profile: {profile}")

    def joint_index(joint_name: str) -> Optional[int]:
        idx = name_to_idx.get(joint_name, fallback.get(joint_name))
        if idx is None:
            return None
        idx = int(idx)
        if idx < 0 or idx >= dof_pos.shape[1]:
            return None
        return idx

    if mode in {"stuck", "stuck_at_limit", "limit_stuck", "hard_limit_stuck"}:
        limit_values = singular_cfg.get("limit_values_rad", {}) or {}
        threshold = int(singular_cfg.get("stuck_frame_threshold", 12))
        min_simultaneous = int(singular_cfg.get("min_simultaneous_stuck_joints", 2))
        single_threshold = int(
            singular_cfg.get("single_joint_stuck_frame_threshold", max(60, threshold))
        )
        single_min_ratio = float(singular_cfg.get("single_joint_min_ratio", 0.05))
        tolerance = singular_cfg.get("tolerance_rad", None)
        if tolerance is None:
            tolerance = math.radians(float(singular_cfg.get("tolerance_deg", 0.28648)))
        tolerance = float(tolerance)

        checked_indices: Dict[str, int] = {}
        near_frames_by_joint: Dict[str, int] = {}
        max_run_by_joint: Dict[str, int] = {}
        near_masks_by_joint: Dict[str, np.ndarray] = {}
        runs_by_joint: Dict[str, List[Tuple[int, int]]] = {}
        stuck_frame_mask = np.zeros(dof_pos.shape[0], dtype=bool)

        for joint_name, limit_value in limit_values.items():
            joint_name = str(joint_name)
            idx = joint_index(joint_name)
            if idx is None:
                continue
            checked_indices[joint_name] = idx
            vals = dof_pos[:, idx]
            near_mask = np.zeros(dof_pos.shape[0], dtype=bool)
            for target_value in float_list(limit_value):
                near_mask |= np.abs(vals - target_value) <= tolerance
            near_masks_by_joint[joint_name] = near_mask
            near_count = int(np.count_nonzero(near_mask))
            if near_count > 0:
                near_frames_by_joint[joint_name] = near_count
            runs = find_runs(near_mask)
            runs_by_joint[joint_name] = runs
            max_run = max((end - start + 1 for start, end in runs), default=0)
            if max_run > 0:
                max_run_by_joint[joint_name] = int(max_run)

        raw_groups = singular_cfg.get("stuck_groups", {}) or {}
        if raw_groups:
            groups = {str(name): [str(j) for j in joints] for name, joints in raw_groups.items()}
        else:
            groups = {"all": list(near_masks_by_joint.keys())}

        simultaneous_runs_by_group: Dict[str, List[Dict[str, int]]] = {}
        if min_simultaneous <= 1:
            min_simultaneous = 1
        for group_name, joint_names in groups.items():
            masks = [near_masks_by_joint[j] for j in joint_names if j in near_masks_by_joint]
            if not masks:
                continue
            near_count = np.sum(np.stack(masks, axis=0), axis=0)
            group_mask = near_count >= min_simultaneous
            hit_runs = [
                {"start": int(start), "end": int(end), "length": int(end - start + 1)}
                for start, end in find_runs(group_mask)
                if end - start + 1 >= threshold
            ]
            if hit_runs:
                simultaneous_runs_by_group[str(group_name)] = hit_runs
                for run in hit_runs:
                    stuck_frame_mask[run["start"] : run["end"] + 1] = True

        global_limit_runs: List[Dict[str, int]] = []
        global_min_simultaneous = int(
            singular_cfg.get("global_min_simultaneous_stuck_joints", 0)
        )
        global_threshold = int(
            singular_cfg.get("global_stuck_frame_threshold", threshold)
        )
        if global_min_simultaneous > 0 and global_threshold > 0 and near_masks_by_joint:
            global_count = np.sum(
                np.stack(list(near_masks_by_joint.values()), axis=0), axis=0
            )
            for run in run_dicts(global_count >= global_min_simultaneous, global_threshold):
                segment = global_count[run["start"] : run["end"] + 1]
                run["max_simultaneous_joints"] = int(np.max(segment))
                global_limit_runs.append(run)
                stuck_frame_mask[run["start"] : run["end"] + 1] = True

        fallback_pose_runs_by_group: Dict[str, List[Dict[str, int]]] = {}
        fallback_pose_checked_indices: Dict[str, Dict[str, int]] = {}
        fallback_cfg = singular_cfg.get("fallback_pose", {}) or {}
        if bool(fallback_cfg.get("enabled", False)):
            pose_groups = fallback_cfg.get("groups", {}) or {}
            pose_threshold = int(
                fallback_cfg.get("stuck_frame_threshold", threshold)
            )
            pose_min_simultaneous = int(
                fallback_cfg.get("min_simultaneous_joints", min_simultaneous)
            )
            pose_min_run_ratio = float(fallback_cfg.get("min_run_ratio", 0.0))
            if profile == "loose":
                pose_min_simultaneous = max(
                    pose_min_simultaneous,
                    int(fallback_cfg.get("loose_min_simultaneous_joints", 3)),
                )
                pose_min_run_ratio = max(
                    pose_min_run_ratio,
                    float(fallback_cfg.get("loose_min_run_ratio", 0.05)),
                )
            pose_tolerance = float(fallback_cfg.get("tolerance_rad", 0.02))
            for group_name, joint_targets in pose_groups.items():
                if not isinstance(joint_targets, Mapping):
                    continue
                masks = []
                group_checked: Dict[str, int] = {}
                for joint_name, target_value in joint_targets.items():
                    joint_name = str(joint_name)
                    idx = joint_index(joint_name)
                    if idx is None:
                        continue
                    vals = dof_pos[:, idx]
                    near_mask = np.zeros(dof_pos.shape[0], dtype=bool)
                    for target in float_list(target_value):
                        near_mask |= np.abs(vals - target) <= pose_tolerance
                    masks.append(near_mask)
                    group_checked[joint_name] = idx
                if not masks:
                    continue
                fallback_pose_checked_indices[str(group_name)] = group_checked
                pose_count = np.sum(np.stack(masks, axis=0), axis=0)
                group_runs = []
                for run in run_dicts(
                    pose_count >= pose_min_simultaneous, pose_threshold
                ):
                    segment = pose_count[run["start"] : run["end"] + 1]
                    run["max_simultaneous_joints"] = int(np.max(segment))
                    run["ratio"] = (
                        float(run["length"]) / float(dof_pos.shape[0])
                        if dof_pos.shape[0] > 0
                        else 0.0
                    )
                    if run["ratio"] < pose_min_run_ratio:
                        continue
                    group_runs.append(run)
                    stuck_frame_mask[run["start"] : run["end"] + 1] = True
                if group_runs:
                    fallback_pose_runs_by_group[str(group_name)] = group_runs

        single_joint_stuck_runs: Dict[str, List[Dict[str, int]]] = {}
        if single_threshold > 0:
            for joint_name, runs in runs_by_joint.items():
                hit_runs = []
                for start, end in runs:
                    length = int(end - start + 1)
                    ratio = (
                        float(length) / float(dof_pos.shape[0])
                        if dof_pos.shape[0] > 0
                        else 0.0
                    )
                    if length >= single_threshold and ratio >= single_min_ratio:
                        hit_runs.append(
                            {
                                "start": int(start),
                                "end": int(end),
                                "length": length,
                                "ratio": ratio,
                            }
                        )
                if hit_runs:
                    single_joint_stuck_runs[joint_name] = hit_runs
                    for run in hit_runs:
                        stuck_frame_mask[run["start"] : run["end"] + 1] = True

        stuck_frames = int(np.count_nonzero(stuck_frame_mask))
        stuck_ratio = (
            float(stuck_frames) / float(dof_pos.shape[0])
            if dof_pos.shape[0] > 0
            else 0.0
        )
        hit = bool(
            simultaneous_runs_by_group
            or global_limit_runs
            or fallback_pose_runs_by_group
            or single_joint_stuck_runs
        )
        reason = "ik_singularity"
        if fallback_pose_runs_by_group:
            reason = "ik_singularity:fallback_pose_stuck"
        elif simultaneous_runs_by_group:
            reason = "ik_singularity:hard_limit_group_stuck"
        elif global_limit_runs:
            reason = "ik_singularity:hard_limit_global_stuck"
        elif single_joint_stuck_runs:
            reason = "ik_singularity:single_joint_stuck"

        return hit, {
            "mode": "stuck_at_limit",
            "profile": profile,
            "reason": reason if hit else "",
            "stuck_frame_threshold": threshold,
            "min_simultaneous_stuck_joints": min_simultaneous,
            "global_min_simultaneous_stuck_joints": global_min_simultaneous,
            "global_stuck_frame_threshold": global_threshold,
            "single_joint_stuck_frame_threshold": single_threshold,
            "single_joint_min_ratio": single_min_ratio,
            "tolerance_rad": tolerance,
            "violation_frames": stuck_frames,
            "violation_ratio": stuck_ratio,
            "checked_indices": checked_indices,
            "near_limit_frames_by_joint": near_frames_by_joint,
            "max_consecutive_by_joint": max_run_by_joint,
            "simultaneous_runs_by_group": simultaneous_runs_by_group,
            "global_limit_runs": global_limit_runs,
            "fallback_pose_checked_indices": fallback_pose_checked_indices,
            "fallback_pose_runs_by_group": fallback_pose_runs_by_group,
            "single_joint_stuck_runs": single_joint_stuck_runs,
        }

    if mode in {"range", "range_limits", "legacy_range_limits", "joint_range"}:
        limits = singular_cfg.get("joint_limits_rad", {}) or {}
        if not limits:
            return False, {}

        checked_indices: Dict[str, int] = {}
        violation_by_joint: Dict[str, int] = {}
        frame_mask = np.zeros(dof_pos.shape[0], dtype=bool)
        for joint_name, bounds in limits.items():
            idx = joint_index(str(joint_name))
            if idx is None:
                continue
            checked_indices[str(joint_name)] = idx
            lo, hi = float(bounds[0]), float(bounds[1])
            vals = dof_pos[:, idx]
            mask = (vals < lo) | (vals > hi)
            count = int(np.count_nonzero(mask))
            if count > 0:
                violation_by_joint[str(joint_name)] = count
                frame_mask |= mask

        violation_frames = int(np.count_nonzero(frame_mask))
        violation_ratio = (
            float(violation_frames) / float(dof_pos.shape[0])
            if dof_pos.shape[0] > 0
            else 0.0
        )
        max_frames = int(singular_cfg.get("max_violation_frames", 0))
        max_ratio = float(singular_cfg.get("max_violation_ratio", 0.0))
        hit = violation_frames > max_frames and violation_ratio > max_ratio
        return hit, {
            "mode": "range_limits",
            "violation_frames": violation_frames,
            "violation_ratio": violation_ratio,
            "checked_indices": checked_indices,
            "violation_by_joint": violation_by_joint,
        }

    raise ValueError(f"Invalid ik_singularity.mode: {mode}")


def compute_kinematic_features(
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    fps = infer_fps(metadata, cfg)
    dt = 1.0 / fps if fps > 0.0 else 0.0
    _, gv = pick_array(arrays, "global_velocity")
    _, ga = pick_array(arrays, "global_angular_velocity")
    _, gt = pick_array(arrays, "global_translation")

    if gv is None and gt is not None:
        gv = finite_difference_time(gt, dt)
    if ga is None:
        _, rot = pick_array(arrays, "global_rotation_quat")
        if rot is not None:
            rot_norm = quat_normalize_xyzw(quat_hemisphere_align_xyzw(rot))
            ga = angular_velocity_from_quat_xyzw(
                rot_norm,
                finite_difference_time(rot_norm, dt),
            )

    if gv is not None and gv.ndim >= 3 and gv.shape[1] > 0:
        root_vel = gv[:, 0, :]
        speed = np.linalg.norm(root_vel, axis=1)
    else:
        speed = np.array([], dtype=float)

    if ga is not None and ga.ndim >= 3 and ga.shape[1] > 0:
        root_w = ga[:, 0, :]
        wnorm = np.linalg.norm(root_w, axis=1)
    else:
        wnorm = np.array([], dtype=float)

    if gt is not None and gt.ndim >= 3 and gt.shape[1] > 0:
        root_pos_z = gt[:, 0, 2]
        z_rel = np.abs(root_pos_z - float(root_pos_z[0]))
    else:
        z_rel = np.array([], dtype=float)

    if gv is not None and gv.ndim >= 3 and gv.shape[0] >= 3 and dt > 0.0:
        acc = np.diff(gv, axis=0) / dt
        jerk = np.diff(acc, axis=0) / dt
        jerk_norm = np.linalg.norm(jerk, axis=2)
    else:
        jerk_norm = np.array([], dtype=float)

    return {
        "kinematic_features": {
            "root_linear_speed": summary(speed),
            "root_angular_speed": summary(wnorm),
            "root_delta_z": summary(z_rel),
            "jerk": summary(jerk_norm),
        }
    }


def check_kinematic_thresholds(
    features: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> Tuple[bool, List[str]]:
    kin_cfg = cfg.get("kinematic_filter", {})
    if not bool(kin_cfg.get("enabled", True)):
        return False, []
    thresholds = kin_cfg.get("thresholds", {}) or {}
    hits: List[str] = []
    evaluated: List[bool] = []
    for path, spec in thresholds.items():
        value = deep_get(features, str(path))
        if value is None:
            continue
        op = str(spec.get("op", ">"))
        threshold = float(spec["value"])
        hit = eval_rule(value, op, threshold)
        evaluated.append(hit)
        if hit:
            hits.append(f"{path}{op}{threshold:g} actual={value:.6g}")
    if not evaluated:
        return False, []
    across = str(kin_cfg.get("across", "union"))
    if across == "union":
        return any(evaluated), hits
    if across == "intersection":
        return all(evaluated), hits
    raise ValueError(f"Invalid kinematic_filter.across: {across}")


def update_metadata(
    metadata: Mapping[str, Any],
    result: EvaluationResult,
    cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    out = dict(metadata)
    if bool(cfg.get("output", {}).get("write_processing_metadata", True)):
        out["my_utils_filter"] = {
            "accepted": result.accepted,
            "reasons": result.reasons,
            "repaired_segments": result.repaired_segments,
            "repaired_frames": result.repaired_frames,
            "butterworth_applied": result.butterworth_applied,
        }
    return out


def evaluate_motion(
    motion_key: str,
    source: str,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    dof_names: Sequence[str],
    cfg: Mapping[str, Any],
    extra_keywords: Sequence[str],
) -> Tuple[EvaluationResult, Dict[str, np.ndarray], Dict[str, Any]]:
    result = EvaluationResult(motion_key=motion_key, source=source, accepted=True)
    candidates = motion_name_candidates(motion_key, metadata, source)
    hit_keyword = keyword_hit(candidates, cfg.get("keyword_filter", {}), extra_keywords)
    if hit_keyword is not None:
        result.accepted = False
        result.keyword = hit_keyword
        result.reasons.append(f"keyword:{hit_keyword}")
        return result, copy_arrays(arrays), dict(metadata)

    if has_nonfinite(arrays):
        result.accepted = False
        result.reasons.append("nonfinite_values")
        return result, copy_arrays(arrays), dict(metadata)

    too_short, length_info = check_length_filter(arrays, metadata, cfg)
    if length_info:
        result.metrics["length_filter"] = length_info
    if too_short:
        result.accepted = False
        result.reasons.append(
            f"too_short:length={length_info['num_frames']}<min={length_info['min_frames']}"
        )
        return result, copy_arrays(arrays), dict(metadata)

    singular, singular_info = check_ik_singularity(arrays, dof_names, cfg)
    if singular:
        result.accepted = False
        reason = singular_info.get("reason", "ik_singularity")
        result.reasons.append(str(reason))
        result.metrics["ik_singularity"] = singular_info
        return result, copy_arrays(arrays), dict(metadata)
    if singular_info:
        result.metrics["ik_singularity"] = singular_info

    processed = copy_arrays(arrays)
    if bool(cfg.get("glitch", {}).get("enabled", True)):
        runs_before, jump_stats_before = detect_big_jump_runs(processed, cfg)
        result.metrics["jump_before"] = jump_stats_before
        processed, repaired_segments, repaired_frames = repair_short_glitches(
            processed, runs_before, cfg
        )
        result.repaired_segments = repaired_segments
        result.repaired_frames = repaired_frames

    try:
        processed, butter_applied = apply_butterworth(processed, metadata, cfg)
    except Exception as exc:
        result.accepted = False
        result.reasons.append(f"butterworth_failed:{exc}")
        return result, copy_arrays(arrays), dict(metadata)
    result.butterworth_applied = butter_applied

    if bool(cfg.get("glitch", {}).get("enabled", True)) and bool(
        cfg.get("glitch", {}).get("reject_after_repair", True)
    ):
        runs_after, jump_stats_after = detect_big_jump_runs(processed, cfg)
        result.metrics["jump_after"] = jump_stats_after
        if runs_after:
            result.accepted = False
            longest = max(end - start + 1 for start, end in runs_after)
            result.reasons.append(
                f"jitter_after_repair:runs={len(runs_after)},longest={longest}"
            )
            return result, processed, update_metadata(metadata, result, cfg)

    features = compute_kinematic_features(processed, metadata, cfg)
    result.metrics.update(features)
    kin_hit, kin_reasons = check_kinematic_thresholds(features, cfg)
    if kin_hit:
        result.accepted = False
        result.reasons.extend([f"kinematic:{r}" for r in kin_reasons])
        return result, processed, update_metadata(metadata, result, cfg)

    result.accepted = True
    return result, processed, update_metadata(metadata, result, cfg)


def discover_npz_source(input_root: Path) -> Tuple[Path, bool]:
    clips_dir = input_root / "clips"
    if clips_dir.is_dir():
        return clips_dir, True
    return input_root, False


def load_npz_clip(path: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    with np.load(path, allow_pickle=True) as data:
        arrays = {k: np.array(data[k], copy=True) for k in data.files if k != "metadata"}
        metadata = parse_metadata(data["metadata"] if "metadata" in data else None)
    return arrays, metadata


def save_npz_clip(path: Path, arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in arrays.items() if k != "metadata"}
    np.savez_compressed(path, metadata=json.dumps(dict(metadata)), **payload)


def process_npz_dataset(
    input_root: Path,
    output_root: Path,
    cfg: Mapping[str, Any],
    dof_names: Sequence[str],
    invert: bool,
    extra_keywords: Sequence[str],
    limit: Optional[int],
) -> List[EvaluationResult]:
    src_dir, had_clips_dir = discover_npz_source(input_root)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"NPZ source directory not found: {src_dir}")
    dst_dir = output_root / "clips" if had_clips_dir else output_root
    files = sorted(p for p in src_dir.rglob("*.npz") if p.is_file())
    if limit is not None:
        files = files[: max(0, int(limit))]
    print(f"[NPZ] source={rel_display(src_dir)} files={len(files)}")

    results: List[EvaluationResult] = []
    for idx, path in enumerate(files, start=1):
        arrays, metadata = load_npz_clip(path)
        motion_key = motion_key_from_metadata(metadata, path.stem)
        rel = path.relative_to(src_dir)
        result, processed, out_meta = evaluate_motion(
            motion_key=motion_key,
            source=str(rel),
            arrays=arrays,
            metadata=metadata,
            dof_names=dof_names,
            cfg=cfg,
            extra_keywords=extra_keywords,
        )
        selected = (not result.accepted) if invert else result.accepted
        result.selected = selected
        results.append(result)
        if selected:
            out_path = dst_dir / rel
            if invert:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, out_path)
            else:
                save_npz_clip(out_path, processed, out_meta)
        if idx % 200 == 0 or idx == len(files):
            print(f"[NPZ] processed {idx}/{len(files)}")
    return results


def is_hdf5_root(path: Path) -> bool:
    return (path / "manifest.json").is_file()


def discover_hdf5_roots(input_root: Path) -> List[Path]:
    if is_hdf5_root(input_root):
        return [input_root]
    roots = sorted(p.parent for p in input_root.rglob("manifest.json") if p.is_file())
    return roots


def hdf5_output_root_for(input_root: Path, dataset_root: Path, output_root: Path) -> Path:
    if is_hdf5_root(input_root):
        return output_root
    rel = dataset_root.relative_to(input_root)
    return output_root / rel


def source_h5_path(dataset_root: Path, manifest: Mapping[str, Any], shard_idx: int) -> Path:
    shard_file = str(manifest["hdf5_shards"][shard_idx]["file"])
    return (dataset_root / shard_file).resolve()


def load_hdf5_clip_arrays(
    h5_cache: Dict[int, Any],
    dataset_root: Path,
    manifest: Mapping[str, Any],
    clip_meta: Mapping[str, Any],
) -> Dict[str, np.ndarray]:
    shard_idx = int(clip_meta["shard"])
    if shard_idx not in h5_cache:
        h5_cache[shard_idx] = h5py.File(source_h5_path(dataset_root, manifest, shard_idx), "r")
    h5 = h5_cache[shard_idx]
    start = int(clip_meta["start"])
    length = int(clip_meta["length"])
    arrays: Dict[str, np.ndarray] = {}
    for key in h5.keys():
        if key == "clips":
            continue
        arrays[key] = np.array(h5[key][start : start + length], copy=True)
    return arrays


class Hdf5ShardWriter:
    def __init__(
        self,
        path: Path,
        source_h5: Any,
        compression_fallback: str,
    ) -> None:
        if h5py is None:
            raise RuntimeError("h5py is required for HDF5 mode")
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.h5 = h5py.File(path, "w")
        self.datasets: Dict[str, Any] = {}
        self.starts: List[int] = []
        self.lengths: List[int] = []
        self.motion_ids: List[int] = []
        self.metadata_json: List[str] = []
        self.cursor = 0

        for key in source_h5.keys():
            if key == "clips":
                continue
            src = source_h5[key]
            tail = tuple(src.shape[1:])
            chunks = src.chunks
            if chunks is None:
                chunk_t = min(max(1, int(src.shape[0]) if src.shape[0] else 1), 1024)
                chunks = (chunk_t, *tail)
            compression = src.compression or (
                None if compression_fallback == "none" else compression_fallback
            )
            self.datasets[key] = self.h5.create_dataset(
                key,
                shape=(0, *tail),
                maxshape=(None, *tail),
                chunks=chunks,
                compression=compression,
                compression_opts=src.compression_opts,
                shuffle=bool(src.shuffle),
                dtype=src.dtype,
            )

    def append(
        self,
        motion_id: int,
        arrays: Mapping[str, np.ndarray],
        metadata: Mapping[str, Any],
    ) -> Tuple[int, int]:
        if not arrays:
            raise ValueError("Cannot append empty HDF5 clip arrays")
        length = int(next(iter(arrays.values())).shape[0])
        start = self.cursor
        end = start + length
        for key, ds in self.datasets.items():
            ds.resize((end, *ds.shape[1:]))
            if key not in arrays:
                ds[start:end, ...] = 0
            else:
                ds[start:end, ...] = arrays[key]
        self.starts.append(start)
        self.lengths.append(length)
        self.motion_ids.append(motion_id)
        self.metadata_json.append(json.dumps(dict(metadata)))
        self.cursor = end
        return start, length

    def finalize(self) -> Dict[str, Any]:
        group = self.h5.create_group("clips")
        group.create_dataset("start", data=np.asarray(self.starts, dtype=np.int64))
        group.create_dataset("length", data=np.asarray(self.lengths, dtype=np.int64))
        group.create_dataset(
            "motion_key_id",
            data=np.asarray(self.motion_ids, dtype=np.int64),
        )
        vlen_str = h5py.string_dtype(encoding="utf-8")
        group.create_dataset(
            "metadata_json",
            data=np.asarray(self.metadata_json, dtype=vlen_str),
        )
        self.h5.flush()
        self.h5.close()
        return {
            "file": str(self.path),
            "num_clips": len(self.starts),
            "num_frames": int(self.cursor),
        }


def process_one_hdf5_root(
    dataset_root: Path,
    output_root: Path,
    cfg: Mapping[str, Any],
    dof_names_default: Sequence[str],
    invert: bool,
    extra_keywords: Sequence[str],
    limit: Optional[int],
) -> List[EvaluationResult]:
    if h5py is None:
        raise RuntimeError("h5py is required for HDF5 mode")
    manifest_path = dataset_root / "manifest.json"
    manifest = json.load(manifest_path.open("r", encoding="utf-8"))
    dof_names = list(manifest.get("dof_names") or dof_names_default)
    clip_items = list(manifest.get("clips", {}).items())
    if limit is not None:
        clip_items = clip_items[: max(0, int(limit))]
    print(f"[HDF5] source={rel_display(dataset_root)} clips={len(clip_items)}")

    output_root.mkdir(parents=True, exist_ok=True)
    shards_out_dir = output_root / "shards"
    shards_out_dir.mkdir(parents=True, exist_ok=True)

    clips_by_shard: Dict[int, List[Tuple[str, Mapping[str, Any]]]] = defaultdict(list)
    for key, meta in clip_items:
        clips_by_shard[int(meta["shard"])].append((key, meta))

    h5_cache: Dict[int, Any] = {}
    writers: Dict[int, Hdf5ShardWriter] = {}
    out_shards: List[Dict[str, Any]] = []
    out_clips: Dict[str, Dict[str, Any]] = {}
    out_motion_keys: List[str] = []
    results: List[EvaluationResult] = []
    compression_fallback = str(cfg.get("output", {}).get("compression", "lzf"))
    shard_name_template = str(
        cfg.get("output", {}).get("shard_name_template", "holomotion_{index:03d}.h5")
    )

    try:
        for shard_idx in range(len(manifest.get("hdf5_shards", []))):
            src_h5_path = source_h5_path(dataset_root, manifest, shard_idx)
            with h5py.File(src_h5_path, "r") as src_h5_for_spec:
                out_name = shard_name_template.format(index=shard_idx)
                writer = Hdf5ShardWriter(
                    shards_out_dir / out_name,
                    src_h5_for_spec,
                    compression_fallback=compression_fallback,
                )
            writers[shard_idx] = writer

            for local_idx, (motion_key, clip_meta) in enumerate(
                clips_by_shard.get(shard_idx, [])
            ):
                arrays = load_hdf5_clip_arrays(h5_cache, dataset_root, manifest, clip_meta)
                metadata = dict(clip_meta.get("metadata", {}))
                if "motion_key" not in metadata:
                    metadata["motion_key"] = motion_key
                result, processed, out_meta = evaluate_motion(
                    motion_key=motion_key,
                    source=motion_key,
                    arrays=arrays,
                    metadata=metadata,
                    dof_names=dof_names,
                    cfg=cfg,
                    extra_keywords=extra_keywords,
                )
                selected = (not result.accepted) if invert else result.accepted
                result.selected = selected
                results.append(result)
                if selected:
                    arrays_to_write = arrays if invert else processed
                    meta_to_write = metadata if invert else out_meta
                    motion_id = len(out_motion_keys)
                    start, length = writer.append(motion_id, arrays_to_write, meta_to_write)
                    out_motion_keys.append(motion_key)
                    out_clips[motion_key] = {
                        "motion_key": motion_key,
                        "shard": shard_idx,
                        "clip_idx": len(writer.starts) - 1,
                        "start": int(start),
                        "length": int(length),
                        "available_arrays": list(arrays_to_write.keys()),
                        "metadata": meta_to_write,
                    }
                processed_count = sum(len(v) for v in clips_by_shard.values())
                done = len(results)
                if done % 200 == 0 or done == processed_count:
                    print(f"[HDF5] processed {done}/{processed_count}")

            summary_info = writer.finalize()
            out_shards.append(
                {
                    "file": str(Path("shards") / writer.path.name),
                    "num_clips": int(summary_info["num_clips"]),
                    "num_frames": int(summary_info["num_frames"]),
                }
            )
    finally:
        for h5 in h5_cache.values():
            h5.close()

    out_manifest = dict(manifest)
    out_manifest["root"] = str(output_root)
    out_manifest["hdf5_shards"] = out_shards
    out_manifest["clips"] = out_clips
    out_manifest["motion_keys"] = out_motion_keys
    with (output_root / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(out_manifest, f, indent=2)
    return results


def process_hdf5_dataset(
    input_root: Path,
    output_root: Path,
    cfg: Mapping[str, Any],
    dof_names: Sequence[str],
    invert: bool,
    extra_keywords: Sequence[str],
    limit: Optional[int],
) -> List[EvaluationResult]:
    roots = discover_hdf5_roots(input_root)
    if not roots:
        raise FileNotFoundError(f"No manifest.json found under {input_root}")
    all_results: List[EvaluationResult] = []
    for root in roots:
        out_root = hdf5_output_root_for(input_root, root, output_root)
        all_results.extend(
            process_one_hdf5_root(
                root,
                out_root,
                cfg,
                dof_names_default=dof_names,
                invert=invert,
                extra_keywords=extra_keywords,
                limit=limit,
            )
        )
    return all_results


def detect_mode(input_root: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    if discover_hdf5_roots(input_root):
        return "hdf5"
    return "npz"


def write_report(
    output_root: Path,
    results: Sequence[EvaluationResult],
    cfg: Mapping[str, Any],
    input_root: Path,
    mode: str,
    invert: bool,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    accepted = [r for r in results if r.accepted]
    rejected = [r for r in results if not r.accepted]
    selected = [r for r in results if r.selected]
    reasons = Counter()
    for result in rejected:
        if not result.reasons:
            reasons["unknown"] += 1
        for reason in result.reasons:
            reasons[reason.split(":", 1)[0]] += 1

    report = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "mode": mode,
        "invert": invert,
        "counts": {
            "total": len(results),
            "accepted": len(accepted),
            "rejected": len(rejected),
            "selected_written": len(selected),
        },
        "reason_counts": dict(sorted(reasons.items())),
        "items": [
            {
                "motion_key": r.motion_key,
                "source": r.source,
                "accepted": r.accepted,
                "selected": r.selected,
                "reasons": r.reasons,
                "keyword": r.keyword,
                "repaired_segments": r.repaired_segments,
                "repaired_frames": r.repaired_frames,
                "butterworth_applied": r.butterworth_applied,
                "metrics": r.metrics,
            }
            for r in results
        ],
    }
    report_name = str(cfg.get("output", {}).get("report_name", "filter_report.json"))
    with (output_root / report_name).open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    accepted_name = str(cfg.get("output", {}).get("accepted_list_name", "accepted.txt"))
    rejected_name = str(cfg.get("output", {}).get("rejected_list_name", "rejected.txt"))
    with (output_root / accepted_name).open("w", encoding="utf-8") as f:
        for r in accepted:
            f.write(r.motion_key + "\n")
    with (output_root / rejected_name).open("w", encoding="utf-8") as f:
        for r in rejected:
            f.write(r.motion_key + "\n")
    with (output_root / "config_used.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False, default_flow_style=False)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Filter HoloMotion NPZ clips or packed HDF5 datasets."
    )
    parser.add_argument("--input", "--src", "--src_dir", dest="input", required=True)
    parser.add_argument("--output", "--out", "--out_root", dest="output", required=True)
    parser.add_argument(
        "--mode",
        choices=("auto", "npz", "hdf5"),
        default=None,
        help="Input mode. Default is read from config, usually auto.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="YAML config path.",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Write rejected clips instead of accepted clips.",
    )
    parser.add_argument(
        "--enable-butterworth-filter",
        action="store_true",
        help="Enable Butterworth low-pass smoothing.",
    )
    parser.add_argument(
        "--disable-butterworth-filter",
        action="store_true",
        help="Disable Butterworth low-pass smoothing.",
    )
    parser.add_argument("--butter-cutoff-hz", type=float)
    parser.add_argument("--butter-order", type=int)
    parser.add_argument("--dof-jump-threshold-deg", type=float)
    parser.add_argument("--body-jump-threshold-m", type=float)
    parser.add_argument("--max-glitch-frames", type=int)
    parser.add_argument("--min-frames", type=int)
    parser.add_argument("--disable-length-filter", action="store_true")
    parser.add_argument("--enable-length-filter", action="store_true")
    parser.add_argument("--root-linear-speed-max", type=float)
    parser.add_argument("--root-angular-speed-max", type=float)
    parser.add_argument("--root-delta-z-max", type=float)
    parser.add_argument("--jerk-max", type=float)
    parser.add_argument("--robot-config", type=str)
    parser.add_argument(
        "--keyword",
        action="append",
        default=[],
        help="Extra keyword to reject. Can be passed multiple times.",
    )
    parser.add_argument("--disable-keyword-filter", action="store_true")
    parser.add_argument("--disable-ik-singularity", action="store_true")
    parser.add_argument(
        "--ik-mode",
        choices=("stuck_at_limit", "range_limits", "legacy_range_limits"),
        help="IK singularity check mode. Default comes from config.",
    )
    parser.add_argument(
        "--ik-profile",
        choices=("loose", "strict"),
        help="IK profile. loose avoids rejecting short fallback-like glitches; strict keeps the previous sensitive behavior.",
    )
    parser.add_argument("--ik-stuck-frame-threshold", type=int)
    parser.add_argument("--ik-min-simultaneous-stuck-joints", type=int)
    parser.add_argument("--ik-single-joint-stuck-frame-threshold", type=int)
    parser.add_argument("--ik-single-joint-min-ratio", type=float)
    parser.add_argument("--ik-limit-tolerance-rad", type=float)
    parser.add_argument("--ik-limit-tolerance-deg", type=float)
    parser.add_argument("--ik-global-min-simultaneous-stuck-joints", type=int)
    parser.add_argument("--ik-global-stuck-frame-threshold", type=int)
    parser.add_argument("--enable-ik-fallback-pose", action="store_true")
    parser.add_argument("--disable-ik-fallback-pose", action="store_true")
    parser.add_argument("--ik-fallback-pose-tolerance-rad", type=float)
    parser.add_argument("--ik-fallback-pose-stuck-frame-threshold", type=int)
    parser.add_argument("--ik-fallback-pose-min-simultaneous-joints", type=int)
    parser.add_argument("--ik-max-violation-frames", type=int)
    parser.add_argument("--ik-max-violation-ratio", type=float)
    parser.add_argument("--enable-kinematic-filter", action="store_true")
    parser.add_argument("--disable-kinematic-filter", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N clips. Useful for smoke tests.",
    )
    return parser


def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> None:
    if args.mode is not None:
        set_nested(cfg, "input.mode", args.mode)
    if args.robot_config:
        set_nested(cfg, "motion.robot_config", args.robot_config)
    if args.enable_butterworth_filter:
        set_nested(cfg, "butterworth_filter.enabled", True)
    if args.disable_butterworth_filter:
        set_nested(cfg, "butterworth_filter.enabled", False)
    if args.butter_cutoff_hz is not None:
        set_nested(cfg, "butterworth_filter.cutoff_hz", args.butter_cutoff_hz)
    if args.butter_order is not None:
        set_nested(cfg, "butterworth_filter.order", args.butter_order)
    if args.dof_jump_threshold_deg is not None:
        set_nested(cfg, "glitch.dof_jump_threshold_deg", args.dof_jump_threshold_deg)
    if args.body_jump_threshold_m is not None:
        set_nested(cfg, "glitch.body_jump_threshold_m", args.body_jump_threshold_m)
    if args.max_glitch_frames is not None:
        set_nested(cfg, "glitch.max_repair_span_frames", args.max_glitch_frames)
    if args.min_frames is not None:
        set_nested(cfg, "length_filter.min_frames", args.min_frames)
    if args.disable_length_filter:
        set_nested(cfg, "length_filter.enabled", False)
    if args.enable_length_filter:
        set_nested(cfg, "length_filter.enabled", True)
    if args.root_linear_speed_max is not None:
        set_threshold_value(
            cfg,
            "kinematic_features.root_linear_speed.max",
            args.root_linear_speed_max,
        )
    if args.root_angular_speed_max is not None:
        set_threshold_value(
            cfg,
            "kinematic_features.root_angular_speed.max",
            args.root_angular_speed_max,
        )
    if args.root_delta_z_max is not None:
        set_threshold_value(
            cfg,
            "kinematic_features.root_delta_z.max",
            args.root_delta_z_max,
        )
    if args.jerk_max is not None:
        set_threshold_value(
            cfg,
            "kinematic_features.jerk.max",
            args.jerk_max,
        )
    if args.disable_keyword_filter:
        set_nested(cfg, "keyword_filter.enabled", False)
    if args.disable_ik_singularity:
        set_nested(cfg, "ik_singularity.enabled", False)
    if args.ik_mode is not None:
        set_nested(cfg, "ik_singularity.mode", args.ik_mode)
    if args.ik_profile is not None:
        set_nested(cfg, "ik_singularity.profile", args.ik_profile)
    if args.ik_stuck_frame_threshold is not None:
        set_nested(
            cfg,
            "ik_singularity.stuck_frame_threshold",
            args.ik_stuck_frame_threshold,
        )
    if args.ik_min_simultaneous_stuck_joints is not None:
        set_nested(
            cfg,
            "ik_singularity.min_simultaneous_stuck_joints",
            args.ik_min_simultaneous_stuck_joints,
        )
    if args.ik_single_joint_stuck_frame_threshold is not None:
        set_nested(
            cfg,
            "ik_singularity.single_joint_stuck_frame_threshold",
            args.ik_single_joint_stuck_frame_threshold,
        )
    if args.ik_single_joint_min_ratio is not None:
        set_nested(
            cfg,
            "ik_singularity.single_joint_min_ratio",
            args.ik_single_joint_min_ratio,
        )
    if args.ik_limit_tolerance_rad is not None:
        set_nested(cfg, "ik_singularity.tolerance_rad", args.ik_limit_tolerance_rad)
    if args.ik_limit_tolerance_deg is not None:
        set_nested(
            cfg,
            "ik_singularity.tolerance_rad",
            math.radians(args.ik_limit_tolerance_deg),
        )
    if args.ik_global_min_simultaneous_stuck_joints is not None:
        set_nested(
            cfg,
            "ik_singularity.global_min_simultaneous_stuck_joints",
            args.ik_global_min_simultaneous_stuck_joints,
        )
    if args.ik_global_stuck_frame_threshold is not None:
        set_nested(
            cfg,
            "ik_singularity.global_stuck_frame_threshold",
            args.ik_global_stuck_frame_threshold,
        )
    if args.enable_ik_fallback_pose:
        set_nested(cfg, "ik_singularity.fallback_pose.enabled", True)
    if args.disable_ik_fallback_pose:
        set_nested(cfg, "ik_singularity.fallback_pose.enabled", False)
    if args.ik_fallback_pose_tolerance_rad is not None:
        set_nested(
            cfg,
            "ik_singularity.fallback_pose.tolerance_rad",
            args.ik_fallback_pose_tolerance_rad,
        )
    if args.ik_fallback_pose_stuck_frame_threshold is not None:
        set_nested(
            cfg,
            "ik_singularity.fallback_pose.stuck_frame_threshold",
            args.ik_fallback_pose_stuck_frame_threshold,
        )
    if args.ik_fallback_pose_min_simultaneous_joints is not None:
        set_nested(
            cfg,
            "ik_singularity.fallback_pose.min_simultaneous_joints",
            args.ik_fallback_pose_min_simultaneous_joints,
        )
    if args.ik_max_violation_frames is not None:
        set_nested(
            cfg,
            "ik_singularity.max_violation_frames",
            args.ik_max_violation_frames,
        )
    if args.ik_max_violation_ratio is not None:
        set_nested(
            cfg,
            "ik_singularity.max_violation_ratio",
            args.ik_max_violation_ratio,
        )
    if args.enable_kinematic_filter:
        set_nested(cfg, "kinematic_filter.enabled", True)
    if args.disable_kinematic_filter:
        set_nested(cfg, "kinematic_filter.enabled", False)


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = load_yaml(resolve_path(args.config))
    apply_cli_overrides(cfg, args)

    input_root = resolve_path(args.input)
    output_root = resolve_path(args.output)
    if output_root == input_root:
        raise ValueError("Output directory must be different from input directory")

    robot_config = cfg.get("motion", {}).get("robot_config")
    dof_names = load_robot_dof_names(robot_config)
    mode = detect_mode(input_root, str(cfg.get("input", {}).get("mode", "auto")))

    print("=" * 80)
    print("HoloMotion Dataset Filter")
    print(f"  input:  {input_root}")
    print(f"  output: {output_root}")
    print(f"  mode:   {mode}")
    print(f"  invert: {args.invert}")
    print(f"  robot_config: {robot_config}")
    print(f"  dof_names loaded: {len(dof_names)}")
    print("=" * 80)

    if mode == "npz":
        results = process_npz_dataset(
            input_root=input_root,
            output_root=output_root,
            cfg=cfg,
            dof_names=dof_names,
            invert=args.invert,
            extra_keywords=args.keyword,
            limit=args.limit,
        )
    elif mode == "hdf5":
        results = process_hdf5_dataset(
            input_root=input_root,
            output_root=output_root,
            cfg=cfg,
            dof_names=dof_names,
            invert=args.invert,
            extra_keywords=args.keyword,
            limit=args.limit,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    write_report(output_root, results, cfg, input_root, mode, args.invert)
    accepted = sum(1 for r in results if r.accepted)
    rejected = len(results) - accepted
    selected = sum(1 for r in results if r.selected)
    reason_counts = Counter()
    for r in results:
        for reason in r.reasons:
            reason_counts[reason.split(":", 1)[0]] += 1
    print("=" * 80)
    print(
        f"Done. total={len(results)} accepted={accepted} "
        f"rejected={rejected} written={selected}"
    )
    if reason_counts:
        print("Reject reason groups:")
        for reason, count in reason_counts.most_common():
            print(f"  {reason}: {count}")
    print(f"Report: {output_root / cfg.get('output', {}).get('report_name', 'filter_report.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
