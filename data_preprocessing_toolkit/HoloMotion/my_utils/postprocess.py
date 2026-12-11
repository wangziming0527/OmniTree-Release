import numpy as np
import json
from scipy.signal import find_peaks, savgol_filter
import os
import argparse
from pathlib import Path
from tqdm import tqdm

class MotionPostProcessor:
    TRANSLATION_KEYS = ("ref_global_translation", "global_translation")
    VELOCITY_KEYS = {
        "ref_global_translation": "ref_global_velocity",
        "global_translation": "global_velocity",
    }

    def __init__(self, npz_path, vel_threshold=0.01, foot_thickness=0.04):
        """
        :param npz_path: Input .npz file path
        :param vel_threshold: Velocity threshold (m/s) for filtering minor ground jitter
        :param foot_thickness: Foot/collider thickness offset; lowest body height is lifted to this value
        """
        self.npz_path = npz_path
        self.data = dict(np.load(npz_path, allow_pickle=True))
        
        # Parse metadata
        if 'metadata' in self.data:
            meta_value = self.data['metadata']
            if isinstance(meta_value, np.ndarray) and meta_value.shape == ():
                meta_value = meta_value.item()
            self.meta = json.loads(str(meta_value))
        else:
            self.meta = {}
            
        self.fps = self.meta.get('motion_fps', 50.0)
        self.dt = 1.0 / self.fps
        self.vel_threshold = vel_threshold
        self.foot_thickness = float(foot_thickness)
        if self.foot_thickness < 0:
            raise ValueError("foot_thickness must be >= 0")
        
        # Extract global body translations (T, num_bodies, 3)
        self.translation_key = self._pick_translation_key()
        self.velocity_key = self.VELOCITY_KEYS.get(self.translation_key)
        self.global_translation = self.data[self.translation_key].copy()
        self.T = self.global_translation.shape[0]
        
        # Root body is index 0
        self.root_z = self.global_translation[:, 0, 2].copy()
        
        # Compute per-frame lowest z coordinate across all bodies for ground contact estimation
        self.min_z = np.min(self.global_translation[:, :, 2], axis=1)

    def _pick_translation_key(self):
        for key in self.TRANSLATION_KEYS:
            if key in self.data:
                return key
        raise KeyError(
            "Missing global translation key in NPZ; expected ref_global_translation or global_translation"
        )
        
    def auto_detect_jumps(self, prominence=0.15):
        """Automatically detect airborne jump intervals."""
        mask = np.zeros(self.T, dtype=int)
        peaks, _ = find_peaks(self.root_z, prominence=prominence)
        
        for peak in peaks:
            left_valleys, _ = find_peaks(-self.root_z[:peak])
            start_idx = left_valleys[-1] if len(left_valleys) > 0 else 0
            
            right_valleys, _ = find_peaks(-self.root_z[peak:])
            end_idx = peak + right_valleys[0] if len(right_valleys) > 0 else self.T - 1
            
            mask[start_idx:end_idx+1] = 1
            
        return mask

    def process(self, manual_mask=None, jump_txt_path=None, apply_sg_filter=True):
        """Run the ground-height post-processing pipeline."""
        
        # 1. Jump mask priority: TXT file > manual_mask array > auto detection
        if jump_txt_path is not None and os.path.exists(jump_txt_path):
            jump_mask = np.zeros(self.T, dtype=int)
            with open(jump_txt_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    # Ignore blank lines and comments starting with '#'
                    if not line or line.startswith('#'):
                        continue
                    
                    # Support comma- or whitespace-separated frame ranges
                    parts = line.replace(',', ' ').split()
                    if len(parts) >= 2:
                        start_idx = max(0, int(parts[0]))
                        end_idx = min(self.T - 1, int(parts[1]))
                        jump_mask[start_idx:end_idx+1] = 1
            tqdm.write(f"Applied manual jump intervals: {Path(jump_txt_path).name}")
            
        elif manual_mask is not None:
            if len(manual_mask) != self.T:
                raise ValueError(f"Mask length ({len(manual_mask)}) must match frame count ({self.T}).")
            jump_mask = np.array(manual_mask)
            
        else:
            jump_mask = self.auto_detect_jumps()

        # 2. Ground height smoothing
        ideal_ground_z = self.root_z - self.min_z + self.foot_thickness
        rebuild_root_z = np.zeros(self.T)
        
        raw_root_vel = np.zeros(self.T)
        raw_root_vel[1:] = (self.root_z[1:] - self.root_z[:-1]) / self.dt
        
        # 3. First pass: process ground-contact frames
        rebuild_root_z[0] = ideal_ground_z[0]
        for t in range(1, self.T):
            if jump_mask[t] == 0:
                if jump_mask[t-1] == 0 and abs(raw_root_vel[t]) < self.vel_threshold:
                    rebuild_root_z[t] = rebuild_root_z[t-1] 
                else:
                    rebuild_root_z[t] = ideal_ground_z[t]

        # 4. Second pass: interpolate offsets across airborne jump intervals
        is_jump = jump_mask == 1
        jump_indices = np.where(is_jump)[0]
        
        if len(jump_indices) > 0:
            jump_blocks = np.split(jump_indices, np.where(np.diff(jump_indices) != 1)[0] + 1)
            
            for block in jump_blocks:
                start_idx = block[0]
                end_idx = block[-1]
                
                z_ground_before = rebuild_root_z[start_idx - 1] if start_idx > 0 else ideal_ground_z[0]
                z_ground_after = ideal_ground_z[end_idx + 1] if end_idx < self.T - 1 else ideal_ground_z[-1]
                
                offset_start = z_ground_before - self.root_z[max(0, start_idx - 1)]
                offset_end = z_ground_after - self.root_z[min(self.T - 1, end_idx + 1)]
                
                num_frames = end_idx - start_idx + 1
                offset_trajectory = np.linspace(offset_start, offset_end, num_frames)
                
                rebuild_root_z[start_idx:end_idx+1] = self.root_z[start_idx:end_idx+1] + offset_trajectory

        # 5. Savitzky-Golay smoothing
        if apply_sg_filter:
            window_length = min(15, self.T)
            window_length = window_length if window_length % 2 != 0 else window_length - 1
            if window_length > 3:
                rebuild_root_z = savgol_filter(rebuild_root_z, window_length=window_length, polyorder=3)

        # ================== Anti-Penetration Safeguard ==================
        # Compute the lowest body point per frame under the smoothed root_z
        current_delta_z = rebuild_root_z - self.root_z
        current_min_z = self.min_z + current_delta_z
        
        # Find frames where any body drops below foot_thickness
        penetration_mask = current_min_z < self.foot_thickness
        if np.any(penetration_mask):
            # Lift penetrating frames back to foot_thickness
            rebuild_root_z[penetration_mask] += (
                self.foot_thickness - current_min_z[penetration_mask]
            )
        # ================================================================

        # 6. Apply final vertical offset to all rigid bodies
        final_delta_z = rebuild_root_z - self.root_z
        self.global_translation[:, :, 2] += final_delta_z[:, None]
        self.data[self.translation_key] = self.global_translation
        
        return jump_mask

    def save(self, out_path):
        """Save post-processed motion data."""
        if self.velocity_key in self.data:
            new_vel_z = np.zeros_like(self.global_translation[:, :, 2])
            if self.T >= 2:
                new_vel_z[1:] = (self.global_translation[1:, :, 2] - self.global_translation[:-1, :, 2]) / self.dt
                new_vel_z[0] = new_vel_z[1]
            self.data[self.velocity_key][:, :, 2] = new_vel_z

        np.savez_compressed(out_path, **self.data)

# ================= Batch Processing =================
def batch_process(input_dir, output_dir, vel_threshold=0.05, foot_thickness=0.04, jump_txt_path=None, apply_sg_filter=True):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists() or not input_path.is_dir():
        print(f"Error: Input path '{input_dir}' does not exist or is not a directory.")
        return
        
    npz_files = list(input_path.rglob("*.npz"))
    if not npz_files:
        print(f"No .npz files found in '{input_dir}'.")
        return
        
    print(f"Found {len(npz_files)} .npz files, starting batch processing...")
    
    success_count = 0
    for file_path in tqdm(npz_files, desc="Processing"):
        try:
            rel_path = file_path.relative_to(input_path)
            out_file = output_path / rel_path
            out_file.parent.mkdir(parents=True, exist_ok=True)
            
            processor = MotionPostProcessor(
                str(file_path),
                vel_threshold=vel_threshold,
                foot_thickness=foot_thickness,
            )
            processor.process(jump_txt_path=jump_txt_path, apply_sg_filter=apply_sg_filter)
            processor.save(str(out_file))
            
            success_count += 1
        except Exception as e:
            tqdm.write(f"Error processing {file_path.name}: {e}")
            
    print(f"\nBatch processing completed. Processed: {success_count}/{len(npz_files)}")
    print(f"Results saved to: {output_path.resolve()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch ground-height post-processing for motion NPZ files")
    
    parser.add_argument("--input_dir", type=str, required=True, 
                        help="Input directory containing raw .npz motion files")
    parser.add_argument("--output_dir", type=str, required=True, 
                        help="Output directory for post-processed .npz files")
    parser.add_argument("--vel_threshold", type=float, default=0.05, 
                        help="Velocity threshold for filtering ground jitter (default: 0.05 m/s)")
    parser.add_argument("--foot_thickness", type=float, default=0.04,
                        help="Foot/collider thickness offset in meters (default: 0.04 m)")
    parser.add_argument("--jump_txt", type=str, default=None, 
                        help="Optional TXT file specifying manual jump frame intervals; auto-detected if omitted")
    parser.add_argument("--disable_sg", action="store_true", 
                        help="Disable Savitzky-Golay smoothing")
    
    args = parser.parse_args()
    
    batch_process(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        vel_threshold=args.vel_threshold,
        foot_thickness=args.foot_thickness,
        jump_txt_path=args.jump_txt,
        apply_sg_filter=not args.disable_sg
    )
