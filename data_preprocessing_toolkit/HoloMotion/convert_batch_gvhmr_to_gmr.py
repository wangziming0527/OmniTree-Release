import torch
import numpy as np
from scipy.spatial.transform import Rotation as sRot
import argparse
import os
from pathlib import Path

# Import tqdm if available
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterator, desc=""):
        print(f"Processing: {desc}")
        return iterator

def convert_one_file_debug(pt_path, output_npz_path):
    """
    Convert a GVHMR .pt output into a GMR-compatible SMPL-X .npz file:
    1. Keep betas as 10-D (avoid 16-D padding).
    2. Rotate root orientation and translation into GMR coordinates.
    """
    filename = pt_path.name
    
    # 1. Load GVHMR results
    try:
        data = torch.load(pt_path, map_location='cpu')
    except Exception as e:
        print(f"[{filename}] [Error] Failed to load: {e}")
        return False

    if "smpl_params_global" not in data:
        return False
        
    pred = data["smpl_params_global"]

    # 2. Extract raw SMPL parameters
    trans = pred['transl'].detach().cpu()
    orig_root_orient = pred['global_orient'].detach().cpu().numpy()
    orig_body_pose = pred['body_pose'].detach().cpu().numpy()
    
    # --- Handle betas (keep 10-D) ---
    if pred['betas'].dim() == 2:
        betas = pred['betas'][0].detach().cpu().numpy()
    else:
        betas = pred['betas'].detach().cpu().numpy()
    
    # [CRITICAL FIX] Do not pad to 16-D; keep 10-D.
    # The GMR loader appends 10-D expression parameters automatically (10 + 10 = 20).
    if betas.shape[0] > 10:
        # Truncate to 10-D if the input has more shape coefficients
        betas = betas[:10]
    
    # 3. Coordinate frame transformation (GVHMR -> GMR)
    # Euler rotation: x +90 deg, z +180 deg
    transform = sRot.from_euler('xyz', np.array([np.pi / 2, 0, np.pi]), degrees=False)
    transform_mat = torch.tensor(transform.as_matrix().T, dtype=torch.float32)

    # 3.1 Rotate root orientation
    r_orig = sRot.from_rotvec(orig_root_orient)
    r_new = transform * r_orig
    new_root_orient = r_new.as_rotvec().astype(np.float32)

    # 3.2 Rotate root translation
    new_trans = (trans @ transform_mat).numpy().astype(np.float32)

    # 4. Extract body pose
    # Take the first 21 body joints (63-D)
    new_pose_body = orig_body_pose[:, :63].astype(np.float32)
    
    # 5. Save converted dictionary
    final_dict = {
        'betas': betas,                 # (10,)
        'trans': new_trans,             # (N, 3)
        'root_orient': new_root_orient, # (N, 3)
        'pose_body': new_pose_body,     # (N, 63)
        'gender': np.array('neutral'),
        'mocap_frame_rate': 30.0
    }

    # Ensure the output directory exists
    output_npz_path.parent.mkdir(parents=True, exist_ok=True)
    
    np.savez(str(output_npz_path), **final_dict)

    return True

def batch_convert(input_dir, output_dir):
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return

    all_pt_files = list(input_path.rglob("*.pt"))
    
    if not all_pt_files:
        print("No .pt files found.")
        return

    print(f"Found {len(all_pt_files)} files.")
    print("Converting to FIXED SMPL-X format (Betas=10, No Poses)...")
    
    success_count = 0
    fail_count = 0

    pbar = tqdm(all_pt_files, desc="Converting")
    
    first_file_checked = False

    for pt_file in pbar:
        rel_path = pt_file.relative_to(input_path)
        target_npz = output_path / rel_path.with_suffix('.npz')
        
        if convert_one_file_debug(pt_file, target_npz):
            success_count += 1
            
            # [Self-Check] Reload and verify shapes on the first converted file
            if not first_file_checked:
                try:
                    chk = np.load(target_npz, allow_pickle=True)
                    print("\n" + "="*40)
                    print(f"[SELF-CHECK] Inspecting first output: {target_npz.name}")
                    print(f"  - betas shape: {chk['betas'].shape} (Should be (10,))")
                    print(f"  - pose_body shape: {chk['pose_body'].shape} (Should be (N, 63))")
                    print(f"  - 'poses' key exists?: {'poses' in chk}")
                    print("="*40 + "\n")
                    first_file_checked = True
                except:
                    pass
        else:
            fail_count += 1

    print("\n" + "="*40)
    print(f"Conversion Summary")
    print(f"Success: {success_count}")
    print(f"Failed: {fail_count}")
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Convert GVHMR .pt to GMR-ready Clean SMPL-X .npz")
    parser.add_argument("--input_dir", "-i", required=True, help="Root folder with GVHMR .pt files")
    parser.add_argument("--output_dir", "-o", required=True, help="Target folder for SMPL-X .npz files")
    
    args = parser.parse_args()
    
    batch_convert(args.input_dir, args.output_dir)