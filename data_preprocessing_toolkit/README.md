# OmniTree Data Preprocessing Toolkit

This toolkit packages the end-to-end video-to-HDF5 motion preprocessing pipeline used in **OmniTree**, integrating **GVHMR**, **GMR**, and **HoloMotion** motion retargeting/filtering utilities into a self-contained workflow for the Unitree G1 (29-DOF) humanoid.

## Directory Structure

```text
data_preprocessing_toolkit/
  GVHMR/                         # Scene splitting, subject segment extraction, and GVHMR inference
  HoloMotion/
    assets/                      # Unitree G1 29-DOF robot models and meshes
    convert_batch_gvhmr_to_gmr.py
    holomotion/                  # Retargeting, post-processing, filtering, and HDF5 packing code/configs
    my_utils/                    # Ground-height post-processing and NPZ/HDF5 quality filtering
    thirdparties/GMR/            # GMR retargeting code and Unitree G1 assets
    thirdparties/SMPLSim/        # Forward kinematics dependency
  scripts/                       # Step-by-step entry shell scripts
```

## External Model Assets & Checkpoints

Due to licensing and file-size restrictions, pretrained checkpoints and SMPL/SMPL-X body models are not included in this repository. Please obtain them from the official GVHMR, GMR, and SMPL/SMPL-X sources and place (or symlink) them at:

- `GVHMR/inputs/checkpoints/` (containing `gvhmr`, `hmr2`, `vitpose`, `yolo`, `dpvo`, and `body_models/{smpl,smplx}`)
- `HoloMotion/thirdparties/GMR/assets/body_models/` (containing SMPL/SMPL-X body models required by GMR)

If you store these assets externally, create symlinks using:

```bash
cd data_preprocessing_toolkit

GVHMR_CHECKPOINTS_SRC=/path/to/GVHMR/inputs/checkpoints \
GMR_BODY_MODELS_SRC=/path/to/GMR/assets/body_models \
bash scripts/00_setup_asset_links.sh
```

## Environment Setup

Install the Python dependencies inside a CUDA-enabled conda environment (with `ffmpeg` available in `PATH`):

```bash
cd data_preprocessing_toolkit

pip install -r GVHMR/requirements.txt
pip install -e GVHMR
pip install -e HoloMotion/thirdparties/GMR
pip install -e HoloMotion/thirdparties/SMPLSim
```

All entry scripts under `scripts/` automatically configure `PYTHONPATH` to resolve local packages inside this toolkit. Run the integrity check before processing data:

```bash
cd data_preprocessing_toolkit
bash scripts/check_package.sh
```

## Pipeline Overview

```text
Raw Videos (*.mp4)
  -> scene_output/*.mp4               (01_split_scenes.sh)
  -> segment_output/*.mp4             (02_split_segments.sh)
  -> GVHMR hmr4d_results.pt           (03_gvhmr_single.sh / 04_gvhmr_folder.sh)
  -> GMR SMPL-X input *.npz           (05_gvhmr_to_gmr_npz.sh)
  -> GMR Unitree G1 *.pkl             (06_gmr_retarget_to_g1.sh)
  -> HoloMotion clips/*.npz           (07_g1_pkl_to_holomotion_npz.sh)
  -> postprocessed clips/*.npz        (08_postprocess_ground.sh)
  -> filtered clips/*.npz             (09_filter_npz.sh)
  -> HDF5 training database           (10_pack_hdf5.sh)
```

All commands below assume the working directory is `data_preprocessing_toolkit/`.

### 1. Scene Splitting

Split raw videos at shot/scene boundaries:

```bash
bash scripts/01_split_scenes.sh /path/to/raw_videos /path/to/scene_output
```

Defaults: `--vid_stride 2 --boundary_mode discard -w 8`. Override via environment variables:

```bash
VID_STRIDE=2 BOUNDARY_MODE=discard WORKERS=8 \
bash scripts/01_split_scenes.sh /path/to/raw_videos /path/to/scene_output
```

### 2. Subject Action Segmentation

Track the primary subject with YOLO and filter out tiny subjects, half-body crops, and broken tracks:

```bash
GPUS=0 bash scripts/02_split_segments.sh /path/to/scene_output /path/to/segment_output
```

### 3. GVHMR Motion Estimation

Single video:

```bash
bash scripts/03_gvhmr_single.sh /path/to/video.mp4 /path/to/gvhmr_out
```

Batch folder processing:

```bash
GPUS=0 bash scripts/04_gvhmr_folder.sh /path/to/segment_output /path/to/gvhmr_out
```

- Static camera (`--static_cam`) is enabled by default. For moving cameras, set `USE_DPVO=1`:
  ```bash
  USE_DPVO=1 bash scripts/04_gvhmr_folder.sh /path/to/segment_output /path/to/gvhmr_out
  ```
- Rendering is skipped by default (`SKIP_RENDER=1`) so only `hmr4d_results.pt` is saved. Set `SKIP_RENDER=0` to render visualization videos.

### 4. Convert GVHMR Results to GMR SMPL-X NPZ

Extract 10-D shape betas, body pose, and coordinate-aligned root pose/translation for GMR:

```bash
bash scripts/05_gvhmr_to_gmr_npz.sh /path/to/gvhmr_out /path/to/gmr_smplx_npz
```

### 5. Retarget SMPL-X Motions to Unitree G1

Run GMR inverse kinematics to retarget SMPL-X motions to Unitree G1 (29-DOF) `.pkl` trajectories:

```bash
bash scripts/06_gmr_retarget_to_g1.sh /path/to/gmr_smplx_npz /path/to/g1_pkl
```

Default `NUM_CPUS=16`. To overwrite existing outputs:

```bash
OVERRIDE=1 NUM_CPUS=16 \
bash scripts/06_gmr_retarget_to_g1.sh /path/to/gmr_smplx_npz /path/to/g1_pkl
```

### 6. Convert G1 PKL to Motion Clips (NPZ)

Convert `.pkl` trajectories to 50 Hz `clips/*.npz` with kinematic tags:

```bash
bash scripts/07_g1_pkl_to_holomotion_npz.sh /path/to/g1_pkl /path/to/motion_dataset
```

Optional overrides:

```bash
TARGET_FPS=50 RAY_WORKERS=16 \
bash scripts/07_g1_pkl_to_holomotion_npz.sh /path/to/g1_pkl /path/to/motion_dataset
```

### 7. Ground-Height Post-Processing

Correct ground-contact height, smooth vertical jitter, and prevent ground penetration:

```bash
bash scripts/08_postprocess_ground.sh \
  /path/to/motion_dataset/clips \
  /path/to/motion_dataset/clips_postprocessed
```

Optional overrides (defaults: `vel_threshold=0.05`, `foot_thickness=0.04`):

```bash
VEL_THRESHOLD=0.05 FOOT_THICKNESS=0.04 \
bash scripts/08_postprocess_ground.sh input_clips output_clips
```

### 8. Motion Quality Filtering

Filter out short clips, velocity/acceleration glitches, and IK limit anomalies:

```bash
bash scripts/09_filter_npz.sh \
  /path/to/motion_dataset/clips_postprocessed \
  /path/to/motion_dataset/clips_filtered
```

### 9. Pack HDF5 Database

Pack filtered `.npz` clips into sharded LZF-compressed HDF5 files:

```bash
bash scripts/10_pack_hdf5.sh \
  /path/to/motion_dataset/clips_filtered \
  /path/to/hdf5_output
```

Optional overrides:

```bash
NUM_JOBS=16 COMPRESSION=lzf SHARD_TARGET_GB=1.0 \
bash scripts/10_pack_hdf5.sh clips_filtered hdf5_output
```

## Recommended Workspace Layout

```text
work/
  raw_videos/
  scene_output/
  segment_output/
  gvhmr_out/
  gmr_smplx_npz/
  g1_pkl/
  motion_dataset/
    clips/
    clips_postprocessed/
    clips_filtered/
  hdf5_output/
```

## Notes

1. `GVHMR/inputs/checkpoints` must contain the `gvhmr`, `hmr2`, `vitpose`, and `yolo` checkpoints.
2. `HoloMotion/thirdparties/GMR/assets/body_models` must contain the required SMPL/SMPL-X body models.
3. GMR retargeting uses `cuda:0` by default; select a GPU with `CUDA_VISIBLE_DEVICES`.
4. Step 9 (HDF5 packing) preserves intermediate `.npz` files; remove intermediate folders manually after verifying the HDF5 output.
