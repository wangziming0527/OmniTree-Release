<div align="center">
  <h1 align="center">OmniTree</h1>
  <h3 align="center">Overcoming Cross-Motion Optimization Conflicts in Humanoid Motion Tracking via Conflict-Driven Expert Tree</h3>
  <p align="center"><b>AAAI 2027</b></p>
</div>

<p align="center">
  <img src="./assets/framework.png" width="100%" alt="OmniTree Framework Overview" />
</p>

**OmniTree** is a conflict-driven teacher-student framework for unified humanoid motion tracking across large-scale, heterogeneous motion repertoires. Jointly optimizing a single policy on diverse motions often induces *cross-motion optimization conflicts*, driving the policy toward compromised solutions where challenging motions remain underfit despite being individually learnable. OmniTree resolves this bottleneck by introducing a low-budget conflict probe to estimate pairwise optimization interference, recursively growing a Conflict-Driven Expert Tree that partitions conflicting motions into optimization-compatible branches, and transferring the resulting expert hierarchy into a single deployable policy through root-to-leaf curriculum distillation and residual reinforcement learning. Validated on the Unitree G1 humanoid across over 20,000 general and challenging motion clips as well as real-world deployment, OmniTree achieves near-complete teacher coverage and substantial improvements on both seen and unseen challenging motions.

# News 🚩

[December 2026] Data preprocessing pipeline released. **You can now run the end-to-end video-to-HDF5 motion retargeting and filtering toolkit for the Unitree G1 humanoid.**

[December 2026] Our paper **OmniTree** has been accepted to **AAAI 2027**!

# TODOs

- [x] Release data preprocessing pipeline

# Data Preprocessing Pipeline

The released [`data_preprocessing_toolkit/`](data_preprocessing_toolkit/) provides the complete motion data curation and retargeting pipeline used to convert raw videos into clean, physics-checked Unitree G1 (29-DOF) HDF5 motion datasets:

```text
Raw Videos (*.mp4)
  -> Scene Splitting (HSV histogram shot detection)
  -> Subject Action Segmentation (YOLO tracking & filtering)
  -> Human Motion Recovery (GVHMR)
  -> Coordinate Conversion to SMPL-X NPZ
  -> Retargeting to Unitree G1 29-DOF (GMR)
  -> Ground-Height Post-Processing & Anti-Penetration
  -> Motion Quality Filtering (glitches, IK limits, length)
  -> Sharded HDF5 Packing
```

### Quick Start

1. Clone this repository:
   ```shell
   git clone https://github.com/wangziming0527/OmniTree-Release.git
   cd OmniTree-Release/data_preprocessing_toolkit
   ```

2. Prepare external checkpoints and SMPL/SMPL-X body models (see [`data_preprocessing_toolkit/README.md`](data_preprocessing_toolkit/README.md) for full details and download instructions), and optionally symlink them:
   ```shell
   GVHMR_CHECKPOINTS_SRC=/path/to/GVHMR/inputs/checkpoints \
   GMR_BODY_MODELS_SRC=/path/to/GMR/assets/body_models \
   bash scripts/00_setup_asset_links.sh
   ```

3. Install dependencies and verify the toolkit environment:
   ```shell
   pip install -r GVHMR/requirements.txt
   pip install -e GVHMR
   pip install -e HoloMotion/thirdparties/GMR
   pip install -e HoloMotion/thirdparties/SMPLSim
   bash scripts/check_package.sh
   ```

4. Run the step-by-step preprocessing scripts (`scripts/01_split_scenes.sh` through `scripts/10_pack_hdf5.sh`) as documented in [`data_preprocessing_toolkit/README.md`](data_preprocessing_toolkit/README.md).

# Acknowledgement

Our data preprocessing toolkit builds upon [GVHMR](https://github.com/zju3dv/GVHMR), [GMR](https://github.com/YanjieZe/GMR), [HoloMotion](https://github.com/HorizonRobotics/HoloMotion), and [SMPLSim](https://github.com/ZhengyiLuo/SMPLSim). We sincerely thank the authors for their open-source contributions.

# Citation

If you find this work helpful for your research, please consider citing:

```bibtex
@inproceedings{wang2027omnitree,
  title={OmniTree: Overcoming Cross-Motion Optimization Conflicts in Humanoid Motion Tracking via Conflict-Driven Expert Tree},
  author={Wang, Ziming and Sui, Wei and Luo, Chuanchen and Liu, Yuxi and Han, Lijun and Tang, Shixiang and He, Yonghao and Sun, Muyi and Wang, Siye and Fu, Huiyuan and Zhang, Man and Peng, Junran},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```
