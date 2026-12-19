<div align="center">

# DreamTeam4D: Collaborative Motion Understanding via Forecasting

[Chi Hsuan Wu](https://jasonwuchi.github.io/)<sup>1</sup>, [Kumar Ashutosh](https://ashutoshkr.me/)<sup>1</sup>, [Arjun Somayazulu](https://arjunrs1.github.io/)<sup>1</sup>, Katie Swisher<sup>2</sup>, Karthik Balasubramanian<sup>2</sup>,<br>
Rathish Mohan<sup>2</sup>, [Georgios Pavlakos](https://geopavlakos.github.io/)<sup>1</sup>, [Kristen Grauman](https://www.cs.utexas.edu/~grauman/)<sup>1</sup>

<sup>1</sup>The University of Texas at Austin &nbsp;&nbsp; <sup>2</sup>Amazon

[![arXiv](https://img.shields.io/badge/arXiv-2612.27848-b31b1b.svg)](https://arxiv.org/abs/2612.27848)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6f5c.svg)](https://vision.cs.utexas.edu/projects/DreamTeam4D/)

</div>

<!-- TODO: add a method figure, e.g. <p align="center"><img src="assets/method.png" width="100%" alt="DreamTeam4D overview"></p> -->

This repository is the official implementation of **DreamTeam4D**. Forecasting how a group moves is a
self-supervised way to understand collaboration. Given the 3D body-motion histories of everyone in a scene,
DreamTeam4D jointly forecasts each person's pose and trajectory. It reasons explicitly about who is near whom
and *who is looking at whom*, and it can also predict how everyone reacts when one person takes a given action.

The model encodes each person's observed SMPL motion over time. At every frame it then fuses social context
from two cross-person attention branches: a **local** branch biased by relative position and distance, and a
**gaze** branch biased by how directly each person faces every other person. An autoregressive decoder rolls
the group forward and re-applies the same local and gaze context to the motion it has predicted so far.

## TODO

- [x] Model, dataloader, validation, and test metrics
- [ ] DreamTeam4D dataset pipeline (4D reconstruction from broadcast video)
- [ ] Model checkpoints
- [ ] Data release
- [ ] Training code

## Installation

```bash
conda create -n dreamteam4d python=3.9 -y
conda activate dreamteam4d
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick the build for your CUDA
pip install -e .
```

The code is tested with Python 3.9, PyTorch 2.5, and NumPy 1.x. Evaluation also needs the SMPL body model:
register at [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de/), then place the neutral model and the joint
regressors from [WHAM](https://github.com/yohanshin/WHAM) as follows:

```text
data/body_models/
├── smpl/SMPL_NEUTRAL.pkl
├── J_regressor_wham.npy
├── J_regressor_feet.npy
└── J_regressor_h36m.npy
```

## Data

> [!NOTE]
> The DreamTeam4D data and the pipeline that produces it from broadcast video are not released yet (see TODO).
> This section documents the layout that the dataloader expects.

The Basket benchmark has NBA and NCAA possessions. Each one is an 8 s clip at 25 fps with up to 10 players.
Every player has world-frame SMPL motion and a head-facing (gaze) direction. Splits are game-disjoint.

```text
data/basket/
├── list_of_shot.json              # [{"shot": <id>, "league": "NBA" | "NCAA"}, ...]
├── split.json                     # {"train": [...], "val": [...], "test": [...]}
├── basket_universal_beta.npy      # shared SMPL shape (10,)
├── qc_window/<shot>.json          # quality-control flag for each clip
├── motion/<shot>/wham_output.pkl  # track id -> frame_ids, pose_world [T,72], trans_world [T,3], betas
└── gaze/<shot>/gaze_attention_features.npz
```

Paths are set in [`configs/basket.yaml`](configs/basket.yaml). You can override them from the command line,
for example `--set paths.wham_root=/path/to/motion`.

## Model Zoo

| Model | Dataset | Observed → Forecast | Checkpoint |
| --- | --- | --- | --- |
| DreamTeam4D | Basket | 6 s → 2 s (150 → 50 frames) | coming soon |

## Quick Start

```python
import torch
from dreamteam4d import build_model, load_config, load_weights

cfg = load_config("configs/basket.yaml")
model = build_model(cfg).eval()
load_weights(model, "checkpoints/dreamteam4d_basket.pt")

B, P, T = 1, 10, 150
motion = torch.randn(B, P, T, 147)       # 24 x 6D SMPL rotations + normalized root translation
gaze = torch.randn(B, P, T, 2)           # ground-plane (x, z) facing direction
invalid = torch.zeros(B, P, T, dtype=torch.bool)

with torch.no_grad():
    future = model(motion, gaze, invalid_mask=invalid)   # [B, P, 50, 147]

    # Counterfactual: force player 0 to follow a chosen future and see how the others react.
    chosen = torch.randn(B, P, 50, 147)
    mask = torch.zeros(B, P, 50, dtype=torch.bool)
    mask[:, 0] = True
    reaction = model(motion, gaze, invalid_mask=invalid, teacher_force_motion=chosen, teacher_force_mask=mask)
```

`dreamteam4d.data.prepare_batch` turns a dataloader batch into exactly these inputs and the forecast targets.

## Evaluation

```bash
python tools/evaluate.py --config configs/basket.yaml \
    --checkpoint checkpoints/dreamteam4d_basket.pt --split test --output-dir outputs/basket_test
```

Use `--split val` for validation. The script reports the following metrics. Each one is averaged over the
valid (player, frame) entries of a scene, and then over scenes:

| Metric | Description |
| --- | --- |
| `mpjpe_mm` | Pelvis-aligned mean per-joint position error on 14 H36M joints (mm) |
| `pa_mpjpe_mm` | MPJPE after per-frame Procrustes alignment (mm) |
| `w_mpjpe_mm` | World-frame MPJPE with no alignment, covering both pose and trajectory (mm) |
| `ade_m` / `fde_m` | Average / final root displacement error (m) |

`--active-player-mask` scores only players who have at least one valid observed frame and one valid future
frame. This matches the protocol of multi-person forecasting baselines that drop players unseen in the
observation window. `evaluation.json` holds the aggregate metrics and `per_sample_metrics.csv` holds the
per-clip metrics.

Run the model unit tests, which need no data, with `pytest tests`.

## Repository Structure

```text
configs/basket.yaml          # data paths, preprocessing and model hyperparameters
dreamteam4d/model.py         # DreamTeam4D forecaster
dreamteam4d/data/            # Basket dataset, court canonicalization, batch preparation
dreamteam4d/evaluation/      # validation / test loop, SMPL-based metrics
tools/evaluate.py            # evaluation entry point
tests/                       # model shape / masking tests
```

## Citation

```bibtex
@misc{wu2026dreamteam4dcollaborativemotionunderstanding,
      title={DreamTeam4D: Collaborative Motion Understanding via Forecasting},
      author={Chi Hsuan Wu and Kumar Ashutosh and Arjun Somayazulu and Katie Swisher and Karthik Balasubramanian and Rathish Mohan and Georgios Pavlakos and Kristen Grauman},
      year={2026},
      eprint={2612.27848},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.27848},
}
```

## Acknowledgements

Body reconstruction and the SMPL wrapper build on [WHAM](https://github.com/yohanshin/WHAM) and
[smplx](https://github.com/vchoutas/smplx). The rotation utilities are adapted from
[PyTorch3D](https://github.com/facebookresearch/pytorch3d).
