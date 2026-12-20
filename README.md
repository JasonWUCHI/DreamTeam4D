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

## TODO

- [x] Model, dataloader, validation, and test metrics
- [x] Analyses: team assignment, skill differences, group formation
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

The Basket benchmark has NBA and NCAA possessions. Each one is an 8 s clip at 25 fps with up to 10 players.
Every player has world-frame SMPL motion and a head-facing (gaze) direction. Splits are game-disjoint, and only
clips that pass the reconstruction quality check are included.

| Split | Clips | NBA | NCAA | Games |
| --- | ---: | ---: | ---: | ---: |
| train | 5,052 | 2,088 | 2,964 | 708 |
| val | 698 | 331 | 367 | 99 |
| test | 1,476 | 650 | 826 | 201 |

```text
data/Basket/
├── split.json                     # {"train": [shot, ...], "val": [...], "test": [...]}
├── list_of_shot.json              # [{"shot": <id>, "league": "NBA" | "NCAA"}, ...]
├── basket_universal_beta.npy      # shared SMPL shape (10,)
├── team_labels.json               # shot -> {"same_player": {track: bool}, "team_a": [...], "team_b": [...]}
├── skill/                         # skill-analysis splits: classifier_split.json, forecaster_{nba,ncaa}_split.json
└── {train,val,test}/<shot>/
    ├── wham_output.pkl            # track id -> frame_ids, pose_world [T,72], trans_world [T,3], betas
    └── gaze_attention_features.npz
```

MultiSports basketball has longer broadcast clips (357 / 103 / 48 train / val / test clips). Training draws
random 8 s windows from a clip, and validation and test use every 20th window start that passes the quality
check. Team labels are given per window.

```text
data/Multisport_basketball/
├── basketball_split.json          # {"train": [clip, ...], "val": [...], "test": [...]}
├── universal_beta.npy
├── team_labels.json               # "<clip>__start_<frame:06d>" -> same format as Basket
├── timestamps/<clip>.json         # fps, num_seconds, valid_frame_ids (window starts)
├── qc_timestamps/<clip>.json      # quality check per window start
└── {train,val,test}/<clip>/{wham_output.pkl, gaze_attention_features.npz}
```

The model is also trained and evaluated on four public group-motion datasets and on MultiSports soccer. Each
one has a dataloader and a config. Windows are 200 frames (150 observed, 50 forecast), and every item has the
same keys as Basket, in a y-up frame.

| Dataset | Config | Content | People | Windows (val / test) |
| --- | --- | --- | ---: | --- |
| MultiSports soccer | [`multisport_soccer.yaml`](configs/multisport_soccer.yaml) | SMPL, broadcast soccer, 25 fps | 22 | every 20th start |
| WorldPose | [`worldpose.yaml`](configs/worldpose.yaml) | SMPL, World Cup soccer, 50 fps read at 25 fps | 23 | every 20th start |
| AIOZ-GDance | [`gdance.yaml`](configs/gdance.yaml) | SMPL, group dance, 30 fps | 7 | listed (2,939 / 2,960) |
| HiK (Humans in Kitchens) | [`hik.yaml`](configs/hik.yaml) | SMPL, kitchens, 25 fps | 20 | listed (531 / 544) |
| Wusi | [`wusi.yaml`](configs/wusi.yaml) | 15 3D keypoints (no SMPL), basketball, 25 fps | 5 | fixed (34 / 37) |

```text
data/Multisport_soccer/            # like Multisport_basketball: football_split.json, timestamps/,
                                   #   {train,val,test}/<clip>/{aligned.pkl, gaze_attention_features.npz}
data/WorldPose/
├── worldpose_split.json           # match-disjoint {"train": [clip, ...], "val": [...], "test": [...]}
├── worldpose_universal_beta.npy
└── worldpose_poses_frame_2/<clip>/   # pose6d.npy [F,N,24,6], trans.npy [F,N,3], valid.npy [F,N], player_ids.npy,
                                      #   betas.npy, _manifest.json, gaze_attention_features.npz (z-up, meters)
data/GDance/ and data/HiK/
├── windows_split.json             # {"splits": {"train": [{"dataset": <sequence>, "start_frame": int, ...}, ...], ...}}
├── {gdance,hik}_universal_beta.npy
├── dense/<sequence>/              # person-major pids, offsets, frames, pose6d [N,24,6], trans [N,3], betas
└── gaze/<sequence>/               # player_ids, frame_ids, observer_frames [P,T,3,3], observer_valid [P,T]
data/Wusi/
├── split.json                     # sequence ids per split
├── Wusi/<id>.npy                  # [5, T, 15, 3] keypoints (z-up, meters); training crops come from here
└── {train,val,test}{,_mask,_meta}.npy   # fixed 200-frame windows, padding mask, (sequence, start)
```

Wusi has no SMPL bodies. Its config sets `model.pose_representation: keypoints`, so the pose part of the
motion features is the 15 pelvis-relative joints (45-D) and the batch carries `joints_rel` instead of
`pose_world_6d`. Its gaze is the body facing direction from the hips and shoulders.

The data locations are set in each config (`paths.data_root`, `paths.team_labels`). You can override them from
the command line, for example `--set paths.data_root=/path/to/Basket`. Team labels exist for Basket and
MultiSports basketball only.

## Evaluation

```bash
python tools/evaluate.py --config configs/basket.yaml \
    --checkpoint checkpoints/dreamteam4d_basket.pt --split test --output-dir outputs/basket_test
```

Use `--split val` for validation. Forecasts use the latent prior mean. The script reports the following metrics. Each one is averaged over the
valid (player, frame) entries of a scene, and then over scenes:

| Metric | Description |
| --- | --- |
| `mpjpe_mm` | Pelvis-aligned mean per-joint position error on 14 H36M joints (mm) |
| `pa_mpjpe_mm` | MPJPE after per-frame Procrustes alignment (mm) |
| `w_mpjpe_mm` | World-frame MPJPE with no alignment, covering both pose and trajectory (mm) |
| `ade_m` / `fde_m` | Average / final root displacement error (m) |

## Analyses

Each analysis asks what a trained DreamTeam4D model understands about the team, either by reading its
forecasts or by probing its frozen representations. All scripts take `--config` and `--checkpoint` like
`tools/evaluate.py`, and `--help` lists every option.

### Team assignment

**From the forecast.** A pairwise classifier is trained on ground-truth motion to tell, for every pair of
players in a 2 s window, whether they are teammates. It first encodes each player over time, then lets players
attend to each other at every frame, then pools each player into one embedding and scores each pair. It is
trained on random 2 s segments, and the checkpoint is selected on the future window. The frozen classifier is
then applied to DreamTeam4D's 2 s forecast, using the visibility and team labels of the real future.

```bash
python tools/team_classifier_train.py --config configs/basket.yaml --out checkpoints/team_classifier_basket.pt
python tools/team_from_forecast.py --config configs/basket.yaml --checkpoint checkpoints/dreamteam4d_basket.pt \
    --classifier checkpoints/team_classifier_basket.pt --split test
```

**Probing.** Each player is represented by the mean of the encoder memory that DreamTeam4D's decoder attends
to (its pooled temporal tokens plus its summary token). A low-rank bilinear probe,
`logit_ij = (W e_i) · (W e_j) + b` on standardized embeddings, is fit on the train split with a focal
pairwise loss and selected by validation pair accuracy.

```bash
python tools/team_probe.py --config configs/basket.yaml --checkpoint checkpoints/dreamteam4d_basket.pt \
    --work-dir outputs/team_probe_basket
```

Both scripts work for `configs/multisport_basketball.yaml` too. They report:

| Metric | Description |
| --- | --- |
| `team_acc` | Players split into two teams by spectral clustering of the pair affinities; fraction assigned correctly (up to swapping the teams) |
| `clip_acc` | Fraction of clips with every player assigned correctly |
| `player_full_acc` | Fraction of players whose same / different-team relation to every other player is correct |
| `pair_acc` | Accuracy of the raw same-team decision (`logit >= 0`) over player pairs |

Clips count only if they have at least two labeled players from both teams, and a player counts only if it
has a team label and is visible in the 2 s future window.

### Skill differences (NBA vs NCAA)

These analyses use the clip-level splits in `data/Basket/skill/`.

**Probing.** Each player is represented by the decoder state that produces DreamTeam4D's last forecast frame. A
linear probe averages the standardized embeddings of the players visible in the observed window and predicts
the league. It is selected by validation AUC and reports test AUC and accuracy, both at logit 0 and at the
accuracy-maximizing validation threshold.

```bash
python tools/skill_probe.py --config configs/basket.yaml --checkpoint checkpoints/dreamteam4d_basket.pt \
    --work-dir outputs/skill_probe
```

**From the forecast.** Two DreamTeam4D forecasters are trained, one on NBA clips only and one on NCAA clips
only (`skill/forecaster_{nba,ncaa}_split.json`, disjoint from the classifier's clips). For a clip, both
forecast the same future. A classifier encodes the real future and each forecast per frame, then summarizes
per player how the two forecasts differ from reality. It weighs the players by an importance score computed
from their full 8 s motion and predicts the league, so it decides which league's forecaster explains the clip
better. It is trained with BCE and selected by validation BCE, and it reports test accuracy at
p(NCAA) ≥ 0.5 and AUC.

```bash
python tools/skill_forecast_cache.py --config configs/basket.yaml \
    --checkpoint checkpoints/dreamteam4d_basket_nba.pt --out-dir outputs/skill_forecasts/NBA
python tools/skill_forecast_cache.py --config configs/basket.yaml \
    --checkpoint checkpoints/dreamteam4d_basket_ncaa.pt --out-dir outputs/skill_forecasts/NCAA
python tools/skill_forecast_train.py --config configs/basket.yaml \
    --nba-forecasts outputs/skill_forecasts/NBA --ncaa-forecasts outputs/skill_forecasts/NCAA \
    --work-dir outputs/skill_forecast
```

### Group formation

`tools/formation_score.py` compares the forecast future with the real future over the 2 s forecast window,
using ground-plane root positions of the members visible throughout the last 2 s observed and the 2 s future:

| Metric | Description |
| --- | --- |
| `formation_change_acc` | For every pair, the least-squares slope of their distance is labeled approaching / stable / separating (±0.05 m/s); percentage of pairs labeled like the real future, averaged over scenes |
| `direction_similarity` | Cosine between forecast and real velocity of each member relative to the group center, over members moving faster than 0.05 m/s; averaged per scene, then over scenes |

```bash
python tools/formation_score.py --config configs/basket.yaml --checkpoint checkpoints/dreamteam4d_basket.pt --split test
```

## Repository Structure

```text
configs/                     # data paths, preprocessing and model hyperparameters per dataset
dreamteam4d/model.py         # DreamTeam4D forecaster (structured social context + decoder latent)
dreamteam4d/data/            # Basket, MultiSports, WorldPose, GDance / HiK, Wusi loaders; team labels; batch preparation
dreamteam4d/evaluation/      # validation / test loop, SMPL-based and keypoint metrics
dreamteam4d/analysis/        # team assignment, skill and group formation analyses
tools/evaluate.py            # forecasting evaluation
tools/team_*.py              # team assignment: classifier training, from-forecast evaluation, probe
tools/skill_*.py             # skill: probe, forecast cache, forecast-based classifier
tools/formation_score.py     # group formation scores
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