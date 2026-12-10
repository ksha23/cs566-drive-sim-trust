# How far off the recorded path can a Gaussian-splat driving simulator be trusted?

CS 566 (Computer Vision, UW–Madison, Fall 2026) course project of Kyle Sha and Allen Xia.
Project page: <https://ksha23.github.io/cs566-drive-sim-trust/>.

A driving simulator can be built from one recorded drive: the road is reconstructed as a 3D Gaussian splat, and the
simulator renders what the car's cameras would see if it drove differently. Away from the recorded path these pictures
break, and AI "fixers" are used to repair them. We test the repaired pictures against real photos: the Para-Lane
dataset filmed the same roads in three parallel lanes, so a scene built from one lane can be compared with the real
photos of the next lane. We count invented and erased lane paint and vehicles that are not there, not only how similar
the pictures look.

Answer in one sentence: downloaded AI fixers make the simulator's off-path pictures look right but add vehicles that are
not there, and the usual picture score does not notice; fine-tuning the downloaded Difix briefly on several hundred photos
from the same city fixes much of it on streets that were left out of training, in three datasets; without photos from
that city, it still adds fewer fake vehicles than the downloaded fixers, but in the US city and India it does not look
closer to the photo.

## What is where

| Folder | Contents |
|---|---|
| [`src/`](src/) | All Python code. `splats/` fits and renders the Gaussian splats, `pairs/` builds training pairs, `fixers/` holds the fixers and their training, `progressive/` the Difix3D+ progressive 3D update, `eval/` the metrics and tables, `hugsim/` the closed-loop driving test, `euvs/`, `mv2/` and `dl3dv/` the other datasets, `viz/` videos and figures (including the 3D-splat video on the project page), `tools/` command-line tools |
| [`scripts/`](scripts/) | The main study, one shell script per stage, run in order (`01_` to `23_`); `lib/` shared helpers; `euler/` cluster jobs; `quick_check.sh` |
| [`experiments/`](experiments/) | Three follow-up studies (1 and 2 December 2026), one folder each, each with the plan written before its runs |
| [`results/`](results/) | Every number, table, figure and video. [`results/README.md`](results/README.md) lists the folders; [`results/RESULTS.md`](results/RESULTS.md) explains the main study and [`results/followups/RESULTS.md`](results/followups/RESULTS.md) the follow-up studies |
| [`docs/`](docs/) | [`REPRODUCE.md`](docs/REPRODUCE.md) (setup, data, every stage with its runtime, command-line tools), implementation notes, data licenses |
| [`envs/`](envs/), [`configs/`](configs/) | Environment specifications; index of the Para-Lane scenes |
| [`examples/`](examples/) | One Para-Lane frame, used by the quick check |
| [`website/`](website/) | The project page (`index.html` with its figures and videos); `website/docs/` holds the proposal, the mid-term report, the slides (PPTX) and the talk video with captions |

## Quick check (no GPU, no datasets; a few minutes)

Trained checkpoints are not released (`THIRD_PARTY.md`); everything beyond this check needs the datasets and
retraining ([`docs/REPRODUCE.md`](docs/REPRODUCE.md)). The per-image results of every experiment are in `results/`, so
the final tables can be rebuilt on any machine, and one bundled Para-Lane frame (`examples/scene_17_frame`) can be
scored with the same metrics:
```bash
python3 -m venv .venv && .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements-cpu.txt
PYTHON=.venv/bin/python bash scripts/quick_check.sh
```
Step 1 rebuilds `results/final/` (tables, robustness checks and the headline numbers in `key_numbers.json`) and
reports whether every table, CSV and headline number matches the shipped copy (the follow-up studies' figures are redrawn
from their number files by `results/followups/make_figures.py`). Step 2 prints PSNR, LPIPS, lane-paint
precision and recall and the fake-vehicle count for the raw render and two repaired versions of the example frame
(our re-implementation invents a marking there: paint precision 0.13 against 0.95 for the raw render). Tested with
Python 3.12 on Ubuntu 24.04 and Python 3.13 on macOS (`requirements-cpu.txt` lists the versions). The first run downloads the LPIPS (AlexNet)
and YOLO11m weights, about 0.3 GB.

## Papers implemented or compared

| | Paper | Role here |
|---|---|---|
| [1] | Difix3D+ (CVPR 2025) | the method we re-implement (fixer training from SD-Turbo; progressive 3D update); released Difix and Difix-ref as baselines |
| [2] | FaithFusion (CVPR 2026) | comparison method: progressive update weighted by expected information gain |
| [3] | HUGSIM (TPAMI 2026) | splat-based simulator for the closed-loop driving test |
| [4] | NVIDIA Fixer (2025) | fixer trained on driving data, used as released and fine-tuned |
| [5] | ReconDreamer (CVPR 2025) | NTA-IoU and NTL-IoU metrics (re-implemented; in `results/RESULTS.md`) |
| [6] | ViSE (RealADSim challenge report, ICCV 2025) | its road-surface prior, re-implemented with LiDAR (no code was released) |

NVIDIA Harmonizer (2026) is also compared as released. Full references are on the project page.

## Data and licenses

No dataset is included; [`docs/REPRODUCE.md`](docs/REPRODUCE.md) lists where to download each one. Only figures and
videos derived from Para-Lane, nuScenes (through HUGSIM) and MARS are included, with attribution
([`THIRD_PARTY.md`](THIRD_PARTY.md), [`docs/DATA_AND_LICENSES.md`](docs/DATA_AND_LICENSES.md)). Our code is under the
MIT license ([`LICENSE`](LICENSE)); third-party code, weights and data keep their own licenses.
