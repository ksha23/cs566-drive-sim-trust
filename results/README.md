# Results

Small files only: per-image metrics as JSON or CSV, tables, figures and videos. Datasets, renders and checkpoints are
not included. [`RESULTS.md`](RESULTS.md) explains the main study section by section, and names the file behind every
number; [`followups/RESULTS.md`](followups/RESULTS.md) does the same for the follow-up studies.

| Folder | Contents | RESULTS.md section |
|---|---|---|
| [`final/`](final/) | Final tables, figures and headline numbers (`key_numbers.json`); rebuilt by `scripts/quick_check.sh` | 18, 19 |
| [`followups/`](followups/) | Follow-up studies of 1 and 2 December 2026: numbers, figures and their own summary | `followups/RESULTS.md` |
| [`onpath/`](onpath/) | Quality of the splats on the recorded path | 2 |
| [`pairs/`](pairs/) | Number of training pairs of each type | 3 |
| [`training/`](training/) | Training logs of the small U-Net and of Difix-FT | 4 |
| [`eval/`](eval/) | Per-image metrics on the first two test roads (16 and 17) for every fixer, the progressive 3D update and the road-surface prior; speed | 5 to 7, 9 |
| [`lanes/`](lanes/) | Lane-detector results for the same images | 5 |
| [`hugsim/`](hugsim/) | Closed-loop driving test in the HUGSIM simulator, and NTA-IoU | 8 |
| [`difix_reimpl/`](difix_reimpl/) | Our re-implementation of Difix training, and its comparison with NVIDIA's own trainer | 11 |
| [`dl3dv/`](dl3dv/) | Check of the re-implementation on DL3DV scenes (numbers only) | 11 |
| [`heading/`](heading/) | Turning and raising or lowering the camera instead of moving sideways | 12 |
| [`euvs/`](euvs/) | US city (EUVS benchmark, MARS scenes) | 13 |
| [`mv2/`](mv2/) | India (MV2 dataset; numbers only) | 14 |
| [`eval_more/`](eval_more/) | Six more Para-Lane test roads (3, 4, 10, 11, 14, 15) | 15 |
| [`videos/`](videos/) | Demo videos shown on the project page (`index.json` describes each) | 16 |
| [`own_renderer/`](own_renderer/) | Our own splat renderer compared with gsplat | 17 |
| [`faithfusion/`](faithfusion/) | FaithFusion comparison | 6, 19 |
| [`nv_fixer/`](nv_fixer/) | NVIDIA Fixer: results, timing and a short fine-tuning test | 4, 9 |
| [`figures/`](figures/) | Figures, image grids and fly-through videos of the main study | 5, 6, 12 |
