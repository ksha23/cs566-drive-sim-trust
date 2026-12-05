# Follow-up studies of 1 and 2 December 2026

The main study is in `scripts/` and `results/`. These three studies were added afterward. Each folder holds the plan,
written down before any of its runs started, and the scripts that ran it. The results are in
[`results/followups/RESULTS.md`](../results/followups/RESULTS.md), and the numbers behind them in
`results/followups/numbers.json` (study 1), `numbers_x.json` (study 2) and `numbers_y.json` (study 3). The studies use
the published data, trained fixers and scoring code; nothing about the earlier results was changed.

| Folder | Plan | Question |
|---|---|---|
| [`1_six_checks/`](1_six_checks/) | `PLAN.txt`, `PLAN_ADDENDUM.txt` | Why do fixers add vehicles, and five smaller checks |
| [`2_local_data/`](2_local_data/) | `PLAN_2.txt` | How much local data is needed, which photos matter, and does the recipe work in a US city and in India? |
| [`3_three_datasets/`](3_three_datasets/) | `PLAN_3.txt` | Can one model serve all three datasets, does a model work on a dataset it has not seen, and do the earlier results hold over three training runs? |

How these scripts ran: all three studies ran from one shared folder on the lab workstation (`~/cs566/scratch_reftest`),
and later studies reuse scripts of earlier ones from that folder. Their paths are written for that machine; to re-run
them, copy the scripts of all three folders into one folder and adjust the paths at the top of each script. The
scripts are kept exactly as they ran.

## 1. Six checks (`1_six_checks/`)

`PLAN.txt` and `PLAN_ADDENDUM.txt` carry their dates; the second was written before experiments 2 to 6 started and
before any vehicle counts of experiment 1 were read.

| # | Question | Scripts |
|---|---|---|
| 1 | Do fixers copy vehicles from the reference photo? | `run_ref.py`, `analyze_e1.py`, `example_e1.py` |
| 2 | Does disagreement between fixers flag invented paint? | `e2_disagree.py`; `e2b_posthoc.py` and `e2c_paired.py` (checks after the results) |
| 3 | Our re-implementation trained without a reference photo | `run_all.sh`, `apply_arm.py` |
| 4 | NVIDIA Fixer fine-tuned on our lane pairs | `e4_fixer_ft.py`, `apply_fixer_ft.py` |
| 5 | Two more training runs of both trained fixers | `seeded_ft.py`, `run_all.sh` |
| 6 | NVIDIA Harmonizer, non-temporal weights | `e6_harm.py` (one operation of NVIDIA Transformer Engine is implemented from its definition) |

`score_arms.py` scores a fixer with the same functions as `src/eval/evaluate.py` and was first checked against the
published rows: identical vehicle counts on all 2,825 one-lane frames for the raw render, Difix-ref, our
re-implementation and Difix-FT. `lanes_arms.sh` runs the lane detector. `analyze_rest.py` and `collect_numbers.py`
compute the reported numbers.

Results that are not conclusive are stated as such: the order between our re-implementation and Difix-FT changes
between training runs, the training without a reference photo is within the spread of the runs with one, and the
fine-tuned NVIDIA Fixer is worse at lanes with the recipe used here.

## 2. Local data (`2_local_data/`)

Written on 1 December 2026 before any of its runs started. `x_analysis.txt` is the printout of the analysis written
with the plan; `collect_x.py` gathers the same numbers for the page.

| | Question | Scripts |
|---|---|---|
| Filming days | Were some test roads filmed on the same days as the training roads, and do they share images, frame times or places? | `groups.py`, `leak.py`, `leak_sift.py`, `leak_dup.py`, `value_check.py` |
| X1 | How many training roads are needed? Difix-FT's recipe on 1, 2 or 3 of the 5 roads | `chainX.sh`, `seeded_ft_v.py`, `../1_six_checks/apply_arm.py` |
| X2 | Which training photos matter? Without the next-lane pairs (2 runs), with only them (1 run) | `chainX.sh` |
| X3 | Does the recipe work elsewhere? The released Difix trained on the other places of the US city (EUVS/MARS) and India (MV2), tested on the held-out place | `x3_prepare.py`, `x3_score.py`, `harm_list.py`, `chainX.sh` |
| X4 | Does LPIPS rank fixers by lanes and by fake vehicles? (descriptive, after the results were known) | `x4.py` |

Results: test roads 15, 16 and 17 were filmed on the same days as the training roads and are reported separately. On
the other five test roads, two training roads were enough by the rule written before the runs and one was not;
leaving out the next-lane pairs did not lower the lane score (the rule was not met) but raised fake vehicles; the
recipe met its rule in both other datasets.

## 3. Three datasets (`3_three_datasets/`)

Written on 2 December 2026 before any of its runs started. Its SHA-256 is in `PLAN_3.sha256`; `analyze_y.py` was also
written before the results (SHA-256 in `analyze_y.sha256`). `y_analysis.txt` is the printout of the analysis. Both
fingerprints can be checked in this folder with `shasum -a 256 -c PLAN_3.sha256` and `shasum -a 256 -c
analyze_y.sha256`; each prints OK and a warning about its second line, which records when the fingerprint was taken.

| | Question | Scripts |
|---|---|---|
| A | Can one model trained on Para-Lane, the US city and India together replace the three single-dataset models? (5 held-out folds, 6,000 steps, each dataset with the same weight) | `y/make_lists.py`, `y/build_roots.py`, `y/y_ft.py` |
| B | Does a model trained on two datasets work on the third, from which it saw no photos? (4,000 steps) | the same |
| C | Do the local model of X3 and the two-road subsets of X1 hold over three training runs? | `../2_local_data/seeded_ft_v.py` |

Runs were split between one RTX 3090 (`chainY.sh`, `chainY2.sh`, `chainC1s2.sh`) and H100 GPUs of a shared cluster
(`job.sbatch`, `job_c2.sbatch`, `env_y.sh`); the same checkpoint gave a mean absolute pixel difference below 0.1 (of
255) between the two GPU types. `score_y.sh` scores with `../2_local_data/x3_score.py`,
`../1_six_checks/score_arms.py` and `../1_six_checks/lanes_arms.sh`. The folder `y/` keeps the name it had on the
machine, because the scripts refer to it.

Results: rule A was not met only because the single model added more fake vehicles on Para-Lane (+0.023, tolerance
0.02); in the US city and India it equaled the local models. Rule B was met on Para-Lane only: without photos from the
dataset, the model added fewer fake vehicles than the released Difix everywhere, but did not look closer to the photos
in the US city and India. With three runs, two training roads were still enough and the local models still met the X3
rule.
