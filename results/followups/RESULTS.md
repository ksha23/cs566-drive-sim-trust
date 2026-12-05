# Results of the follow-up studies (1 and 2 December 2026)

Plans were written before the results were read (`experiments/1_six_checks/PLAN.txt` and `PLAN_ADDENDUM.txt` for sections 1 to 6, `experiments/2_local_data/PLAN_2.txt` for sections 7 to 10, `experiments/3_three_datasets/PLAN_3.txt` for sections 11 and 12; the analysis printouts are `x_analysis.txt` and `y_analysis.txt` in the same folders). The figures in this folder are the ones on the project page. All numbers below are read from `numbers.json`, `numbers_x.json` and `numbers_y.json`. 'Fake vehicles' are counted exactly like the published ones; the scoring code reproduced the published counts on all 2,825 one-lane frames, and the published US-city and India numbers exactly. Ranges in brackets are 95% bootstrap intervals over lane-pair sequences (Para-Lane) or over sequences within held-out places (US city, India).

## 1. Why do fixers add vehicles? (the strongest result)

On 2,825 frames, the vehicles in the reference photo were painted over and the fixer was run again; as a control, random patches of the same size were painted over.

| | Difix-ref | Our re-implementation |
|---|---|---|
| Fake vehicles per picture, normal reference | 0.20 | 0.15 |
| Fake vehicles, vehicles hidden | 0.07 | 0.07 |
| Fake vehicles, random patches | 0.21 | 0.15 |
| Change when hidden | -0.117 [-0.154, -0.080] | -0.082 [-0.112, -0.054] |
| Change with random patches | +0.007 [-0.002, +0.016] | +0.000 [-0.007, +0.007] |
| Lane score, normal / hidden | 0.64 / 0.64 | 0.77 / 0.77 |

The unrepaired picture has 0.06 per picture. The rule fixed beforehand (both the change and the difference to the control below zero, with intervals excluding zero) holds for both fixers. Limit: a simple paint-over leaves a smudge that the fixer copies, so this is a partial fix.

## 2. Where fixers disagree, invented paint is more likely

Over painted pixels, the score of the other fixers' disagreement is difix 0.76, difix ref 0.74, nv fixer 0.69, difix ft 0.73, difix reimpl ref 0.79; FaithFusion's map gives 0.56, 0.56, 0.58, 0.58, 0.62 (0.5 is guessing). Advantage with intervals over lane-pair sequences: difix +0.21 [+0.10, +0.33]; difix ref +0.18 [+0.05, +0.31]; nv fixer +0.11 [-0.00, +0.21]; difix ft +0.15 [+0.05, +0.26]; difix reimpl ref +0.17 [+0.07, +0.30]. Excludes zero for four of five. It needs several fixers, and it is close to guessing under the elevated highway for two of them. Disagreement between models is a known idea in general; this is an application of it.

## 3. Training our re-implementation without a reference photo

Lane score 0.77 against 0.77; fake vehicles 0.11 against 0.15; three runs with a reference range 0.09 to 0.15. NOT CONCLUSIVE.

## 4. NVIDIA Fixer fine-tuned on our lane pairs

Lane score 0.39 against 0.69 as released (change -0.281 [-0.322, -0.242]). It got worse at lanes. The recipe (pixel error plus a small visual-similarity term on random crops) differs from Difix-FT's, so this says little about the backbone.

## 5. More training runs

Lane score, three runs each: our re-implementation 0.77, 0.78, 0.79; Difix-FT 0.79, 0.76, 0.78. The order between them changes from run to run; they are equal within the spread. Fake vehicles: our re-implementation 0.15, 0.15, 0.09; Difix-FT 0.03, 0.03, 0.03.

## 6. NVIDIA Harmonizer

Lane score 0.69 against 0.69 for NVIDIA Fixer (change -0.006 [-0.015, +0.005]); fake vehicles 0.11 against 0.10. No better than NVIDIA Fixer. One operation of its library was implemented from its definition, and checked by eye only.

## 7. Test roads filmed on the same days as the training roads

Training roads 20 to 24 (and road 19, used to choose the checkpoint) were filmed on July 29 to 31, 2024. Test roads 15, 16 and 17 were filmed on the same days; road 16 about one minute before training road 23. Test roads 3, 4, 10, 11 and 14 were filmed on June 14, 2024. No shared files, frame times or places were found. The other-day roads are the main group from here on.

| | Lane score, other day | Fake vehicles, other day | Lane score, same days | Fake vehicles, same days | Lane score, all 8 | Fake vehicles, all 8 |
|---|---|---|---|---|---|---|
| No repair | 0.23 | 0.08 | 0.07 | 0.03 | 0.18 | 0.06 |
| Difix | 0.71 | 0.13 | 0.25 | 0.02 | 0.57 | 0.09 |
| Difix-ref | 0.78 | 0.21 | 0.31 | 0.19 | 0.64 | 0.20 |
| NVIDIA Fixer | 0.81 | 0.13 | 0.38 | 0.03 | 0.69 | 0.10 |
| Harmonizer | 0.81 | 0.16 | 0.38 | 0.01 | 0.69 | 0.11 |
| Difix-FT, mean of 3 runs | 0.88 | 0.03 | 0.51 | 0.03 | 0.77 | 0.03 |

Difix-FT (3 runs) minus NVIDIA Fixer, other day: lane score +0.071 [+0.039, +0.106], fake vehicles -0.091 [-0.143, -0.033]; minus Harmonizer: +0.075 [+0.039, +0.110], -0.123 [-0.175, -0.067]. Same days, minus NVIDIA Fixer: +0.208 [+0.153, +0.262], -0.003 [-0.031, +0.026]. Single runs against NVIDIA Fixer on the other-day roads: lane score +0.084, +0.046, +0.083. The average over all 8 roads overstates the lane lead.

## 8. How much local data is needed (X1), and which photos matter (X2)

Same recipe as Difix-FT (4,000 steps, checkpoint chosen on road 19), one run per subset. Five other-day test roads.

| Training data | Real photos | Pairs | Lane score | Fake vehicles | Lane minus 5 roads | Fake minus 5 roads |
|---|---|---|---|---|---|---|
| Road 20 | 385 | 2,514 | 0.855 | 0.050 | -0.025 [-0.045, -0.007] | +0.016 [+0.003, +0.032] |
| Road 22 | 392 | 2,535 | 0.860 | 0.050 | -0.023 [-0.039, -0.007] | +0.015 [+0.001, +0.031] |
| Road 24 | 308 | 1,953 | 0.785 | 0.060 | -0.098 [-0.135, -0.065] | +0.025 [+0.007, +0.042] |
| Roads 20, 21 | 772 | 5,057 | 0.854 | 0.021 | -0.029 [-0.051, -0.010] | -0.011 [-0.024, -0.000] |
| Roads 23, 24 | 666 | 4,308 | 0.891 | 0.060 | +0.010 [+0.001, +0.019] | +0.024 [+0.000, +0.045] |
| Roads 20, 21, 22 | 1164 | 7,592 | 0.879 | 0.023 | -0.002 [-0.013, +0.007] | -0.010 [-0.020, -0.002] |
| Roads 22, 23, 24 | 1058 | 6,843 | 0.877 | 0.047 | -0.004 [-0.018, +0.009] | +0.013 [-0.003, +0.031] |
| Five roads, own-lane photos only, run 1 | 1830 | 8,580 | 0.882 | 0.063 | +0.001 [-0.012, +0.014] | +0.027 [+0.006, +0.046] |
| Five roads, own-lane photos only, run 2 | 1830 | 8,580 | 0.877 | 0.063 | -0.005 [-0.019, +0.011] | +0.028 [+0.005, +0.050] |
| Five roads, next-lane photos only | – | 3,320 | 0.870 | 0.010 | -0.011 [-0.030, +0.006] | -0.022 [-0.044, -0.006] |
| Five roads, 3 runs (mean) | 1830 | 11,900 | 0.882 | 0.033 | – | – |

Rule for X1 (written before): N roads are enough if the mean over the subsets of size N is within 0.02 of five roads in lane score and in fake vehicles. Result: 1 road(s): lane 0.833, fake 0.053, not enough; 2 road(s): lane 0.873, fake 0.041, enough; 3 road(s): lane 0.878, fake 0.035, enough (five roads: 0.882, 0.033). The single subsets differ as much as the sizes do, and there is one run per subset.

Rule for X2 (written before): next-lane photos matter if training without them lowers the lane score by at least 0.03 with an interval excluding zero, for both runs. Result: not met (False, False). Not part of the rule: without them, fake vehicles rose (both intervals above zero); with only them, fake vehicles fell to 0.010. On the same-day roads, leaving them out lowered the lane score by 0.053 and 0.074.

## 9. Does the recipe work somewhere else? (X3)

Released Difix trained for 2,000 steps (seed 0) on real photos from the other places, tested on the held-out place. US city (EUVS/MARS level 3): 3 places, 543 test pictures, 355, 381, 350 training pairs. India (MV2, car and scooter cameras, both directions): 5 places, 500 test pictures, 400, 400, 400, 400, 400 training pairs.

| | US city: LPIPS | US city: fake vehicles | India: LPIPS | India: fake vehicles |
|---|---|---|---|---|
| No repair | 0.522 | 0.041 | 0.546 | 0.094 |
| Difix | 0.484 | 0.101 | 0.435 | 0.152 |
| Difix-ref | 0.421 | 0.234 | 0.416 | 0.262 |
| NVIDIA Fixer | 0.459 | 0.166 | 0.472 | 0.308 |
| Harmonizer | 0.478 | 0.247 | 0.470 | 0.334 |
| Difix-FT (Para-Lane) | 0.589 | 0.055 | 0.468 | 0.028 |
| Our re-implementation | 0.511 | 0.250 | 0.452 | 0.236 |
| Trained locally | 0.420 | 0.017 | 0.347 | 0.062 |

Trained locally minus each, LPIPS and fake vehicles:

- no repair: US city -0.102 [-0.110, -0.094], -0.022 [-0.043, -0.000]; India -0.199 [-0.218, -0.180], -0.032 [-0.044, -0.020]
- Difix: US city -0.065 [-0.074, -0.056], -0.081 [-0.201, -0.014]; India -0.088 [-0.095, -0.082], -0.090 [-0.130, -0.050]
- Difix-ref: US city -0.002 [-0.010, +0.005], -0.226 [-0.347, -0.107]; India -0.069 [-0.074, -0.064], -0.200 [-0.274, -0.130]
- NVIDIA Fixer: US city -0.040 [-0.050, -0.030], -0.152 [-0.226, -0.082]; India -0.125 [-0.140, -0.111], -0.246 [-0.272, -0.220]
- Harmonizer: US city -0.058 [-0.075, -0.042], -0.234 [-0.337, -0.146]; India -0.123 [-0.138, -0.110], -0.272 [-0.360, -0.184]
- Difix-FT: US city -0.171 [-0.181, -0.159], -0.036 [-0.097, +0.003]; India -0.121 [-0.127, -0.115], +0.034 [+0.014, +0.052]

Rule (written before): LPIPS lower than Difix and than no repair with intervals excluding zero, and fake vehicles not clearly higher than Difix. Result: US city True, India True. Limits: one run per held-out place; in the US city it is only as close as Difix-ref; in India Difix-FT from Para-Lane adds fewer vehicles but looks further from the photos.

## 10. Does the usual picture score pick the right model? (X4, descriptive)

Over 13 fixers (difix, difix_ref, nv_fixer, harmonizer, difix_ft, ft_s1, ft_s2, difix_reimpl_ref, reimpl_s1, reimpl_s2, reimpl_noref, fixer_ft, ours_hfgan_s0), Spearman correlation of LPIPS with lane F1: -0.69 on the five other-day roads, -0.78 on all eight; with fake vehicles: +0.09 and -0.13. So LPIPS tracks the lane score but says nothing about fake vehicles. Descriptive: done after the results were seen; three fixers appear with three runs each, so the points are not independent.

## 11. One model for all three datasets, and a dataset it has never seen (PLAN_3, A and B)

A. The released Difix was trained for 6,000 steps on Para-Lane (roads 20 to 24), the US city and India together, each dataset with the same total weight; five models, each with one India place (and, for the first three, one US place) held out. Tested on the held-out places, and on the eight Para-Lane test roads with the first model.

| All three minus the single-dataset model | LPIPS | Lane F1 | Fake vehicles | Rule |
|---|---|---|---|---|
| US city (minus trained locally) | -0.006 [-0.010, -0.003] | – | +0.003 [-0.008, +0.017] | met |
| India (minus trained locally) | -0.002 [-0.004, +0.000] | – | -0.012 [-0.032, +0.008] | met |
| Para-Lane, 5 other-day roads (minus five-road Difix-FT, 3 runs) | -0.003 [-0.005, -0.001] | -0.002 [-0.017, +0.014] | +0.023 [-0.000, +0.047] | not met |
| Para-Lane, 3 same-day roads (not part of the rule) | +0.002 [-0.004, +0.007] | -0.067 [-0.126, -0.013] | -0.012 [-0.023, -0.003] | – |

Rule (written before): within 0.02 in all three datasets. Result: not met. It fails only on Para-Lane fake vehicles (0.059 against 0.033). One training run.

B. Trained for 4,000 steps on two datasets and tested on the third, from which it saw no photos (not even for choosing the checkpoint).

| Other two minus released Difix | LPIPS | Lane F1 | Fake vehicles | Rule |
|---|---|---|---|---|
| US city | +0.046 [+0.041, +0.051] | – | -0.043 [-0.099, -0.006] | not met |
| India | +0.007 [-0.001, +0.015] | – | -0.114 [-0.148, -0.080] | not met |
| Para-Lane, 5 other-day roads | -0.013 [-0.019, -0.008] | +0.126 [+0.086, +0.166] | -0.042 [-0.067, -0.019] | met |

Against no repair, LPIPS: US city +0.009 [-0.002, +0.021], India -0.104 [-0.116, -0.091]; Para-Lane lane F1 +0.618 [+0.576, +0.661]. Rule (written before, per dataset): closer to the photo than the released Difix and than no repair (lane F1 on Para-Lane), with no clear rise in fake vehicles. Result: not met (met on Para-Lane only). Fewer fake vehicles than the released Difix carry over to all three datasets; a closer look does not. One training run per model.

## 12. Repeats with two more training runs (PLAN_3, C)

- Trained locally, US city: run 1 LPIPS 0.420, fake 0.017, run 2 LPIPS 0.418, fake 0.018, run 3 LPIPS 0.419, fake 0.018. Rule of section 9 on the mean of three runs: met.
- Trained locally, India: run 1 LPIPS 0.347, fake 0.062, run 2 LPIPS 0.347, fake 0.074, run 3 LPIPS 0.348, fake 0.070. Rule of section 9 on the mean of three runs: met.
- Two training roads (section 8): mean of three runs per subset, lane F1 0.877 and fake vehicles 0.035, against 0.882 and 0.033 for five roads; 'enough' rule met.
