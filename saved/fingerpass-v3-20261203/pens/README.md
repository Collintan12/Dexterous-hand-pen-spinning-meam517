# Other pens (2026-12-04)

Reference pen: length 140 mm, radius 4.5 mm, mass 10 g. Other pens are selected with the environment variables
`PEN_LENGTH`, `PEN_RADIUS`, `PEN_MASS` (metres, kg; read in `pen/sim/spec.py`). The reference motion is unchanged.

## Zero-shot: v3 robust policy, no training on the new pen (16 environments, 60 s)
| pen | without a drop | note |
|---|---|---|
| length 120 mm | 16 / 16 | 11–14 rounds |
| length 160 mm | 16 / 16 | 13–14 rounds |
| mass 5 g | 14 / 16 | drops at 25 s and 54 s |
| mass 20 g | 8 / 16 | drops between 10 and 23 s |
| length 180 mm | 0 / 16 | several rounds first, best 14 |
| radius 3.5 mm | 0 / 16 | all within 5 s |
| radius 5.5 mm | 0 / 16 | most within 6 s |
| mass 40 g | 0 / 16 | all within 2.5 s |

## After 500 PPO iterations (~15 min) on the new pen, resumed from the v3 robust policy (32 environments, 120 s)
| pen | policy file | without a drop | passes meeting the definition | penetration median / max | finger force median / max |
|---|---|---|---|---|---|
| radius 5.5 mm | model_radius_5.5mm.pt | 31 / 32 (one drop at 90 s, after 21 rounds) | 100 % | 1.3 / 2.0 mm | 6.2 / 19.5 N |
| radius 3.5 mm | model_radius_3.5mm.pt | 31 / 32 (one drop at 4.6 s) | 99.9 % | 1.5 / 2.7 mm | 6.9 / 22.2 N |
| length 180 mm | model_length_180mm.pt | 32 / 32 | 100 % | 1.7 / 9.9 mm | 6.7 / 26.3 N |
| mass 20 g | model_mass_20g.pt | 32 / 32 | 100 % | 0.6 / 2.5 mm | 8.2 / 34.7 N |
| mass 40 g | model_mass_40g.pt | 32 / 32 | 100 % | 0.5 / 2.8 mm | 10.6 / 35.7 N |

Each environment that did not drop completed 27–28 rounds (4.2 s per round). Mass and friction were additionally
randomised +-5 % in these evaluations and +-30 % during the fine-tune. One policy per pen: a single policy for all
pens was not trained. Command: see `adapt_chain.sh`.
