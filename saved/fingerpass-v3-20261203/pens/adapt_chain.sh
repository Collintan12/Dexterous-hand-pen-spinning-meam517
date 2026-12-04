#!/bin/bash
# Fine-tune the v3 robust policy on other pens, one at a time, then evaluate each (32 envs, 120 s).
cd /home/linyue/Desktop/517new/pen
export FP_TURN_MIN=120 FP_TURN_MAX=225
REF=../runs/rl-track/ref_v3_round2_L0.3.npz
for V in "RADIUS 0.0035" "LENGTH 0.18" "MASS 0.02" "MASS 0.04"; do
  set -- $V
  T=../runs/rl-track/pens/tune-$1-$2
  env PEN_$1=$2 /home/linyue/Desktop/517new/.venv/isaac/bin/python rl/train_track.py --reference $REF --out $T --envs 4096 --iterations 500 --resume ../runs/rl-track/v3c/model_2497.pt --randomize 0.3 --set force_weight=0.01 free_weight=0.1 penetration_weight=400 > $T.log 2>&1
  CK=$(ls -v $T/model_*.pt | tail -1)
  env PEN_$1=$2 timeout -s KILL 900 /home/linyue/Desktop/517new/.venv/isaac/bin/python rl/eval_track.py --reference $REF --checkpoint $CK --out $T-eval --envs 32 --seconds 120 --seed 4 > $T-eval.log 2>&1
  echo "$1 $2 $(grep 'rounds mean' $T-eval.log)" >> ../runs/rl-track/pens/adapt_results.txt
done
echo done > ../runs/rl-track/pens/adapt.done
