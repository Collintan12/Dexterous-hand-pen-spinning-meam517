#!/bin/bash
cd /home/linyue/Desktop/517new/pen
REF=../runs/rl-track/ref_v3_round2_L0.3.npz
/home/linyue/Desktop/517new/.venv/isaac/bin/python rl/train_track.py --reference $REF --out ../runs/rl-track/v3a --envs 4096 --iterations 1200 > ../runs/rl-track/v3a.log 2>&1
/home/linyue/Desktop/517new/.venv/isaac/bin/python rl/train_track.py --reference $REF --out ../runs/rl-track/v3b --envs 4096 --iterations 600 --resume ../runs/rl-track/v3a/model_1199.pt --set force_weight=0.01 free_weight=0.1 penetration_weight=400 > ../runs/rl-track/v3b.log 2>&1
echo done > ../runs/rl-track/v3.done
