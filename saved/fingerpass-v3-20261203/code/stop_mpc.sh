#!/bin/bash
# Stop every MPC search process (stitcher, actor, planner) without touching the caller.
for p in $(ps -eo pid,comm,args | awk '$2 ~ /^python/ && ($0 ~ /stitch2?\.py/ || $0 ~ /mpc_pen\.py/) {print $1}'); do kill -9 $p 2>/dev/null; done
sleep 2
ps -eo comm,args | awk '$1 ~ /^python/ && ($0 ~ /stitch2?\.py/ || $0 ~ /mpc_pen\.py/)' | wc -l
