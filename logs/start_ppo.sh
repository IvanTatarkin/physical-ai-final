#!/bin/bash
cd /mnt/c/Dev/ap-physicalai-final-main || exit 1
mkdir -p logs runs
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export LP_NUM_THREADS=2
nohup .venv/bin/python -u -m physical_ai.train_curriculum \
  --recipe configs/ppo_calibrated.json \
  --target ur5e/cup_plate \
  --out runs/ppo \
  >> logs/ppo_ur5e_cup_plate.log 2>&1 &
echo $! > logs/ppo_ur5e_cup_plate.pid
echo $!
disown
