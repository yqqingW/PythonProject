#!/bin/bash
# Usage: bash scripts/run.sh tiny_shakespeare 42
DATASET=$1   # tiny_shakespeare OR iwslt
SEED=${2:-42}
PYTHONPATH=./src

# create results dir
mkdir -p results

# example hyperparams; override via CLI args
python -u src/train.py \
  --dataset ${DATASET} \
  --seed ${SEED} \
  --epochs 10 \
  --batch_size 64 \
  --d_model 256 \
  --n_layers 4 \
  --n_heads 8 \
  --d_ff 1024 \
  --lr 3e-4 \
  --save_dir results/${DATASET}_seed${SEED} \
  --max_len 128
