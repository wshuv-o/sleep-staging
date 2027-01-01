#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../pretraining"
DATA=${DATA:?set DATA to the converted pretraining nights}
python pretrain.py --data "$DATA" --out run1 --bs 24 --cache 40 --workers 4 --lr 3e-4 --warmup 2000 --steps 40000 --eval 1000 --hours 11
python pretrain.py --data "$DATA" --out run1 --bs 24 --cache 40 --workers 4 --lr 3e-4 --warmup 2000 --steps 80000 --eval 1000 --hours 11
python pretrain.py --data "$DATA" --out run2 --init run1/best.pt --bs 24 --cache 10 --workers 2 --lr 1e-4 --warmup 500 --steps 20000 --eval 1000 --hours 8
