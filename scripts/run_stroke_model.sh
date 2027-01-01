#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../stroke_model"
ENC=${ENC:-../weights/pretrained_encoder.pt}
export SFM_GROUPED=1
for k in 0 1 2 3 4 5 6 7 8 9; do
  python train_stroke.py $k --init "$ENC" --tag ft_e1f_all
  python train_stroke.py $k --cache-from-weights ft_e1f_all/fold$k/weights.pt --cache cache_ftf/fold$k
  python train_stroke.py $k --cache-from-weights ft_e1f_all/fold$k/weights.pt --cache cache_ftf/fold$k --cache-test
  python train_head.py $k --cache cache_ftf --tag ftf_test --test
done
