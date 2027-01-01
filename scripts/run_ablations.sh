#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../stroke_model"
export SFM_GROUPED=1
for k in 0 1 2 3 4 5 6 7 8 9; do
  SFM_DROP11=1 python train_stroke.py $k --init ../weights/pretrained_encoder.pt --tag ft11
  SFM_DROP11=1 python train_stroke.py $k --cache-from-weights ft11/fold$k/weights.pt --cache cache_ft11/fold$k
  SFM_DROP11=1 python train_stroke.py $k --cache-from-weights ft11/fold$k/weights.pt --cache cache_ft11/fold$k --cache-test
  python train_head.py $k --cache cache_ft11 --tag ft11_test --test
  python train_stroke.py $k --init ../weights/random_init_encoder.pt --ft-lr 1e-4,5e-4,5e-4 --passes 15 --tag ft_rand
  python train_stroke.py $k --cache-from-weights ft_rand/fold$k/weights.pt --cache cache_ftrand/fold$k
  python train_stroke.py $k --cache-from-weights ft_rand/fold$k/weights.pt --cache cache_ftrand/fold$k --cache-test
  python train_head.py $k --cache cache_ftrand --tag ftrand_test --test
done
