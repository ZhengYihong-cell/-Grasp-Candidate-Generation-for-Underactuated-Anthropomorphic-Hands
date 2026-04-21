#!/bin/bash
cd ~/Projects/DexGraspNet/DexGraspNet-main/grasp_generation || exit 1

python main_o7.py \
  --gpu 0 \
  --seed 1 \
  --name cellphone_balanced_v1 \
  --object_code_list core-cellphone-758b9da6bf573838d214322c26aa0cfd \
  --batch_size 128 \
  --n_iter 4000 \
  --opt_space active \
  --w_dis 280 \
  --w_pen 900 \
  --w_spen 25 \
  --w_joints 4 \
  --w_fc 10 \
  --w_opp 50 \
  --w_syn 20 \
  --w_thumb_dis 400 \
  --w_thumb_cov 20 \
  --w_hover 35 \
  --hover_margin 0.002 \
  --edis_topk 4 \
  --thumb_d_target -0.003 \
  --thumb_dis_topk 6 \
  --thumb_cov_k 150 \
  --thumb_cov_Kmin 3 \
  --pen_allow 0.001 \
  --pen_pow 2 \
  --pen_reduce sum \
  --distance_lower 0.005 \
  --distance_upper 0.05 \
  --starting_temperature 20 \
  --annealing_period 30 \
  --temperature_decay 0.998 \
  --step_size 0.005 \
  --stepsize_period 50 \
  --mu 0.98 \
  --jitter_strength 0.04 \
  --switch_possibility 0.40
