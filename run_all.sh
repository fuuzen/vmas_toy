#!/bin/bash

# 训练脚本 - 运行所有实现的算法

# CPPO训练
echo "开始训练 CPPO..."
python train.py \
    --algo cppo \
    --scenario transport \
    --n_agents 4 \
    --n_packages 1 \
    --num_envs 32 \
    --total_steps 200 \
    --rollout_steps 128 \
    --lr 3e-4 \
    --gamma 0.99 \
    --gae_lambda 0.95 \
    --clip_epsilon 0.2 \
    --ppo_epochs 10 \
    --batch_size 256 \
    --log_dir ./logs \
    --seed 42

# MAPPO训练
echo "开始训练 MAPPO..."
python train.py \
    --algo mappo \
    --scenario transport \
    --n_agents 4 \
    --n_packages 1 \
    --num_envs 32 \
    --total_steps 200 \
    --rollout_steps 128 \
    --lr 3e-4 \
    --gamma 0.99 \
    --gae_lambda 0.95 \
    --clip_epsilon 0.2 \
    --ppo_epochs 10 \
    --batch_size 256 \
    --log_dir ./logs \
    --seed 42

# IPPO训练
echo "开始训练 IPPO..."
python train.py \
    --algo ippo \
    --scenario transport \
    --n_agents 4 \
    --n_packages 1 \
    --num_envs 32 \
    --total_steps 200 \
    --rollout_steps 128 \
    --lr 3e-4 \
    --gamma 0.99 \
    --gae_lambda 0.95 \
    --clip_epsilon 0.2 \
    --ppo_epochs 10 \
    --batch_size 256 \
    --log_dir ./logs \
    --seed 42


# IPPO-AC训练
echo "开始训练 IPPO-AC..."
python train.py \
    --algo ippoac \
    --scenario transport \
    --n_agents 4 \
    --n_packages 1 \
    --num_envs 32 \
    --total_steps 200 \
    --rollout_steps 128 \
    --lr 3e-4 \
    --gamma 0.99 \
    --gae_lambda 0.95 \
    --clip_epsilon 0.2 \
    --ppo_epochs 10 \
    --batch_size 256 \
    --log_dir ./logs \
    --seed 42

echo "所有训练完成！"
