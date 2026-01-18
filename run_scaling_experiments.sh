#!/bin/bash

# 智能体数量影响实验
# 测试不同数量智能体对性能的影响

echo "开始智能体数量影响实验..."

# 实验配置
SCENARIO="transport"
ALGO="ippo"  # 使用IPPO作为基准
NUM_ENVS=32
TOTAL_STEPS=5000000  # 减少训练步数以加快实验
SEED=42

# 测试不同数量的智能体
for N_AGENTS in 2 3 4 5 6; do
    echo "========================================="
    echo "训练 $N_AGENTS 个智能体..."
    echo "========================================="
    
    python train.py \
        --algo $ALGO \
        --scenario $SCENARIO \
        --n_agents $N_AGENTS \
        --n_packages 1 \
        --num_envs $NUM_ENVS \
        --total_steps $TOTAL_STEPS \
        --rollout_steps 128 \
        --lr 3e-4 \
        --gamma 0.99 \
        --gae_lambda 0.95 \
        --clip_epsilon 0.2 \
        --ppo_epochs 10 \
        --batch_size 256 \
        --log_dir ./logs/agent_scaling \
        --seed $SEED
    
    echo "完成 $N_AGENTS 个智能体的训练"
    echo ""
done

echo "所有实验完成！"
echo "结果保存在 ./logs/agent_scaling/"
