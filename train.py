"""
训练脚本 - 在VMAS Transport场景上训练CPPO/MAPPO/IPPO算法
"""

import torch
import numpy as np
import os
import sys
from datetime import datetime
import argparse
import json

# 添加VMAS路径
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../VectorizedMultiAgentSimulator")
)

from vmas import make_env
from algorithms.cppo import CPPO
from algorithms.mappo import MAPPO
from algorithms.ippo import IPPO
from algorithms.ippoac import IPPOAC


class Logger:
    """简单的日志记录器"""

    def __init__(self, log_dir):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, "train.log")
        self.metrics = []

    def log(self, message):
        """打印并记录消息"""
        print(message)
        with open(self.log_file, "a") as f:
            f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {message}\n")

    def log_metrics(self, step, metrics):
        """记录训练指标"""
        metrics["step"] = step
        self.metrics.append(metrics)

        # 每100步保存一次
        if len(self.metrics) % 100 == 0:
            self.save_metrics()

    def save_metrics(self):
        """保存指标到JSON文件"""
        with open(os.path.join(self.log_dir, "metrics.json"), "w") as f:
            json.dump(self.metrics, f, indent=2)


def train(args):
    """训练主函数"""

    # 创建日志目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(args.log_dir, f"{args.algo}_{args.scenario}_{timestamp}")
    logger = Logger(log_dir)

    logger.log(f"开始训练 {args.algo} 在 {args.scenario} 场景")
    logger.log(f"参数: {vars(args)}")

    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    logger.log(f"使用设备: {device}")

    # 创建环境
    env = make_env(
        scenario=args.scenario,
        num_envs=args.num_envs,
        device=device,
        continuous_actions=True,
        n_agents=args.n_agents,
        n_packages=args.n_packages if args.scenario == "transport" else None,
    )

    # 获取环境信息
    n_agents = env.n_agents
    obs_dim = env.observation_space[0].shape[0]
    action_dim = env.action_space[0].shape[0]

    logger.log(
        f"环境信息: n_agents={n_agents}, obs_dim={obs_dim}, action_dim={action_dim}"
    )

    # 创建算法
    if args.algo == "cppo":
        agent = CPPO(
            n_agents=n_agents,
            obs_dim=obs_dim,
            action_dim=action_dim,
            lr=args.lr,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_epsilon=args.clip_epsilon,
            epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            device=device,
        )
    elif args.algo == "mappo":
        state_dim = n_agents * obs_dim
        agent = MAPPO(
            n_agents=n_agents,
            obs_dim=obs_dim,
            state_dim=state_dim,
            action_dim=action_dim,
            lr=args.lr,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_epsilon=args.clip_epsilon,
            epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            device=device,
        )
    elif args.algo == "ippo":
        agent = IPPO(
            n_agents=n_agents,
            obs_dim=obs_dim,
            action_dim=action_dim,
            lr=args.lr,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_epsilon=args.clip_epsilon,
            epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            device=device,
        )
    elif args.algo == "ippoac":
        agent = IPPOAC(
            n_agents=n_agents,
            obs_dim=obs_dim,
            action_dim=action_dim,
            lr=args.lr,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_epsilon=args.clip_epsilon,
            epochs=args.ppo_epochs,
            batch_size=args.batch_size,
            use_attention=args.use_attention,
            use_communication=args.use_communication,
            device=device,
        )
    else:
        raise ValueError(f"未知算法: {args.algo}")

    logger.log(f"创建 {args.algo} 算法")

    # 训练循环
    obs = env.reset()
    obs = torch.stack(obs, dim=1)
    episode_rewards = torch.zeros(args.num_envs, device=device)
    episode_lengths = torch.zeros(args.num_envs, device=device)

    total_steps = 0
    num_updates = 0

    for step in range(args.total_steps):
        for _ in range(args.rollout_steps):
            if args.algo == "cppo":
                actions, log_probs, values = agent.select_action(obs)
                actions_list = [actions[:, i, :] for i in range(n_agents)]
            elif args.algo in ["mappo", "ippo", "ippoac"]:
                actions, log_probs, values = agent.select_action(obs)
                actions_list = [actions[:, i, :] for i in range(n_agents)]

            next_obs, rewards, dones, infos = env.step(actions_list)
            next_obs = torch.stack(next_obs, dim=1)
            rewards = torch.stack(rewards, dim=1)

            # 存储转移
            if args.algo == "cppo":
                # CPPO使用全局状态和全局奖励
                state = obs.reshape(args.num_envs, -1)
                joint_action = actions.reshape(args.num_envs, -1)
                global_reward = rewards.mean(dim=1)  # 平均奖励作为全局奖励
                agent.store_transition(
                    state, joint_action, global_reward, dones, log_probs, values
                )
            elif args.algo == "mappo":
                # MAPPO使用全局状态但分布式动作
                state = obs.reshape(args.num_envs, -1)
                global_reward = rewards.mean(dim=1)
                agent.store_transition(
                    obs, state, actions, global_reward, dones, log_probs, values
                )
            elif args.algo in ["ippo", "ippoac"]:
                # IPPO和IPPO_AC完全分布式
                agent.store_transition(obs, actions, rewards, dones, log_probs, values)

            # 更新统计
            episode_rewards += rewards.mean(dim=1)
            episode_lengths += 1

            # 处理episode结束
            if dones.any():
                done_indices = dones.nonzero(as_tuple=False).squeeze(-1)
                for idx in done_indices:
                    logger.log(
                        f"Episode结束 - 步数: {total_steps}, 奖励: {episode_rewards[idx].item():.2f}, 长度: {episode_lengths[idx].item()}"
                    )
                episode_rewards[done_indices] = 0
                episode_lengths[done_indices] = 0

            obs = next_obs
            total_steps += args.num_envs

        # 更新策略
        train_info = agent.update(obs)
        num_updates += 1

        # 记录训练信息
        if num_updates % args.log_interval == 0:
            logger.log(
                f"更新 {num_updates}/{args.total_steps // args.rollout_steps} - "
                f"Actor Loss: {train_info['actor_loss']:.4f}, "
                f"Critic Loss: {train_info['critic_loss']:.4f}, "
                f"Entropy: {train_info['entropy']:.4f}"
            )

            logger.log_metrics(total_steps, train_info)

        # 保存模型
        if num_updates % args.save_interval == 0:
            save_path = os.path.join(log_dir, f"model_{num_updates}.pt")
            agent.save(save_path)
            logger.log(f"保存模型到 {save_path}")

        # 评估
        if num_updates % args.eval_interval == 0:
            eval_rewards = evaluate(env, agent, args.algo, args.eval_episodes, device)
            logger.log(
                f"评估 {args.eval_episodes} episodes - 平均奖励: {eval_rewards:.2f}"
            )

    # 保存最终模型
    final_path = os.path.join(log_dir, "model_final.pt")
    agent.save(final_path)
    logger.log(f"训练完成，保存最终模型到 {final_path}")

    # 保存数据指标
    logger.save_metrics()


def evaluate(env, agent, algo, num_episodes, device, max_steps=200):
    """
    评估函数
    Args:
        max_steps: 每个episode的最大步数，防止无限循环
    """
    total_rewards = []

    for _ in range(num_episodes):
        obs = env.reset()
        if isinstance(obs, list):
            obs = torch.stack(obs, dim=1)
        episode_reward = 0
        done = False
        step_count = 0

        while not done and step_count < max_steps:
            if algo == "cppo":
                actions, _, _ = agent.select_action(obs, deterministic=True)
                actions_list = [actions[:, i, :] for i in range(env.n_agents)]
            else:
                actions, _, _ = agent.select_action(obs, deterministic=True)
                actions_list = [actions[:, i, :] for i in range(env.n_agents)]

            next_obs, rewards, dones, _ = env.step(actions_list)
            if isinstance(next_obs, list):
                obs = torch.stack(next_obs, dim=1)
            else:
                obs = next_obs
            if isinstance(rewards, list):
                rewards = torch.stack(rewards, dim=1)
            episode_reward += rewards.mean().item()
            done = dones.any().item()
            step_count += 1

        total_rewards.append(episode_reward)

    return np.mean(total_rewards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练MARL算法")

    # 环境参数
    parser.add_argument("--scenario", type=str, default="transport", help="场景名称")
    parser.add_argument("--n_agents", type=int, default=4, help="智能体数量")
    parser.add_argument(
        "--n_packages", type=int, default=1, help="箱子数量（仅transport）"
    )
    parser.add_argument("--num_envs", type=int, default=32, help="并行环境数量")

    # 算法参数
    parser.add_argument(
        "--algo",
        type=str,
        default="ippo",
        choices=["cppo", "mappo", "ippo", "ippoac"],
        help="算法类型",
    )
    parser.add_argument(
        "--use_attention",
        action="store_true",
        default=True,
        help="使用注意力机制（仅ippoac）",
    )
    parser.add_argument(
        "--use_communication",
        action="store_true",
        default=True,
        help="使用通信模块（仅ippoac）",
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="学习率")
    parser.add_argument("--gamma", type=float, default=0.99, help="折扣因子")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip_epsilon", type=float, default=0.2, help="PPO裁剪参数")
    parser.add_argument("--ppo_epochs", type=int, default=10, help="PPO更新轮数")
    parser.add_argument("--batch_size", type=int, default=256, help="批量大小")

    # 训练参数
    parser.add_argument("--total_steps", type=int, default=10000000, help="总训练步数")
    parser.add_argument(
        "--rollout_steps", type=int, default=128, help="每次rollout步数"
    )
    parser.add_argument("--log_interval", type=int, default=10, help="日志记录间隔")
    parser.add_argument("--save_interval", type=int, default=100, help="模型保存间隔")
    parser.add_argument("--eval_interval", type=int, default=50, help="评估间隔")
    parser.add_argument("--eval_episodes", type=int, default=10, help="评估episode数")

    # 其他参数
    parser.add_argument("--cuda", action="store_true", default=True, help="使用CUDA")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--log_dir", type=str, default="./logs", help="日志目录")

    args = parser.parse_args()

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 开始训练
    train(args)
