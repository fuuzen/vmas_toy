"""
CPPO (Centralized PPO) Implementation
集中式PPO - 所有智能体作为一个超智能体

核心思想:
- 将所有智能体的观察拼接成全局状态
- 将所有智能体的动作拼接成联合动作
- 使用单个Actor-Critic网络
- 适合需要紧密协调的任务
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Dict, List, Tuple


class MLPNetwork(nn.Module):
    """多层感知机网络"""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        activation=nn.Tanh,
    ):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(activation())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class CPPOActor(nn.Module):
    """
    CPPO Actor网络
    输入: 全局状态 [batch, n_agents * obs_dim]
    输出: 所有智能体的动作均值和标准差 [batch, n_agents * action_dim]
    """

    def __init__(
        self, state_dim: int, action_dim: int, hidden_dims: List[int] = [256, 256]
    ):
        super().__init__()
        self.action_dim = action_dim

        # 均值网络
        self.mean_net = MLPNetwork(state_dim, hidden_dims, action_dim)

        # 标准差参数（可学习）
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, state):
        """
        Args:
            state: [batch, state_dim] 全局状态
        Returns:
            mean: [batch, action_dim] 动作均值
            std: [batch, action_dim] 动作标准差
        """
        mean = self.mean_net(state)
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std

    def get_action(self, state, deterministic=False):
        """
        采样动作
        Args:
            state: [batch, state_dim]
            deterministic: 是否使用确定性策略（测试时）
        Returns:
            action: [batch, action_dim]
            log_prob: [batch]
        """
        mean, std = self.forward(state)

        if deterministic:
            return mean, None

        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)

        return action, log_prob

    def evaluate_actions(self, state, action):
        """
        评估动作的对数概率和熵
        Args:
            state: [batch, state_dim]
            action: [batch, action_dim]
        Returns:
            log_prob: [batch]
            entropy: [batch]
        """
        mean, std = self.forward(state)
        dist = Normal(mean, std)

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return log_prob, entropy


class CPPOCritic(nn.Module):
    """
    CPPO Critic网络
    输入: 全局状态 [batch, n_agents * obs_dim]
    输出: 状态价值 [batch, 1]
    """

    def __init__(self, state_dim: int, hidden_dims: List[int] = [256, 256]):
        super().__init__()
        self.value_net = MLPNetwork(state_dim, hidden_dims, 1)

    def forward(self, state):
        """
        Args:
            state: [batch, state_dim]
        Returns:
            value: [batch, 1]
        """
        return self.value_net(state)


class RolloutBuffer:
    """经验回放缓冲区"""

    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []

    def add(self, state, action, reward, done, log_prob, value):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()

    def get(self):
        """返回所有数据的张量"""
        return {
            "states": torch.stack(self.states),
            "actions": torch.stack(self.actions),
            "rewards": torch.stack(self.rewards),
            "dones": torch.stack(self.dones),
            "log_probs": torch.stack(self.log_probs),
            "values": torch.stack(self.values),
        }


class CPPO:
    """
    CPPO算法实现

    参数:
        n_agents: 智能体数量
        obs_dim: 单个智能体观察维度
        action_dim: 单个智能体动作维度
        lr: 学习率
        gamma: 折扣因子
        gae_lambda: GAE参数
        clip_epsilon: PPO裁剪参数
        epochs: 每次更新的训练轮数
        batch_size: 小批量大小
        device: 计算设备
    """

    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        epochs: int = 10,
        batch_size: int = 64,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        device: str = "cuda",
    ):
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.epochs = epochs
        self.batch_size = batch_size
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)

        # 全局状态和动作维度
        self.state_dim = n_agents * obs_dim
        self.joint_action_dim = n_agents * action_dim

        # 创建网络
        self.actor = CPPOActor(self.state_dim, self.joint_action_dim).to(self.device)
        self.critic = CPPOCritic(self.state_dim).to(self.device)

        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        # 经验缓冲区
        self.buffer = RolloutBuffer()

    def select_action(self, obs: torch.Tensor, deterministic: bool = False):
        num_envs = obs.shape[0]
        state = obs.reshape(num_envs, -1)

        with torch.no_grad():
            joint_action, log_prob = self.actor.get_action(state, deterministic)
            joint_action = torch.clamp(joint_action, -0.99, 0.99)
            value = self.critic(state)

        actions = joint_action.reshape(num_envs, self.n_agents, self.action_dim)

        return actions, log_prob, value

    def store_transition(self, state, action, reward, done, log_prob, value):
        """存储转移"""
        self.buffer.add(state, action, reward, done, log_prob, value)

    def compute_gae(self, rewards, dones, values, next_value):
        """
        计算广义优势估计 (GAE)
        Args:
            rewards: [T, num_envs]
            dones: [T, num_envs]
            values: [T, num_envs, 1]
            next_value: [num_envs, 1] 最后一步的价值
        Returns:
            advantages: [T, num_envs]
            returns: [T, num_envs]
        """
        T = rewards.shape[0]
        advantages = torch.zeros_like(rewards)
        last_gae = 0

        for t in reversed(range(T)):
            if t == T - 1:
                next_val = next_value.squeeze(-1)
            else:
                next_val = values[t + 1].squeeze(-1)

            delta = (
                rewards[t]
                + self.gamma * next_val * (1.0 - dones[t].float())
                - values[t].squeeze(-1)
            )
            advantages[t] = last_gae = (
                delta
                + self.gamma * self.gae_lambda * (1.0 - dones[t].float()) * last_gae
            )

        returns = advantages + values.squeeze(-1)

        return advantages, returns

    def update(self, next_obs: torch.Tensor):
        """
        更新策略
        Args:
            next_obs: [num_envs, n_agents, obs_dim] 最后一步的观察
        Returns:
            info: 训练信息字典
        """
        # 获取缓冲区数据
        data = self.buffer.get()
        states = data["states"]  # [T, num_envs, state_dim]
        actions = data["actions"]  # [T, num_envs, joint_action_dim]
        rewards = data["rewards"]  # [T, num_envs]
        dones = data["dones"]  # [T, num_envs]
        old_log_probs = data["log_probs"]  # [T, num_envs]
        values = data["values"]  # [T, num_envs, 1]

        # 计算最后一步的价值
        num_envs = next_obs.shape[0]
        next_state = next_obs.reshape(num_envs, -1)
        with torch.no_grad():
            next_value = self.critic(next_state)

        # 计算GAE
        advantages, returns = self.compute_gae(rewards, dones, values, next_value)

        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 展平数据用于训练
        T, num_envs = states.shape[0], states.shape[1]
        states = states.reshape(-1, self.state_dim)
        actions = actions.reshape(-1, self.joint_action_dim)
        old_log_probs = old_log_probs.reshape(-1)
        advantages = advantages.reshape(-1)
        returns = returns.reshape(-1)

        # 多轮更新
        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0

        for _ in range(self.epochs):
            # 随机打乱数据
            indices = torch.randperm(states.shape[0])

            # 小批量更新
            for start in range(0, states.shape[0], self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]

                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # 评估动作
                log_probs, entropy = self.actor.evaluate_actions(
                    batch_states, batch_actions
                )

                # 计算比率
                ratio = torch.exp(log_probs - batch_old_log_probs)

                # PPO裁剪目标
                surr1 = ratio * batch_advantages
                surr2 = (
                    torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
                    * batch_advantages
                )
                actor_loss = -torch.min(surr1, surr2).mean()

                # 价值损失
                values_pred = self.critic(batch_states).squeeze(-1)
                critic_loss = nn.MSELoss()(values_pred, batch_returns)

                # 总损失
                loss = (
                    actor_loss
                    + self.value_coef * critic_loss
                    - self.entropy_coef * entropy.mean()
                )

                # 更新Actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward(retain_graph=True)
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()

                # 更新Critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()

        # 清空缓冲区
        self.buffer.clear()

        # 返回训练信息
        num_updates = self.epochs * (states.shape[0] // self.batch_size)
        return {
            "actor_loss": total_actor_loss / num_updates,
            "critic_loss": total_critic_loss / num_updates,
            "entropy": total_entropy / num_updates,
        }

    def save(self, path: str):
        """保存模型"""
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
            },
            path,
        )

    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
