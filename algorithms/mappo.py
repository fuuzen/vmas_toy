"""
MAPPO (Multi-Agent PPO) Implementation
多智能体PPO - 集中式Critic，分布式Actor

核心思想:
- 每个智能体有独立的Actor，基于局部观察决策
- 共享一个Critic，使用全局状态评估价值
- 参数共享：所有智能体共享Actor和Critic参数
- 适合需要协调但保持分布式决策的任务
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


class MAPPOActor(nn.Module):
    """
    MAPPO Actor网络
    输入: 单个智能体的局部观察 [batch, obs_dim]
    输出: 该智能体的动作均值和标准差 [batch, action_dim]
    """

    def __init__(
        self, obs_dim: int, action_dim: int, hidden_dims: List[int] = [256, 256]
    ):
        super().__init__()
        self.action_dim = action_dim

        # 均值网络
        self.mean_net = MLPNetwork(obs_dim, hidden_dims, action_dim)

        # 标准差参数（可学习）
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs):
        """
        Args:
            obs: [batch, obs_dim] 局部观察
        Returns:
            mean: [batch, action_dim] 动作均值
            std: [batch, action_dim] 动作标准差
        """
        mean = self.mean_net(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std

    def get_action(self, obs, deterministic=False):
        """
        采样动作
        Args:
            obs: [batch, obs_dim]
            deterministic: 是否使用确定性策略
        Returns:
            action: [batch, action_dim]
            log_prob: [batch]
        """
        mean, std = self.forward(obs)

        if deterministic:
            return mean, None

        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)

        return action, log_prob

    def evaluate_actions(self, obs, action):
        """
        评估动作的对数概率和熵
        Args:
            obs: [batch, obs_dim]
            action: [batch, action_dim]
        Returns:
            log_prob: [batch]
            entropy: [batch]
        """
        mean, std = self.forward(obs)
        dist = Normal(mean, std)

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return log_prob, entropy


class MAPPOCritic(nn.Module):
    """
    MAPPO Critic网络（集中式）
    输入: 全局状态 [batch, state_dim]
    输出: 状态价值 [batch, 1]
    """

    def __init__(self, state_dim: int, hidden_dims: List[int] = [256, 256]):
        super().__init__()
        self.value_net = MLPNetwork(state_dim, hidden_dims, 1)

    def forward(self, state):
        """
        Args:
            state: [batch, state_dim] 全局状态
        Returns:
            value: [batch, 1]
        """
        return self.value_net(state)


class RolloutBuffer:
    """经验回放缓冲区"""

    def __init__(self):
        self.obs = []
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []

    def add(self, obs, state, action, reward, done, log_prob, value):
        self.obs.append(obs)
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear(self):
        self.obs.clear()
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()

    def get(self):
        """返回所有数据的张量"""
        return {
            "obs": torch.stack(self.obs),
            "states": torch.stack(self.states),
            "actions": torch.stack(self.actions),
            "rewards": torch.stack(self.rewards),
            "dones": torch.stack(self.dones),
            "log_probs": torch.stack(self.log_probs),
            "values": torch.stack(self.values),
        }


class MAPPO:
    """
    MAPPO算法实现

    参数:
        n_agents: 智能体数量
        obs_dim: 单个智能体观察维度
        state_dim: 全局状态维度（通常是n_agents * obs_dim）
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
        state_dim: int,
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
        self.state_dim = state_dim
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

        # 创建网络（参数共享）
        self.actor = MAPPOActor(obs_dim, action_dim).to(self.device)
        self.critic = MAPPOCritic(state_dim).to(self.device)

        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        # 经验缓冲区
        self.buffer = RolloutBuffer()

    def select_action(self, obs: torch.Tensor, deterministic: bool = False):
        num_envs = obs.shape[0]
        state = obs.reshape(num_envs, -1)

        with torch.no_grad():
            actions_list = []
            log_probs_list = []

            for i in range(self.n_agents):
                agent_obs = obs[:, i, :]
                action, log_prob = self.actor.get_action(agent_obs, deterministic)
                action = torch.clamp(action, -0.99, 0.99)
                actions_list.append(action)
                if log_prob is not None:
                    log_probs_list.append(log_prob)
                else:
                    log_probs_list.append(torch.zeros(num_envs, device=action.device))

            actions = torch.stack(actions_list, dim=1)
            log_probs = torch.stack(log_probs_list, dim=1)
            value = self.critic(state)

        return actions, log_probs, value

    def store_transition(self, obs, state, action, reward, done, log_prob, value):
        """存储转移"""
        self.buffer.add(obs, state, action, reward, done, log_prob, value)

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
        obs = data["obs"]  # [T, num_envs, n_agents, obs_dim]
        states = data["states"]  # [T, num_envs, state_dim]
        actions = data["actions"]  # [T, num_envs, n_agents, action_dim]
        rewards = data["rewards"]  # [T, num_envs]
        dones = data["dones"]  # [T, num_envs]
        old_log_probs = data["log_probs"]  # [T, num_envs, n_agents]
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
        T, num_envs = obs.shape[0], obs.shape[1]
        obs = obs.reshape(
            -1, self.n_agents, self.obs_dim
        )  # [T*num_envs, n_agents, obs_dim]
        states = states.reshape(-1, self.state_dim)  # [T*num_envs, state_dim]
        actions = actions.reshape(
            -1, self.n_agents, self.action_dim
        )  # [T*num_envs, n_agents, action_dim]
        old_log_probs = old_log_probs.reshape(
            -1, self.n_agents
        )  # [T*num_envs, n_agents]
        advantages = advantages.reshape(-1)  # [T*num_envs]
        returns = returns.reshape(-1)  # [T*num_envs]

        # 多轮更新
        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0

        for _ in range(self.epochs):
            # 随机打乱数据
            indices = torch.randperm(obs.shape[0])

            # 小批量更新
            for start in range(0, obs.shape[0], self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]

                batch_obs = obs[batch_indices]  # [batch, n_agents, obs_dim]
                batch_states = states[batch_indices]  # [batch, state_dim]
                batch_actions = actions[batch_indices]  # [batch, n_agents, action_dim]
                batch_old_log_probs = old_log_probs[batch_indices]  # [batch, n_agents]
                batch_advantages = advantages[batch_indices]  # [batch]
                batch_returns = returns[batch_indices]  # [batch]

                # 评估每个智能体的动作
                log_probs_list = []
                entropy_list = []

                for i in range(self.n_agents):
                    agent_obs = batch_obs[:, i, :]  # [batch, obs_dim]
                    agent_action = batch_actions[:, i, :]  # [batch, action_dim]
                    log_prob, entropy = self.actor.evaluate_actions(
                        agent_obs, agent_action
                    )
                    log_probs_list.append(log_prob)
                    entropy_list.append(entropy)

                log_probs = torch.stack(log_probs_list, dim=1)  # [batch, n_agents]
                entropy = torch.stack(entropy_list, dim=1).mean(dim=1)  # [batch]

                # 计算比率（对所有智能体求和）
                ratio = torch.exp(log_probs - batch_old_log_probs).mean(
                    dim=1
                )  # [batch]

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
        num_updates = self.epochs * (obs.shape[0] // self.batch_size)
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
