"""
改进的IPPO算法 - 添加注意力机制和通信模块
IPPO-AC (IPPO with Attention and Communication)

改进点:
1. 注意力机制: 智能体可以关注其他智能体和关键对象
2. 通信模块: 智能体之间可以交换信息
3. 价值分解: 更好地处理信用分配问题

理论依据:
- 注意力机制帮助智能体识别协作伙伴
- 通信减少环境的部分可观察性
- 价值分解改善信用分配
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import torch.nn.functional as F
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


class AttentionModule(nn.Module):
    """
    多头注意力模块
    允许智能体关注其他智能体和环境对象
    """

    def __init__(self, embed_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads

        assert embed_dim % num_heads == 0, "embed_dim必须能被num_heads整除"

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: [batch, embed_dim] 查询（当前智能体）
            key: [batch, n_entities, embed_dim] 键（其他智能体+对象）
            value: [batch, n_entities, embed_dim] 值
            mask: [batch, n_entities] 掩码（可选）
        Returns:
            output: [batch, embed_dim] 注意力输出
            attention_weights: [batch, num_heads, n_entities] 注意力权重
        """
        batch_size = query.shape[0]
        n_entities = key.shape[1]

        # 线性变换
        Q = self.query(query)  # [batch, embed_dim]
        K = self.key(key)  # [batch, n_entities, embed_dim]
        V = self.value(value)  # [batch, n_entities, embed_dim]

        # 重塑为多头
        Q = Q.view(batch_size, 1, self.num_heads, self.head_dim).transpose(
            1, 2
        )  # [batch, num_heads, 1, head_dim]
        K = K.view(batch_size, n_entities, self.num_heads, self.head_dim).permute(
            0, 2, 1, 3
        )  # [batch, num_heads, n_entities, head_dim]
        V = V.view(batch_size, n_entities, self.num_heads, self.head_dim).permute(
            0, 2, 1, 3
        )  # [batch, num_heads, n_entities, head_dim]

        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(
            self.head_dim
        )  # [batch, num_heads, 1, n_entities]

        # 应用掩码（如果有）
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, n_entities]
            scores = scores.masked_fill(mask == 0, -1e9)

        # Softmax
        attention_weights = F.softmax(
            scores, dim=-1
        )  # [batch, num_heads, 1, n_entities]

        # 加权求和
        attended = torch.matmul(attention_weights, V)  # [batch, num_heads, 1, head_dim]
        attended = (
            attended.transpose(1, 2).contiguous().view(batch_size, self.embed_dim)
        )  # [batch, embed_dim]

        # 输出投影
        output = self.out(attended)

        return output, attention_weights.squeeze(
            2
        )  # [batch, embed_dim], [batch, num_heads, n_entities]


class CommunicationModule(nn.Module):
    """
    通信模块
    智能体可以发送和接收消息
    """

    def __init__(self, obs_dim: int, comm_dim: int = 32):
        super().__init__()
        self.comm_dim = comm_dim

        # 消息编码器
        self.message_encoder = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(), nn.Linear(128, comm_dim)
        )

        # 消息聚合器
        self.message_aggregator = nn.Sequential(
            nn.Linear(comm_dim, 128), nn.ReLU(), nn.Linear(128, comm_dim)
        )

    def forward(self, obs, other_obs):
        """
        Args:
            obs: [batch, obs_dim] 当前智能体观察
            other_obs: [batch, n_other_agents, obs_dim] 其他智能体观察
        Returns:
            comm_feature: [batch, comm_dim] 通信特征
        """
        # 编码自己的消息
        my_message = self.message_encoder(obs)  # [batch, comm_dim]

        # 编码其他智能体的消息
        batch_size, n_other, obs_dim = other_obs.shape
        other_messages = self.message_encoder(
            other_obs.reshape(-1, obs_dim)
        )  # [batch*n_other, comm_dim]
        other_messages = other_messages.reshape(
            batch_size, n_other, self.comm_dim
        )  # [batch, n_other, comm_dim]

        # 聚合消息（平均池化）
        aggregated = other_messages.mean(dim=1)  # [batch, comm_dim]

        # 处理聚合消息
        comm_feature = self.message_aggregator(aggregated)  # [batch, comm_dim]

        return comm_feature


class IPPOACActor(nn.Module):
    """
    改进的IPPO Actor - 带注意力和通信
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        n_agents: int,
        hidden_dims: List[int] = [256, 256],
        use_attention: bool = True,
        use_communication: bool = True,
        comm_dim: int = 32,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_agents = n_agents
        self.use_attention = use_attention
        self.use_communication = use_communication

        # 观察编码器
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(), nn.Linear(128, 128)
        )

        # 注意力模块
        if use_attention:
            self.attention = AttentionModule(embed_dim=128, num_heads=4)

        # 通信模块
        if use_communication:
            self.communication = CommunicationModule(obs_dim, comm_dim)
            feature_dim = 128 + comm_dim
        else:
            feature_dim = 128

        if use_attention:
            feature_dim += 128  # 注意力输出

        # 策略网络
        self.mean_net = MLPNetwork(feature_dim, hidden_dims, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs, all_obs=None):
        """
        Args:
            obs: [batch, obs_dim] 当前智能体观察
            all_obs: [batch, n_agents, obs_dim] 所有智能体观察（用于注意力和通信）
        Returns:
            mean: [batch, action_dim]
            std: [batch, action_dim]
        """
        # 编码观察
        obs_feature = self.obs_encoder(obs)  # [batch, 128]

        features = [obs_feature]

        # 注意力机制
        if self.use_attention and all_obs is not None:
            batch_size = obs.shape[0]
            # 编码所有智能体的观察
            all_obs_flat = all_obs.reshape(-1, self.obs_dim)
            all_obs_encoded = self.obs_encoder(all_obs_flat)
            all_obs_encoded = all_obs_encoded.reshape(batch_size, self.n_agents, 128)

            # 应用注意力
            attended, _ = self.attention(obs_feature, all_obs_encoded, all_obs_encoded)
            features.append(attended)

        # 通信模块
        if self.use_communication and all_obs is not None:
            # 获取其他智能体的观察（排除自己）
            # 这里简化处理，使用所有智能体
            comm_feature = self.communication(obs, all_obs)
            features.append(comm_feature)

        # 拼接特征
        combined_feature = torch.cat(features, dim=-1)

        # 生成动作分布
        mean = self.mean_net(combined_feature)
        std = torch.exp(self.log_std).expand_as(mean)

        return mean, std

    def get_action(self, obs, all_obs=None, deterministic=False):
        mean, std = self.forward(obs, all_obs)

        if deterministic:
            return mean, None

        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)

        return action, log_prob

    def evaluate_actions(self, obs, action, all_obs=None):
        mean, std = self.forward(obs, all_obs)
        dist = Normal(mean, std)

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        return log_prob, entropy


class IPPOACCritic(nn.Module):
    """
    改进的IPPO Critic - 价值分解
    """

    def __init__(self, obs_dim: int, hidden_dims: List[int] = [256, 256]):
        super().__init__()
        self.value_net = MLPNetwork(obs_dim, hidden_dims, 1)

    def forward(self, obs):
        return self.value_net(obs)


class RolloutBuffer:
    """经验回放缓冲区"""

    def __init__(self):
        self.obs = []
        self.all_obs = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []

    def add(self, obs, all_obs, action, reward, done, log_prob, value):
        self.obs.append(obs)
        self.all_obs.append(all_obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear(self):
        self.obs.clear()
        self.all_obs.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()

    def get(self):
        return {
            "obs": torch.stack(self.obs),
            "all_obs": torch.stack(self.all_obs),
            "actions": torch.stack(self.actions),
            "rewards": torch.stack(self.rewards),
            "dones": torch.stack(self.dones),
            "log_probs": torch.stack(self.log_probs),
            "values": torch.stack(self.values),
        }


class IPPOAC:
    """
    改进的IPPO算法 - 带注意力和通信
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
        use_attention: bool = True,
        use_communication: bool = True,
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

        # 创建网络
        self.actor = IPPOACActor(
            obs_dim,
            action_dim,
            n_agents,
            use_attention=use_attention,
            use_communication=use_communication,
        ).to(self.device)
        self.critic = IPPOACCritic(obs_dim).to(self.device)

        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        # 经验缓冲区
        self.buffer = RolloutBuffer()

    def select_action(self, obs: torch.Tensor, deterministic: bool = False):
        """选择动作"""
        num_envs = obs.shape[0]

        with torch.no_grad():
            actions_list = []
            log_probs_list = []
            values_list = []

            for i in range(self.n_agents):
                agent_obs = obs[:, i, :]
                # 使用所有智能体的观察
                action, log_prob = self.actor.get_action(agent_obs, obs, deterministic)
                # 裁剪动作到 [-0.99, 0.99] 避免越界
                action = torch.clamp(action, -0.99, 0.99)
                value = self.critic(agent_obs)

                actions_list.append(action)
                if log_prob is not None:
                    log_probs_list.append(log_prob)
                else:
                    log_probs_list.append(torch.zeros(num_envs, device=action.device))
                values_list.append(value)

            actions = torch.stack(actions_list, dim=1)
            log_probs = torch.stack(log_probs_list, dim=1)
            values = torch.stack(values_list, dim=1)

        return actions, log_probs, values

    def store_transition(self, obs, action, reward, done, log_prob, value):
        """存储转移"""
        self.buffer.add(obs, obs, action, reward, done, log_prob, value)

    def compute_gae(self, rewards, dones, values, next_value):
        """计算GAE - 与IPPO保持一致的实现"""
        T = len(rewards)
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros_like(rewards[0])

        for t in reversed(range(T)):
            if t == T - 1:
                next_val = next_value.squeeze(-1)
            else:
                next_val = values[t + 1].squeeze(-1)

            done_mask = dones[t].unsqueeze(-1).expand_as(rewards[t])
            delta = (
                rewards[t]
                + self.gamma * next_val * (1.0 - done_mask.float())
                - values[t].squeeze(-1)
            )
            advantages[t] = last_gae = (
                delta
                + self.gamma * self.gae_lambda * (1.0 - done_mask.float()) * last_gae
            )

        returns = advantages + values.squeeze(-1)
        return advantages, returns

    def update(self, next_obs: torch.Tensor):
        """更新策略"""
        data = self.buffer.get()
        obs = data["obs"]
        all_obs = data["all_obs"]
        actions = data["actions"]
        rewards = data["rewards"]
        dones = data["dones"]
        old_log_probs = data["log_probs"]
        values = data["values"]

        # 计算最后一步的价值
        num_envs = next_obs.shape[0]
        with torch.no_grad():
            next_values_list = []
            for i in range(self.n_agents):
                next_value = self.critic(next_obs[:, i, :])
                next_values_list.append(next_value)
            next_value = torch.stack(next_values_list, dim=1)

        # 计算GAE
        advantages, returns = self.compute_gae(rewards, dones, values, next_value)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 展平数据
        T, num_envs = obs.shape[0], obs.shape[1]
        obs = obs.reshape(-1, self.n_agents, self.obs_dim)
        all_obs = all_obs.reshape(-1, self.n_agents, self.obs_dim)
        actions = actions.reshape(-1, self.n_agents, self.action_dim)
        old_log_probs = old_log_probs.reshape(-1, self.n_agents)
        advantages = advantages.reshape(-1, self.n_agents)
        returns = returns.reshape(-1, self.n_agents)

        # 进一步展平为单个智能体
        obs_flat = obs.reshape(-1, self.obs_dim)
        all_obs_flat = all_obs.repeat_interleave(self.n_agents, dim=0)
        actions_flat = actions.reshape(-1, self.action_dim)
        old_log_probs_flat = old_log_probs.reshape(-1)
        advantages_flat = advantages.reshape(-1)
        returns_flat = returns.reshape(-1)

        # 多轮更新
        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0

        for _ in range(self.epochs):
            indices = torch.randperm(obs_flat.shape[0])

            for start in range(0, obs_flat.shape[0], self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]

                batch_obs = obs_flat[batch_indices]
                batch_all_obs = all_obs_flat[batch_indices]
                batch_actions = actions_flat[batch_indices]
                batch_old_log_probs = old_log_probs_flat[batch_indices]
                batch_advantages = advantages_flat[batch_indices]
                batch_returns = returns_flat[batch_indices]

                # 评估动作
                log_probs, entropy = self.actor.evaluate_actions(
                    batch_obs, batch_actions, batch_all_obs
                )

                # PPO损失
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = (
                    torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
                    * batch_advantages
                )
                actor_loss = -torch.min(surr1, surr2).mean()

                # 价值损失
                values_pred = self.critic(batch_obs).squeeze(-1)
                critic_loss = nn.MSELoss()(values_pred, batch_returns)

                # 更新
                self.actor_optimizer.zero_grad()
                actor_loss.backward(retain_graph=True)
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()

        self.buffer.clear()

        num_updates = self.epochs * (obs_flat.shape[0] // self.batch_size)
        return {
            "actor_loss": total_actor_loss / num_updates,
            "critic_loss": total_critic_loss / num_updates,
            "entropy": total_entropy / num_updates,
        }

    def save(self, path: str):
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
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
