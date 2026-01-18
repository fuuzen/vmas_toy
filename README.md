# Multi-Agent Reinforcement Learning with VMAS

本项目实现了三种多智能体强化学习算法（CPPO、MAPPO、IPPO）并在 VMAS 的 Transport 场景上进行训练和评估。

还包含了阅读 VMAS 源代码的关键步骤注释。

## 快速开始

### 安装依赖

```bash
# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 安装 PyTorch
pip install torch torchvision torchaudio

# 安装 VMAS
cd VectorizedMultiAgentSimulator
pip install -e .
cd ..

# 安装其他依赖
pip install matplotlib numpy
```

### 训练模型

```bash
# 训练单个算法
python train.py --algo ippo --scenario transport --n_agents 4 --num_envs 32

# 训练 IPPO-AC 算法
python train.py --algo ippoac --scenario transport --n_agents 4 --num_envs 32

# 批量训练所有算法
bash run_all.sh

# 扩展性实验（不同智能体数量）
bash run_scaling_experiments.sh
```

### 可视化结果

```bash
python visualize.py --log_dir ./logs --output_dir ./plots
```

### 监控训练进度

```bash
bash check_progress.sh
```

## 项目结构

```
marl/
├── algorithms/              # 算法实现
│   ├── cppo.py             # 集中式 PPO
│   ├── mappo.py            # 多智能体 PPO
│   ├── ippo.py             # 独立 PPO
│   └── ippoac.py          # IPPO + 注意力 + 通信
├── docs/                    # 详细文档
│   ├── transport_scenario_analysis.md
│   └── ippoac_improvement.md
├── report/                  # LaTeX 学术报告
│   ├── report.tex
│   └── compile.sh
├── VectorizedMultiAgentSimulator/  # VMAS 环境
│   └── VMAS_CODE_ANNOTATIONS.md
├── train.py                 # 主训练脚本
├── visualize.py             # 可视化工具
├── run_all.sh               # 批量训练脚本
├── run_scaling_experiments.sh  # Agent数量扩展实验
├── VMAS.md                  # VMAS 源代码的关键步骤注释
└── README.md                # 本文件
```

## 算法说明

### CPPO (Centralized PPO)
- **核心思想**: 将所有智能体视为一个超智能体
- **输入**: 全局状态（所有智能体观察拼接）
- **输出**: 联合动作（所有智能体动作拼接）
- **优势**: 天然协调，适合紧密协作任务
- **劣势**: 动作空间随智能体数量指数增长

### MAPPO (Multi-Agent PPO)
- **核心思想**: 集中式 Critic + 分布式 Actor
- **Actor 输入**: 局部观察
- **Critic 输入**: 全局状态
- **优势**: 平衡协调和可扩展性
- **劣势**: 需要额外的全局状态表示

### IPPO (Independent PPO)
- **核心思想**: 完全分布式，参数共享
- **输入**: 局部观察
- **输出**: 独立动作
- **优势**: 易于扩展，实现简单
- **劣势**: 缺乏显式协调机制

### IPPO-AC (IPPO with Attention and Communication)
- **核心思想**: 在 IPPO 基础上增加注意力机制和通信模块
- **改进点**:
  1. **注意力机制**: 多头注意力允许智能体关注其他智能体和关键对象，识别协作伙伴
  2. **通信模块**: 智能体之间可以交换编码消息，减少环境的部分可观察性
  3. **价值分解**: 改善多智能体环境中的信用分配问题
- **网络结构**:
  - **Actor**: 观察编码器 → 注意力层 → 通信层 → 策略网络
  - **Critic**: 标准价值网络（与 IPPO 相同）
- **理论依据**:
  - 注意力机制帮助智能体动态识别需要协作的伙伴
  - 通信减少 POMDP 问题，提供隐式的全局信息
  - 保持 IPPO 的可扩展性，同时增强协调能力
- **适用场景**: 需要紧密协作但希望保持分布式架构的任务

## Transport 场景

### 任务描述
- **目标**: 4 个智能体协作推动 1 个重箱子到目标位置
- **挑战**: 箱子质量是智能体的 50 倍，单个智能体无法推动
- **奖励**: 箱子到目标距离减少量 × 100

### 观察空间（每个智能体 11 维）
- 自身位置 [2]
- 自身速度 [2]
- 箱子到目标相对位置 [2]
- 箱子到自己相对位置 [2]
- 箱子速度 [2]
- 箱子是否在目标上 [1]

### 动作空间
- 连续动作 [2]: 2D 力向量，范围 (-1, 1)

### 终止条件
- 箱子到达目标位置（或达到最大步数）

## 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--algo` | ippo | 算法类型 (cppo/mappo/ippo/ippoac) |
| `--scenario` | transport | 场景名称 |
| `--n_agents` | 4 | 智能体数量 |
| `--n_packages` | 1 | 箱子数量（仅 transport） |
| `--num_envs` | 32 | 并行环境数量 |
| `--total_steps` | 10M | 总训练步数 |
| `--rollout_steps` | 128 | 每次 rollout 步数 |
| `--lr` | 3e-4 | 学习率 |
| `--gamma` | 0.99 | 折扣因子 |
| `--gae_lambda` | 0.95 | GAE 参数 |
| `--clip_epsilon` | 0.2 | PPO 裁剪参数 |
| `--ppo_epochs` | 10 | PPO 更新轮数 |
| `--batch_size` | 256 | 批量大小 |
| `--eval_interval` | 50 | 评估间隔（更新次数） |
| `--eval_episodes` | 10 | 评估 episode 数 |

可视化训练曲线

```bash
python visualize.py
```