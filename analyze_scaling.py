"""
分析智能体数量对性能的影响
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
from glob import glob


def load_metrics(log_dir):
    """加载训练指标"""
    metrics_file = os.path.join(log_dir, 'metrics.json')
    if not os.path.exists(metrics_file):
        return None
    
    with open(metrics_file, 'r') as f:
        metrics = json.load(f)
    
    return metrics


def extract_n_agents_from_path(path):
    """从路径中提取智能体数量"""
    # 假设路径格式为 .../ippo_transport_n_agents_X_timestamp/
    import re
    match = re.search(r'n_agents[_-](\d+)', path)
    if match:
        return int(match.group(1))
    return None


def analyze_scaling(base_dir, output_dir='./plots'):
    """分析智能体数量的影响"""
    
    # 查找所有实验运行
    pattern = os.path.join(base_dir, '*')
    runs = glob(pattern)
    
    # 按智能体数量分组
    results = {}
    
    for run in runs:
        n_agents = extract_n_agents_from_path(run)
        if n_agents is None:
            continue
        
        metrics = load_metrics(run)
        if metrics is None:
            continue
        
        if n_agents not in results:
            results[n_agents] = []
        
        results[n_agents].append(metrics)
    
    if not results:
        print("错误: 未找到任何实验结果")
        return
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 分析结果
    n_agents_list = sorted(results.keys())
    
    # 1. 最终性能对比
    final_rewards = []
    final_actor_loss = []
    final_critic_loss = []
    convergence_steps = []
    
    for n_agents in n_agents_list:
        runs = results[n_agents]
        
        # 计算平均最终奖励（最后100个点）
        avg_final_reward = []
        avg_final_actor_loss = []
        avg_final_critic_loss = []
        avg_convergence = []
        
        for metrics in runs:
            if len(metrics) < 100:
                continue
            
            # 最终性能
            final_100 = metrics[-100:]
            avg_final_actor_loss.append(np.mean([m['actor_loss'] for m in final_100]))
            avg_final_critic_loss.append(np.mean([m['critic_loss'] for m in final_100]))
            
            # 收敛步数（Actor Loss降到某个阈值）
            threshold = 0.1
            for i, m in enumerate(metrics):
                if m['actor_loss'] < threshold:
                    avg_convergence.append(m['step'])
                    break
        
        final_actor_loss.append(np.mean(avg_final_actor_loss) if avg_final_actor_loss else 0)
        final_critic_loss.append(np.mean(avg_final_critic_loss) if avg_final_critic_loss else 0)
        convergence_steps.append(np.mean(avg_convergence) if avg_convergence else 0)
    
    # 绘图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 最终Actor Loss vs 智能体数量
    axes[0, 0].plot(n_agents_list, final_actor_loss, 'o-', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel('Number of Agents', fontsize=12)
    axes[0, 0].set_ylabel('Final Actor Loss', fontsize=12)
    axes[0, 0].set_title('Final Performance vs Number of Agents', fontsize=14)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 最终Critic Loss vs 智能体数量
    axes[0, 1].plot(n_agents_list, final_critic_loss, 'o-', linewidth=2, markersize=8, color='orange')
    axes[0, 1].set_xlabel('Number of Agents', fontsize=12)
    axes[0, 1].set_ylabel('Final Critic Loss', fontsize=12)
    axes[0, 1].set_title('Value Estimation vs Number of Agents', fontsize=14)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 收敛步数 vs 智能体数量
    axes[1, 0].plot(n_agents_list, convergence_steps, 'o-', linewidth=2, markersize=8, color='green')
    axes[1, 0].set_xlabel('Number of Agents', fontsize=12)
    axes[1, 0].set_ylabel('Convergence Steps', fontsize=12)
    axes[1, 0].set_title('Sample Efficiency vs Number of Agents', fontsize=14)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 训练曲线对比
    for n_agents in n_agents_list:
        runs = results[n_agents]
        for metrics in runs:
            steps = [m['step'] for m in metrics]
            actor_loss = [m['actor_loss'] for m in metrics]
            axes[1, 1].plot(steps, actor_loss, label=f'{n_agents} agents', alpha=0.7)
    
    axes[1, 1].set_xlabel('Training Steps', fontsize=12)
    axes[1, 1].set_ylabel('Actor Loss', fontsize=12)
    axes[1, 1].set_title('Training Curves Comparison', fontsize=14)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'agent_scaling_analysis.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"保存分析图到 {save_path}")
    plt.close()
    
    # 打印统计信息
    print("\n智能体数量影响分析:")
    print("=" * 60)
    print(f"{'N_Agents':<12} {'Final Actor Loss':<20} {'Convergence Steps':<20}")
    print("-" * 60)
    for i, n_agents in enumerate(n_agents_list):
        print(f"{n_agents:<12} {final_actor_loss[i]:<20.4f} {convergence_steps[i]:<20.0f}")
    print("=" * 60)
    
    # 分析趋势
    print("\n关键发现:")
    
    # 最优智能体数量
    best_idx = np.argmin(final_actor_loss)
    print(f"1. 最优智能体数量: {n_agents_list[best_idx]} (最低Actor Loss: {final_actor_loss[best_idx]:.4f})")
    
    # 收敛速度
    if convergence_steps:
        fastest_idx = np.argmin([s for s in convergence_steps if s > 0])
        print(f"2. 最快收敛: {n_agents_list[fastest_idx]} 个智能体 ({convergence_steps[fastest_idx]:.0f} steps)")
    
    # 可扩展性
    if len(n_agents_list) >= 3:
        loss_increase = (final_actor_loss[-1] - final_actor_loss[0]) / final_actor_loss[0] * 100
        print(f"3. 可扩展性: 从 {n_agents_list[0]} 到 {n_agents_list[-1]} 个智能体，性能变化 {loss_increase:+.1f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='分析智能体数量影响')
    parser.add_argument('--log_dir', type=str, default='./logs/agent_scaling', help='实验日志目录')
    parser.add_argument('--output_dir', type=str, default='./plots', help='输出目录')
    
    args = parser.parse_args()
    
    analyze_scaling(args.log_dir, args.output_dir)
