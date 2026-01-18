"""
可视化训练结果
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


def plot_training_curves(log_dirs, labels, save_dir='.'):
    """绘制训练曲线"""
    for log_dir, label in zip(log_dirs, labels):
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        metrics = load_metrics(log_dir)
        if metrics is None:
            print(f"警告: 无法加载 {log_dir} 的指标")
            continue
        
        steps = [m['step'] for m in metrics]
        actor_loss = [m['actor_loss'] for m in metrics]
        critic_loss = [m['critic_loss'] for m in metrics]
        entropy = [m['entropy'] for m in metrics]
        
        # Actor Loss
        axes[0, 0].plot(steps, actor_loss, label=label, alpha=0.7)
        axes[0, 0].set_xlabel('Steps')
        axes[0, 0].set_ylabel('Actor Loss')
        axes[0, 0].set_title('Actor Loss over Training')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Critic Loss
        axes[0, 1].plot(steps, critic_loss, label=label, alpha=0.7)
        axes[0, 1].set_xlabel('Steps')
        axes[0, 1].set_ylabel('Critic Loss')
        axes[0, 1].set_title('Critic Loss over Training')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Entropy
        axes[1, 0].plot(steps, entropy, label=label, alpha=0.7)
        axes[1, 0].set_xlabel('Steps')
        axes[1, 0].set_ylabel('Entropy')
        axes[1, 0].set_title('Policy Entropy over Training')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 移除空白子图
        fig.delaxes(axes[1, 1])
        
        save_path = os.path.join(save_dir, f"{os.path.basename(log_dir)}_training_curves.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"保存训练曲线到 {save_path}")
        plt.close()
    


def plot_comparison(log_dirs, labels, save_dir='.'):
    """绘制算法对比图"""
    for log_dir, label in zip(log_dirs, labels):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        all_actor_loss = []
        all_critic_loss = []
        all_entropy = []
        metrics = load_metrics(log_dir)
        if metrics is None:
            continue
        
        actor_loss = [m['actor_loss'] for m in metrics]
        critic_loss = [m['critic_loss'] for m in metrics]
        entropy = [m['entropy'] for m in metrics]
        
        all_actor_loss.append(actor_loss[-100:])  # 最后100个点
        all_critic_loss.append(critic_loss[-100:])
        all_entropy.append(entropy[-100:])
    
        # Actor Loss对比
        axes[0].boxplot(all_actor_loss, tick_labels=labels)
        axes[0].set_ylabel('Actor Loss')
        axes[0].set_title('Final Actor Loss Comparison')
        axes[0].grid(True, alpha=0.3)
        
        # Critic Loss对比
        axes[1].boxplot(all_critic_loss, tick_labels=labels)
        axes[1].set_ylabel('Critic Loss')
        axes[1].set_title('Final Critic Loss Comparison')
        axes[1].grid(True, alpha=0.3)
        
        # Entropy对比
        axes[2].boxplot(all_entropy, tick_labels=labels)
        axes[2].set_ylabel('Entropy')
        axes[2].set_title('Final Entropy Comparison')
        axes[2].grid(True, alpha=0.3)

        save_path = os.path.join(save_dir, f"{os.path.basename(log_dir)}_comparison.png")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"保存对比图到 {save_path}")
        plt.close()


def find_latest_runs(base_dir, algos=['cppo', 'mappo', 'ippo', 'ippoac']):
    """查找最新的训练运行"""
    log_dirs = []
    labels = []
    
    for algo in algos:
        pattern = os.path.join(base_dir, f"{algo}_*")
        runs = glob(pattern)
        if runs:
            latest_run = max(runs, key=os.path.getmtime)
            log_dirs.append(latest_run)
            labels.append(algo.upper())
            print(f"找到 {algo.upper()} 运行: {latest_run}")
        else:
            print(f"警告: 未找到 {algo.upper()} 的运行")
    
    return log_dirs, labels


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='可视化训练结果')
    parser.add_argument('--log_dir', type=str, default='./logs', help='日志基础目录')
    parser.add_argument('--output_dir', type=str, default='./plots', help='输出目录')
    parser.add_argument('--algos', nargs='+', default=['cppo', 'mappo', 'ippo', 'ippoac'], help='要对比的算法')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 查找最新的运行
    log_dirs, labels = find_latest_runs(args.log_dir, args.algos)
    
    if not log_dirs:
        print("错误: 未找到任何训练运行")
        exit(1)
    
    # 绘制训练曲线
    plot_training_curves(
        log_dirs, 
        labels, 
        save_dir=args.output_dir
    )
    
    # 绘制对比图
    plot_comparison(
        log_dirs, 
        labels, 
        save_dir=args.output_dir
    )
    
    print("可视化完成！")
