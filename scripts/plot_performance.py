import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from _bootstrap import REPO_ROOT
from plot_utils import set_style, load_csv

set_style()

def plot_learning_curves(dra_csv, static_csv_list, mlp_csv, output_path="fig1a_learning_curves.png"):
    """Fig 1A: 学习曲线对比"""
    plt.figure(figsize=(6, 4))
    
    # 绘制静态基线（用浅色或虚线）
    for f in static_csv_list:
        df = load_csv(f)
        if not df.empty:
            plt.plot(df['step'], df['val_mae'], color='grey', alpha=0.3, linewidth=1)
            
    # 绘制最佳静态模型 (假设第一个是最佳)
    if static_csv_list:
        best_static = load_csv(static_csv_list[0])
        plt.plot(best_static['step'], best_static['val_mae'], 'b--', label='Best Static TTN')

    # 绘制 MLP
    mlp = load_csv(mlp_csv)
    if not mlp.empty:
        plt.plot(mlp['step'], mlp['val_mae'], 'g:', label='MLP (SIREN)')

    # 绘制 DRA (我们的模型，加粗)
    dra = load_csv(dra_csv)
    if not dra.empty:
        plt.plot(dra['step'], dra['val_mae'], 'r-', linewidth=2, label='DRA-TTN (Ours)')

    plt.yscale('log')
    plt.xlabel('Training Steps')
    plt.ylabel('PDE Validation MAE (log scale)')
    plt.title('Learning Curves Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved {output_path}")

def plot_pareto_frontier(results_summary_csv, output_path="fig2a_pareto.png"):
    """Fig 2A: 参数量 vs 误差 帕累托前沿"""
    # 假设 results_summary_csv 包含列: 'model_name', 'params', 'final_mae', 'type'
    df = pd.read_csv(results_summary_csv)
    
    plt.figure(figsize=(6, 4))
    
    # 分类绘制
    statics = df[df['type'] == 'Static']
    plt.scatter(statics['params'], statics['final_mae'], c='blue', marker='o', label='Static TTN')
    
    mlp = df[df['type'] == 'MLP']
    plt.scatter(mlp['params'], mlp['final_mae'], c='green', marker='s', label='MLP')
    
    dra = df[df['type'] == 'DRA']
    plt.scatter(dra['params'], dra['final_mae'], c='red', marker='*', s=150, label='DRA-TTN')
    
    # 绘制前沿线 (凸包下界)
    # 简单的做法是按 params 排序，连接那些 mae 随 params 增加而减小的点
    sorted_df = df.sort_values('params')
    current_min = float('inf')
    frontier_x, frontier_y = [], []
    for _, row in sorted_df.iterrows():
        if row['final_mae'] < current_min:
            current_min = row['final_mae']
            frontier_x.append(row['params'])
            frontier_y.append(row['final_mae'])
            
    plt.plot(frontier_x, frontier_y, 'k--', alpha=0.5, label='Pareto Frontier')

    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Number of Parameters (log)')
    plt.ylabel('Final MAE (log)')
    plt.title('Parameter-Efficiency Frontier')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved {output_path}")

# 示例调用 (你需要准备好对应的 CSV 文件)
# plot_learning_curves('logs/dra/val.csv', ['logs/r32/val.csv'], 'logs/mlp/val.csv')
