import os
import re
import glob
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 设置绘图风格
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'lines.linewidth': 1.5,
    'savefig.bbox': 'tight'
})

# 定义日志解析正则表达式
pat_val = re.compile(
    r"\[\s*VAL\]\s*step=\s*(?P<step>\d+)\s*PDE_MAE=(?P<mae>[+-]?\d+(?:\.\d+)?e[+-]?\d+|\d+\.\d+|\d+)"
)
pat_train = re.compile(
    r"\[(?P<phase>coarse|fine)\]\s*step=\s*(?P<step>\d+).*?bc_mae=(?P<bc>[+-]?\d+(?:\.\d+)?e[+-]?\d+|\d+\.\d+|\d+)"
)

def parse_log_file(log_path):
    """从 log.txt 中提取 step, val_mae, bc_mae"""
    steps, maes = [], []
    bc_steps, bc_maes = [], []
    
    if not os.path.exists(log_path):
        print(f"Warning: {log_path} not found.")
        return pd.DataFrame(), pd.DataFrame()

    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            m_val = pat_val.search(line)
            if m_val:
                steps.append(int(m_val.group("step")))
                maes.append(float(m_val.group("mae")))
            m_train = pat_train.search(line)
            if m_train:
                bc_steps.append(int(m_train.group("step")))
                bc_maes.append(float(m_train.group("bc")))

    df_val = pd.DataFrame({'step': steps, 'val_mae': maes}).sort_values('step')
    df_bc = pd.DataFrame({'step': bc_steps, 'bc_mae': bc_maes}).sort_values('step')
    return df_val, df_bc

def auto_find_log(folder_name):
    """自动查找 logs/folder_name 下的日志文件"""
    base_dir = os.path.join("logs", folder_name)
    if not os.path.exists(base_dir):
        # 尝试在当前目录直接找（兼容性）
        if os.path.exists(folder_name): base_dir = folder_name
        else: return None

    candidates = [f"{folder_name}_log.txt", "log.txt"]
    for fname in candidates:
        full_path = os.path.join(base_dir, fname)
        if os.path.exists(full_path): return full_path

    txt_files = glob.glob(os.path.join(base_dir, "*.txt"))
    if txt_files: return txt_files[0]
    return None

def auto_find_log(folder_name):
    """自动查找 logs/folder_name 下的日志文件"""
    base_dir = os.path.join("logs", folder_name)
    
    # 1. 检查目录是否存在
    if not os.path.exists(base_dir):
        print(f"[Warning] 目录不存在: {base_dir}")
        return None

    # 2. 优先找特定命名的 log，或者是 log.txt
    candidates = [
        f"{folder_name}_log.txt",  # 如 DRA_final_log.txt
        "log.txt",                 # 或者是简单的 log.txt
    ]
    for fname in candidates:
        full_path = os.path.join(base_dir, fname)
        if os.path.exists(full_path):
            return full_path

    # 3. 如果都找不到，就找该目录下任意一个 .txt 文件
    txt_files = glob.glob(os.path.join(base_dir, "*.txt"))
    if txt_files:
        print(f"   -> Auto-detected log for {folder_name}: {txt_files[0]}")
        return txt_files[0]

    print(f"[Error] 在 {base_dir} 下未找到任何 .txt 日志文件")
    return None

def main():
    print(">>> 开始解析实验日志...")
    
    # 配置实验文件夹名称 (key), 以及绘图用的标签/颜色
    # 注意：这里只写文件夹名字，不用写具体文件名了
    exp_configs = {
        'DRA':        {'folder': 'DRA_final',    'label': 'DRA-TTN (Ours)',  'color': 'red',    'ls': '-'},
        'Static-r16': {'folder': 'Static_r16',   'label': 'Static TTN (r=16)', 'color': 'blue',   'ls': '--'},
        'Static-r32': {'folder': 'Static_r32',   'label': 'Static TTN (r=32)', 'color': 'orange', 'ls': '--'},
        'Static-r48': {'folder': 'Static_r48',   'label': 'Static TTN (r=48)', 'color': 'green',  'ls': '--'},
        'MLP':        {'folder': 'MLP_baseline', 'label': 'MLP (SIREN)',     'color': 'grey',   'ls': ':'}
    }
    
    data_store = {}
    valid_models = [] # 记录成功加载的模型

    for key, cfg in exp_configs.items():
        # 自动查找路径
        log_path = auto_find_log(cfg['folder'])
        
        if log_path:
            df_val, df_bc = parse_log_file(log_path)
            if not df_val.empty:
                data_store[key] = {'val': df_val, 'bc': df_bc, 'cfg': cfg}
                valid_models.append(key)
                best_mae = df_val['val_mae'].min()
                print(f"[{key}] Loaded {len(df_val)} val points. Best MAE: {best_mae:.3e}")
            else:
                print(f"[{key}] Log file found but empty or parse failed: {log_path}")

    if not valid_models:
        print("\n[Critical Error] 没有加载到任何有效数据！请检查 logs 文件夹是否在当前目录下。")
        return

    # ==========================================
    # Fig 1A: 学习曲线
    # ==========================================
    print("\n>>> 绘制 Fig 1A: Learning Curves...")
    plt.figure(figsize=(7, 5))
    
    # 先画基线
    for key in ['MLP', 'Static-r16', 'Static-r32', 'Static-r48']:
        if key in data_store:
            d = data_store[key]
            plt.plot(d['val']['step'], d['val']['val_mae'], 
                     label=d['cfg']['label'], color=d['cfg']['color'], linestyle=d['cfg']['ls'], alpha=0.7)
    
    # 最后画 DRA
    if 'DRA' in data_store:
        d = data_store['DRA']
        plt.plot(d['val']['step'], d['val']['val_mae'], 
                 label=d['cfg']['label'], color='red', linewidth=2.5)

    plt.yscale('log')
    plt.xlabel('Training Steps')
    plt.ylabel('PDE Validation MAE')
    plt.title('Fig 1A: Learning Curves Comparison')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.savefig('fig1a_learning_curves.png')
    plt.close()

    # ==========================================
    # Fig 1B: Time-to-Target
    # ==========================================
    print(">>> 绘制 Fig 1B: Time-to-Target...")
    targets = [5e-3, 3e-3] 
    results = []
    
    # 按预定顺序检查
    model_order = ['MLP', 'Static-r16', 'Static-r32', 'Static-r48', 'DRA']
    
    for m in model_order:
        if m not in data_store: continue # 跳过未加载的模型
        
        df = data_store[m]['val']
        row = {'Model': m}
        for t in targets:
            reached = df[df['val_mae'] <= t]
            if not reached.empty:
                row[f'Thresh {t}'] = reached.iloc[0]['step']
            else:
                row[f'Thresh {t}'] = 20000 # 未达到则取最大值
        results.append(row)
    
    if results:
        df_res = pd.DataFrame(results).set_index('Model')
        ax = df_res.plot(kind='bar', figsize=(7, 5), rot=0, colormap='viridis')
        plt.ylabel('Steps to Reach Target Error')
        plt.title('Fig 1B: Convergence Efficiency (Time-to-Target)')
        plt.legend(title='MAE Threshold')
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig('fig1b_ttt.png')
        plt.close()
    else:
        print("[Skip] Fig 1B skipped because no results extracted.")

    # ==========================================
    # Fig 1C: BC Stability 
    # ==========================================
    print(">>> 绘制 Fig 1C: BC Stability...")
    if 'DRA' in data_store and not data_store['DRA']['bc'].empty:
        df_bc = data_store['DRA']['bc']
        
        # 尝试读取 rank_trace
        rank_path = auto_find_log('DRA_final').replace('_log.txt', '').replace('log.txt', '') + 'rank_trace.csv'
        # 稍微做个路径修正尝试
        if not os.path.exists(rank_path):
            rank_path = os.path.join('logs', 'DRA_final', 'rank_trace.csv')

        grow_steps = []
        if os.path.exists(rank_path):
            try:
                df_r = pd.read_csv(rank_path)
                if 'action' in df_r.columns:
                    grow_steps = df_r[df_r['action'].str.contains('grow', case=False, na=False)]['step'].values
            except: pass
        
        plt.figure(figsize=(7, 4))
        plt.plot(df_bc['step'], df_bc['bc_mae'], color='purple', label='Boundary MAE')
        for s in grow_steps:
            plt.axvline(x=s, color='orange', linestyle=':', alpha=0.6, ymax=0.3)
            
        plt.yscale('log')
        plt.xlabel('Training Steps')
        plt.ylabel('Boundary Condition MAE')
        plt.title('Fig 1C: Training Stability (BC Error)')
        plt.legend()
        plt.savefig('fig1c_bc_stability.png')
        plt.close()

    # ==========================================
    # Fig 2A: Pareto Frontier
    # ==========================================
    print(">>> 绘制 Fig 2A: Pareto Frontier...")
    # 基础参数量表
    param_lookup = {
        'MLP': 50561, 'Static-r16': 47629, 'Static-r32': 140000, 'Static-r48': 280000
    }
    
    points = []
    for m in model_order:
        if m not in data_store: continue
        
        # 获取误差
        best_mae = data_store[m]['val']['val_mae'].min()
        
        # 获取参数量
        p_count = param_lookup.get(m, 0)
        p_type = 'base'
        
        if m == 'DRA':
            p_type = 'ours'
            # 尝试从 rank trace 获取最终参数量
            rank_path = os.path.join('logs', 'DRA_final', 'rank_trace.csv')
            if os.path.exists(rank_path):
                try:
                    df_r = pd.read_csv(rank_path)
                    if 'param_count' in df_r.columns:
                        p_count = df_r.iloc[-1]['param_count']
                except: pass
            if p_count == 0: p_count = 83729 # Fallback based on log info

        if p_count > 0:
            points.append({'label': m, 'params': p_count, 'mae': best_mae, 'type': p_type})

    if points:
        plt.figure(figsize=(7, 5))
        # 绘制基线
        for p in points:
            if p['type'] == 'base':
                plt.scatter(p['params'], p['mae'], s=80, color='grey', marker='o')
                plt.text(p['params'], p['mae']*1.1, p['label'], fontsize=9, ha='center')
        
        # 绘制 DRA
        p_dra = next((p for p in points if p['type'] == 'ours'), None)
        if p_dra:
            plt.scatter(p_dra['params'], p_dra['mae'], s=150, color='red', marker='*')
            plt.text(p_dra['params'], p_dra['mae']*0.85, 'DRA-TTN', fontsize=10, color='red', ha='center', fontweight='bold')

        # 绘制前沿线
        sorted_pts = sorted(points, key=lambda x: x['params'])
        frontier_x, frontier_y = [], []
        curr_min = float('inf')
        for p in sorted_pts:
            if p['mae'] < curr_min:
                curr_min = p['mae']
                frontier_x.append(p['params'])
                frontier_y.append(p['mae'])
        plt.plot(frontier_x, frontier_y, 'k--', alpha=0.3, label='Pareto Frontier')

        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel('Number of Parameters (Log)')
        plt.ylabel('Best PDE MAE (Log)')
        plt.title('Fig 2A: Accuracy vs. Parameter Efficiency')
        plt.grid(True, which="both", ls="-", alpha=0.2)
        plt.savefig('fig2a_pareto.png')
        plt.close()

    # ==========================================
    # Fig 2B: Static Envelope
    # ==========================================
    print(">>> 绘制 Fig 2B: Static Envelope...")
    if 'DRA' in data_store:
        d_dra = data_store['DRA']
        common_steps = d_dra['val']['step'].values
        static_maes = []
        
        # 尝试对齐静态模型数据
        for key in ['Static-r16', 'Static-r32', 'Static-r48']:
            if key in data_store:
                df = data_store[key]['val']
                # 简单处理：如果长度不一致，就不画包络了，或者只取公共部分
                if len(df) == len(common_steps):
                    static_maes.append(df['val_mae'].values)
        
        if static_maes:
            static_maes = np.array(static_maes)
            envelope = np.min(static_maes, axis=0)
            
            plt.figure(figsize=(7, 5))
            plt.plot(common_steps, envelope, 'b--', linewidth=1.5, label='Static Envelope (Best Static)')
            plt.plot(d_dra['val']['step'], d_dra['val']['val_mae'], 'r-', linewidth=2, label='DRA-TTN')
            
            # 填充优势区域
            plt.fill_between(common_steps, envelope, d_dra['val']['val_mae'], 
                             where=(d_dra['val']['val_mae'] < envelope), 
                             color='red', alpha=0.1, label='DRA Superiority')
            
            plt.yscale('log')
            plt.xlabel('Training Steps')
            plt.ylabel('PDE Validation MAE')
            plt.title('Fig 2B: Dynamic vs. Best Static Envelope')
            plt.legend()
            plt.savefig('fig2b_envelope.png')
            plt.close()

    # ==========================================
    # Fig 3: Rank Trace Heatmap
    # ==========================================
    print(">>> 绘制 Fig 3: Rank Trace Heatmap...")
    rank_csv = os.path.join('logs', 'DRA_final', 'rank_trace.csv')
    if os.path.exists(rank_csv):
        df = pd.read_csv(rank_csv)
        
        def safe_parse(s):
            try: return ast.literal_eval(s)
            except: 
                 # 兼容分号格式 "12;12;12"
                 return [int(x) for x in str(s).split(";") if x.strip()]
        
        # 找到正确的列名
        col = 'bonds' if 'bonds' in df.columns else 'ranks'
        if col in df.columns:
            df['rlist'] = df[col].apply(safe_parse)
            df = df[df['rlist'].apply(len) > 0]
            
            if not df.empty:
                steps = df['step'].values
                maxd = len(df.iloc[0]['rlist'])
                matrix = np.array(df['rlist'].tolist())
                
                plt.figure(figsize=(9, 4))
                plt.imshow(matrix.T, aspect='auto', cmap='viridis', origin='lower',
                           extent=[steps[0], steps[-1], 0.5, maxd+0.5])
                
                plt.colorbar(label='Rank Size')
                plt.xlabel('Training Steps')
                plt.ylabel('TT-Bond Index')
                plt.yticks(range(1, maxd+1))
                plt.title('Fig 3: Dynamic Rank Evolution')
                plt.tight_layout()
                plt.savefig('fig3_rank_trace.png')
                plt.close()
    
    print("\n>>> 全部绘图完成！请查看当前目录下的 png 文件。")

if __name__ == "__main__":
    main()
