import matplotlib.pyplot as plt
import numpy as np
import json
import os
import matplotlib
import warnings

# 禁用警告
warnings.filterwarnings('ignore')

# ==================== 1. 基础设置 ====================
# 创建输出目录，防止图片散乱
OUTPUT_DIR = 'output_plots'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"[INFO] 创建输出目录: {OUTPUT_DIR}")

# 字体设置
try:
    font_families = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
    selected_font = 'DejaVu Sans' # 默认
    available_fonts = matplotlib.font_manager.findSystemFonts(fontpaths=None, fontext='ttf')
    available_font_names = [os.path.splitext(os.path.basename(f))[0] for f in available_fonts]

    for font in font_families:
        if font in available_font_names:
            selected_font = font
            break
    matplotlib.rcParams['font.sans-serif'] = [selected_font]
    matplotlib.rcParams['axes.unicode_minus'] = False
    print(f"[OK] 使用字体: {selected_font}")
except:
    matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']

plt.style.use('seaborn-v0_8-darkgrid')

# ==================== 2. 数据加载 ====================
directories = [
    'train_loss/CLS-LT',
    'train_loss/CLS-ST',
    'train_loss/PRD-LT',
    'train_loss/PRD-ST'
]

all_data = []
for dir_path in directories:
    json_path = os.path.join(dir_path, 'kfold_summary.json')
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        data['directory'] = dir_path
        data['display_name'] = dir_path.split('/')[-1]
        all_data.append(data)
        print(f"[OK] 已加载: {data['display_name']}")
    except FileNotFoundError:
        print(f"[ERR] 未找到文件: {json_path}")

if not all_data:
    print("未找到数据，退出。")
    exit()

# 辅助函数：安全获取历史数据
def _get_history_values(history: dict, key: str, aliases=()):
    if key in history: return history[key]
    for alias in aliases:
        if alias in history: return history[alias]
    return None

# ==================== 3. 分别输出训练曲线 (One plot per model) ====================
print("\n>>> 开始生成单模型训练曲线...")

for data in all_data:
    display_name = data['display_name']
    fold_results = data['fold_results']

    # 创建单独的画布
    plt.figure(figsize=(10, 8))

    # 计算最大 Epoch
    max_epochs = max(
        len(_get_history_values(fold['train_history'], 'val_auc', ('val_acu',)) or [])
        for fold in fold_results
    )

    all_train_auc = np.full((len(fold_results), max_epochs), np.nan)
    all_val_auc = np.full((len(fold_results), max_epochs), np.nan)

    # 填充数据 (应用 Forward Fill 修复阴影问题)
    for i, fold in enumerate(fold_results):
        history = fold['train_history']
        train_auc = _get_history_values(history, 'train_auc')
        val_auc = _get_history_values(history, 'val_auc', ('val_acu',))

        if train_auc is not None and len(train_auc) > 0:
            length = len(train_auc)
            all_train_auc[i, :length] = train_auc
            if length < max_epochs: all_train_auc[i, length:] = train_auc[-1] # Forward Fill

        if val_auc is not None and len(val_auc) > 0:
            length = len(val_auc)
            all_val_auc[i, :length] = val_auc
            if length < max_epochs: all_val_auc[i, length:] = val_auc[-1] # Forward Fill

    # 计算统计量
    mean_train = np.nanmean(all_train_auc, axis=0)
    std_train = np.nanstd(all_train_auc, axis=0)
    mean_val = np.nanmean(all_val_auc, axis=0)
    std_val = np.nanstd(all_val_auc, axis=0)
    epochs = np.arange(1, max_epochs + 1)

    # 绘图
    plt.plot(epochs, mean_train, 'g-', lw=2, label='Mean Train AUC', marker='o', ms=4)
    plt.fill_between(epochs, mean_train - std_train, mean_train + std_train, alpha=0.2, color='green', label='Train Std')

    plt.plot(epochs, mean_val, 'b-', lw=2, label='Mean Val AUC', marker='o', ms=4)
    plt.fill_between(epochs, mean_val - std_val, mean_val + std_val, alpha=0.2, color='blue', label='Val Std')

    # 标记最佳点
    if not np.all(np.isnan(mean_val)):
        best_idx = np.nanargmax(mean_val)
        best_epoch = best_idx + 1
        best_score = mean_val[best_idx]
        plt.scatter(best_epoch, best_score, c='red', s=100, zorder=10,
                    label=f'Best Val: {best_score:.3f} (Ep {best_epoch})')

    plt.title(f"{display_name} Training Curve\nFinal Val AUC: {data['mean_val_auc']:.3f} ± {data['std_val_auc']:.3f}",
              fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('AUC', fontsize=12)
    plt.ylim([0.5, 1.0])
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10, loc='lower right')

    # 保存单张图
    save_path = os.path.join(OUTPUT_DIR, f"Curve_{display_name}.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close() # 关闭画布，释放内存
    print(f"  [Save] {save_path}")

# ==================== 4. 分别输出各折详情 (One plot per model) ====================
print("\n>>> 开始生成单模型Fold详情...")

for data in all_data:
    display_name = data['display_name']

    # === 修复变量名拼写错误 ===
    fold_best_accs = data['fold_best_accs']
    fold_best_aucs = data['fold_best_aucs']
    # ========================

    plt.figure(figsize=(10, 6))
    ax1 = plt.gca()
    ax2 = ax1.twinx()

    x = np.arange(len(fold_best_accs))
    width = 0.35

    # 绘制
    bars1 = ax1.bar(x - width/2, fold_best_accs, width, color='#3498db', label='Accuracy', alpha=0.8)
    bars2 = ax2.bar(x + width/2, fold_best_aucs, width, color='#e74c3c', label='AUC', alpha=0.8)

    # 均值线
    ax1.axhline(np.mean(fold_best_accs), color='#2980b9', ls='--', alpha=0.5)
    ax2.axhline(np.mean(fold_best_aucs), color='#c0392b', ls='--', alpha=0.5)

    # 标签
    ax1.set_ylabel('Accuracy (%)', color='#3498db', fontsize=12)
    ax2.set_ylabel('AUC', color='#e74c3c', fontsize=12)
    ax1.set_title(f"{display_name} - Performance per Fold", fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'Fold {i}' for i in range(len(fold_best_accs))])

    # 数值标注
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{bar.get_height():.1f}",
                 ha='center', va='bottom', fontsize=9, color='#3498db')
    for bar in bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{bar.get_height():.3f}",
                 ha='center', va='bottom', fontsize=9, color='#e74c3c')

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=2)

    ax1.set_ylim([40, 105]) # 给图例留空间
    ax2.set_ylim([0.5, 1.05])

    save_path = os.path.join(OUTPUT_DIR, f"FoldPerf_{display_name}.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Save] {save_path}")

# ==================== 5. 生成综合对比图 (Bar Summary) ====================
print("\n>>> 生成综合对比图...")
model_names = [d['display_name'] for d in all_data]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

# 为了方便，这里还是保留两张关键的汇总图
# 汇总1: Accuracy & AUC 对比
plt.figure(figsize=(12, 6))
x = np.arange(len(model_names))
width = 0.35
plt.bar(x - width/2, [d['mean_val_acc'] for d in all_data], width, label='Accuracy (%)', color='#3498db', yerr=[d['std_val_acc'] for d in all_data], capsize=5)
plt.bar(x + width/2, [d['mean_val_auc']*100 for d in all_data], width, label='AUC (x100)', color='#e74c3c', yerr=[d['std_val_auc']*100 for d in all_data], capsize=5)
plt.xticks(x, model_names)
plt.legend()
plt.title("Model Comparison: Accuracy vs AUC")
plt.ylim([50, 105])
save_path = os.path.join(OUTPUT_DIR, "Summary_Metrics.png")
plt.savefig(save_path, dpi=150)
plt.close()
print(f"  [Save] {save_path}")

# 汇总2: 效率对比
plt.figure(figsize=(12, 6))
plt.bar(x - width/2, [d['total_train_time_sec']/60 for d in all_data], width, label='Train Time (min)', color='#2ca02c')
plt.bar(x + width/2, [d['params_M'] for d in all_data], width, label='Params (M)', color='#9467bd')
plt.xticks(x, model_names)
plt.legend()
plt.title("Efficiency Comparison: Time vs Parameters")
save_path = os.path.join(OUTPUT_DIR, "Summary_Efficiency.png")
plt.savefig(save_path, dpi=150)
plt.close()
print(f"  [Save] {save_path}")

print(f"\n全部完成！所有图片已保存至文件夹: ./{OUTPUT_DIR}/")