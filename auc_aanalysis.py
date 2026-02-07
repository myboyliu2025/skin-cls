import os
import json
import matplotlib.pyplot as plt
import glob

# ================= 配置区域 =================
BASE_PATH = r"E:\source\skin-cls\src"

# 固定的4个目标文件夹 (将映射到 2x2 的四个格子里)
# 顺序决定位置：[左上, 右上, 左下, 右下]
TARGET_DIRS = [
    'train_loss/CLS-LT', 'train_loss/CLS-ST',
    'train_loss/PRD-LT', 'train_loss/PRD-ST'
]
# ===========================================

def plot_2x2_grid(base_path, target_dirs, save_name="Comparison_2x2_AUC.png"):
    # 创建 2x2 画布
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), sharex=True, sharey=True)
    axes = axes.flatten() # 展平以便通过索引 0-3 访问

    # 遍历4个文件夹
    for i, rel_dir in enumerate(target_dirs):
        ax = axes[i]
        dir_path = os.path.join(base_path, rel_dir)
        folder_name = os.path.basename(rel_dir) # 例如 "CLS-LT"

        # 查找该目录下的 json 文件 (默认取第一个找到的)
        json_files = glob.glob(os.path.join(dir_path, "*.json"))

        if not json_files:
            ax.text(0.5, 0.5, f"No JSON found in\n{folder_name}",
                    ha='center', va='center', fontsize=12, color='gray')
            ax.set_title(f"{folder_name}", fontsize=14, fontweight='bold')
            continue

        # 读取第一个文件
        target_file = json_files[0]
        try:
            with open(target_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            ax.text(0.5, 0.5, "Error reading JSON", ha='center')
            continue

        # 获取数据
        fold_results = data.get('fold_results', [])

        # 绘制该任务的所有折 (5 Folds)
        for fold_data in fold_results:
            history = fold_data.get('train_history', {})
            train_auc = history.get('train_auc', [])
            val_auc = history.get('val_auc', [])
            epochs = range(1, len(train_auc) + 1)

            # 绘图: Train=蓝虚线, Val=红实线
            ax.plot(epochs, train_auc, color='blue', linestyle='--', linewidth=1, alpha=0.4)
            ax.plot(epochs, val_auc, color='red', linestyle='-', linewidth=1.5, alpha=0.7)

        # 子图修饰
        ax.set_title(f"{folder_name}", fontsize=16, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.6)

        # 坐标轴标签 (只在边缘显示，保持整洁)
        if i >= 2: # 底部两个图显示X轴
            ax.set_xlabel("Epochs", fontsize=12)
        if i % 2 == 0: # 左侧两个图显示Y轴
            ax.set_ylabel("AUC Score", fontsize=12)

    # 全局图例 (自定义)
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='blue', linestyle='--', lw=2, label='Training AUC (Overfitting Trend)'),
        Line2D([0], [0], color='red', linestyle='-', lw=2, label='Validation AUC (Real Performance)')
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=2, fontsize=14, bbox_to_anchor=(0.5, 0.96))

    plt.suptitle("2x2 Experiment Comparison: Evidence of Insufficient Sample Size", fontsize=20, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94]) # 为顶部标题留空

    plt.savefig(save_name, dpi=300)
    print(f"✅ 图表已生成: {save_name}")

if __name__ == "__main__":
    plot_2x2_grid(BASE_PATH, TARGET_DIRS)