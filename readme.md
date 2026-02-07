## skin-cls：5-Fold 训练 + AUC/Bootstrap 报告

本仓库的 5 折交叉验证训练入口为 `train_5fold_auc.py`，批量/多任务执行入口为 `train_5fold_auc.sh`（会按任务与模型循环运行，并自动记录日志与汇总指标）。

---

## 1. 环境依赖

- Python 3.x（建议 3.8+）
- GPU（可选）：NVIDIA + CUDA（脚本会自动使用 `torch.cuda.is_available()`）
- 主要 Python 包（按脚本 import 推断）：
  - `torch`
  - `timm`
  - `albumentations`、`albumentations[pytorch]`
  - `opencv-python`
  - `numpy`、`pandas`
  - `scikit-learn`、`scipy`
  - `tqdm`
  - `matplotlib`
  - `Pillow`

> `train_5fold_auc.sh` 需要 Linux/WSL/Git-Bash 环境与常用命令（`bash/grep/sed/bc/tee`），以及 `nvidia-smi`（如使用 GPU 自动分配）。

---

## 2. 数据与标签文件

### 2.1 图像目录

- 训练数据根目录：`--data_root`（默认 `./input/train`）

### 2.2 标签 Excel 格式（必须）

`train_5fold_auc.py`/`skin_train.py` 读取 Excel：`--train_label_file`（必须存在）。

Excel 至少包含两列：

- `image_path`：相对 `data_root` 的图片路径（可带子目录）
- `label`：整数标签（范围 `0 <= label < num_classes`；二分类通常为 0/1）

示例：

| image_path | label |
|---|---:|
| `patient001/img_0001.jpg` | 0 |
| `patient002/img_0033.png` | 1 |

### 2.3 `train_5fold_auc.sh` 默认标签目录

`train_5fold_auc.sh` 默认从 `./input/label_processed` 查找：

- 必需：`./input/label_processed/<TASK>_train_image_labels.xlsx`
- 可选：`./input/label_processed/<TASK>_val_image_labels.xlsx`
  - 若存在，`train_5fold_auc.sh` 会把它作为 `--test_label_file` 传入，用于“外部测试/最终预测（final_predictions）”。

默认任务列表（脚本内可修改）：`PRD-ST`、`PRD-LT`、`CLS-ST`、`CLS-LT`。

---

## 3. 一键运行（推荐）

### 3.1 前台运行

```bash
bash train_5fold_auc.sh
```

### 3.2 后台运行（nohup）

```bash
nohup bash train_5fold_auc.sh > train_5fold_auc.log 2>&1 &
```

### 3.3 传参示例（脚本自带 `-h/--help`）

```bash
# 指定模型与任务
bash train_5fold_auc.sh -m swin_tiny,resnet50 -t CLS-ST,CLS-LT

# 指定 GPU
bash train_5fold_auc.sh -g 0,1

# 修改训练轮数 / kfold / bootstrap 次数
bash train_5fold_auc.sh -e 100 -k 5 -b 2000
```

说明：

- `train_5fold_auc.sh` 会为每个 `<task>-<model>` 生成独立日志：`checkpoints/logs/<task>-<model>.log`，并在 `checkpoints/logs/training.log` 记录总日志。
- 脚本会根据显存占用（`nvidia-smi`）选择“当前最空闲 GPU”。如无 `nvidia-smi`，GPU 自动分配会失效。
- `--no_statistical_tests` / `--no_bootstrap` 目前仅在 `train_5fold_auc.sh` 里记录了标志位，但未实际传递到 Python 训练脚本（即当前版本可能不生效）。

---

## 4. 直接运行 Python（单次实验）

`train_5fold_auc.py` 的参数来自 `skin_train.py` 的 `parse_args()`，常用参数如下：

- 数据：`--data_root`、`--train_label_file`、`--test_label_file`
- 训练：`--model_name` / `--model_names`、`--num_classes`、`--epochs`、`--bs`、`--im_s`、`--lr`
- 交叉验证：`--k_folds`、`--seed`
- 早停：`--patience`、`--min_delta`
- 统计/分析：`--bootstrap_iterations`、`--run_statistical_tests`
- 集成：`--ensemble_method`（`average|vote|weighted`）
- 权重：`--pretrained`、`--derm_pretrained_ckpt`
- 可视化：`--visualize`、`--visualize_samples`

示例（与 `train_5fold_auc.sh` 默认调用方式一致）：

```bash
python train_5fold_auc.py \
  --data_root ./input/train \
  --train_label_file ./input/label_processed/PRD-ST_train_image_labels.xlsx \
  --test_label_file ./input/label_processed/PRD-ST_val_image_labels.xlsx \
  --save_dir ./checkpoints/PRD-ST \
  --model_name swin_tiny \
  --num_classes 2 \
  --epochs 50 \
  --bs 32 \
  --im_s 224 \
  --lr 3e-5 \
  --seed 42 \
  --pretrained \
  --task_name PRD-ST \
  --k_folds 5 \
  --bootstrap_iterations 1000 \
  --run_statistical_tests \
  --ensemble_method average
```

---

## 5. 输出目录说明（默认在 `./checkpoints/<TASK>/`）

`train_5fold_auc.py` 会将结果保存到：

- `checkpoints/<TASK>/model_comparison.csv`：不同模型的总体对比表
- `checkpoints/<TASK>/<MODEL>/kfold_summary.json`：该模型 5-fold 汇总（含每折结果与聚合后的训练曲线）
- `checkpoints/<TASK>/<MODEL>/fold_<k>/`：每折的 checkpoint、曲线图、验证集评估等
  - `.../<MODEL>_fold<k>_best.pth`、`.../<MODEL>_fold<k>_last.pth`
  - `.../val_evaluation/`（由 `calculate_metrics` 输出）
- `checkpoints/<TASK>/bootstrap_analysis/`
  - `bootstrap_summary.csv` / `bootstrap_summary.json`
  - `bootstrap_pairwise_ttests.csv` / `bootstrap_pairwise_ttests.json`（当模型数 ≥2）
  - `bootstrap_report.txt`
  - `auc_training_curves/*.png|*.pdf`（从训练 history 汇总的 AUC 曲线）
- `checkpoints/<TASK>/final_predictions/`（当提供 `--test_label_file` 时）
  - `single_best_model/predictions.json`
  - `<MODEL>_ensemble/ensemble_predictions.json`、`all_fold_probs.npy`、`all_fold_preds.npy`
  - `ensemble_comparison.csv`
- `checkpoints/<TASK>/final_report/`
  - `kfold_cv_summary.csv`
  - `final_recommendations.txt`

另外，`train_5fold_auc.sh` 会在 `checkpoints/` 根目录生成：

- `checkpoints/logs/*.log`：训练日志
- `checkpoints/training_summary_*.csv`、`checkpoints/training_summary_simple.csv`：按任务/模型汇总结果

---

## 6. 复跑/续跑说明

- `train_5fold_auc.py` 会在 `experiment_root` 下扫描已存在的 `kfold_summary.json`，同名模型若已存在会跳过训练（避免重复跑）。
- 如需强制重跑某个模型：删除对应目录 `checkpoints/<TASK>/<MODEL>/` 后再运行即可。
