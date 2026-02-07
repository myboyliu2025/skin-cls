#!/bin/bash

# =============================================
# 皮肤病变分类模型批量训练脚本（适配最新训练脚本）
# 支持：K-fold交叉验证、Bootstrapping分析、统计检验、模型集成
# =============================================

# 设置变量
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRAIN_SCRIPT="$SCRIPT_DIR/train_5fold_auc.py"  # 改为您的训练脚本名称

# 检查训练脚本是否存在
if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "错误: 训练脚本 $TRAIN_SCRIPT 不存在!"
    echo "请确保训练脚本名为 'train_5fold_auc.py' 或修改此脚本中的 TRAIN_SCRIPT 变量"
    exit 1
fi

# 基础参数
DATA_ROOT="./input/train"
LABEL_PROCESSED_DIR="./input/label_processed"
SAVE_DIR="./checkpoints"
NUM_CLASSES=2
EPOCHS=50
IMAGE_SIZE=224
LR=3e-5
SEED=42
K_FOLDS=5
BOOTSTRAP_ITERATIONS=1000

# GPU配置
NUM_GPUS=2
GPU_IDS=("0" "1")  # 可用的GPU ID

# 根据模型复杂度设置不同的batch_size
declare -A MODEL_BATCH_SIZES=(
    ["resnet18"]=64
    ["resnet50"]=32
    ["resnext50_32x4d"]=32
    ["densenet121"]=16
    ["inception_v3"]=16
    ["efficientnet_b0"]=64
    ["efficientnet_b1"]=48
    ["efficientnet_b2"]=32
    ["efficientnet_b3"]=24
    ["efficientnet_b4"]=16
    ["regnetx_400mf"]=64
    ["regnetx_1_6gf"]=32
    ["regnety_400mf"]=64
    ["regnety_1_6gf"]=32
    ["swin_tiny"]=32
    ["convnext_tiny"]=32
    ["deit_small"]=32
    ["deit_tiny"]=64
)

# 模型列表（与Python训练脚本完全匹配）
MODELS=(
    "resnet18"
    "resnet50"
    "resnext50_32x4d"
    "densenet121"
    "inception_v3"
    "efficientnet_b0"
    "efficientnet_b1"
    "efficientnet_b2"
    "efficientnet_b3"
    "efficientnet_b4"
    "regnetx_400mf"
    "regnetx_1_6gf"
    "regnety_400mf"
    "regnety_1_6gf"
    "swin_tiny"
    "convnext_tiny"
    "deit_small"
    "deit_tiny"
)

# 任务列表（四个数据集）
TASKS=("PRD-ST" "PRD-LT")
#TASKS=("PRD-ST" "PRD-LT" "CLS-ST" "CLS-LT")
#TASKS=("CLS-ST")  # 测试时只运行一个任务

# 创建保存目录
mkdir -p "$SAVE_DIR"
mkdir -p "$SAVE_DIR/logs"
mkdir -p "$SAVE_DIR/running"

# 检查标签文件目录是否存在
if [ ! -d "$LABEL_PROCESSED_DIR" ]; then
    echo "错误: 处理后的标签文件目录不存在: $LABEL_PROCESSED_DIR"
    echo "请先运行标签处理脚本生成训练集和验证集"
    exit 1
fi

# 检查每个任务的标签文件是否存在
check_label_files() {
    local missing_files=()

    for task in "${TASKS[@]}"; do
        local train_file="$LABEL_PROCESSED_DIR/${task}_train_image_labels.xlsx"

        if [ ! -f "$train_file" ]; then
            missing_files+=("$train_file")
        fi
    done

    if [ ${#missing_files[@]} -gt 0 ]; then
        echo "错误: 以下标签文件缺失:"
        for file in "${missing_files[@]}"; do
            echo "  $file"
        done
        echo "请先运行标签处理脚本生成所有训练集文件"
        exit 1
    fi

    echo "✓ 所有训练标签文件都存在"
}

# 日志函数
log() {
    local task=$1
    local model=$2
    local message=$3
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    if [ -z "$model" ]; then
        echo "[$timestamp] $task: $message" | tee -a "$SAVE_DIR/logs/training.log"
    else
        echo "[$timestamp] $task-$model: $message" | tee -a "$SAVE_DIR/logs/training.log"
    fi
}

# 获取可用的GPU
get_available_gpu() {
    local current_gpu_usage=()

    # 获取每个GPU的显存使用情况
    for gpu_id in "${GPU_IDS[@]}"; do
        local usage=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $gpu_id 2>/dev/null || echo "10000")
        current_gpu_usage[$gpu_id]=$usage
    done

    # 选择使用率最低的GPU
    local min_usage=99999
    local selected_gpu=""

    for gpu_id in "${GPU_IDS[@]}"; do
        if [ ${current_gpu_usage[$gpu_id]} -lt $min_usage ]; then
            min_usage=${current_gpu_usage[$gpu_id]}
            selected_gpu=$gpu_id
        fi
    done

    echo $selected_gpu
}

# 检查GPU内存是否足够
check_gpu_memory() {
    local gpu_id=$1
    local model_name=$2
    local required_memory=4000  # 基础内存需求 4GB

    # 根据模型调整内存需求
    case $model_name in
        "densenet121"|"inception_v3"|"efficientnet_b4")
            required_memory=6000  # 增加内存需求，因为K-fold需要更多内存
            ;;
        "efficientnet_b3")
            required_memory=5500
            ;;
        "swin_tiny"|"convnext_tiny")
            required_memory=5000
            ;;
        *)
            required_memory=4500  # 默认增加一些
            ;;
    esac

    local available_memory=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $gpu_id 2>/dev/null || echo "0")

    if [ $available_memory -lt $required_memory ]; then
        return 1
    else
        return 0
    fi
}

# 等待GPU可用
wait_for_gpu() {
    local model_name=$1
    local max_wait_time=3600  # 最大等待时间（秒）
    local start_time=$(date +%s)

    while true; do
        local available_gpu=$(get_available_gpu)
        if check_gpu_memory $available_gpu $model_name; then
            echo $available_gpu
            return 0
        fi

        local current_time=$(date +%s)
        local elapsed_time=$((current_time - start_time))

        if [ $elapsed_time -gt $max_wait_time ]; then
            echo "-1"
            return 1
        fi

        sleep 30
    done
}

# 训练单个模型的函数（适配新脚本）
train_model() {
    local task_name=$1
    local model_name=$2
    local gpu_id=$3
    local log_file="$SAVE_DIR/logs/${task_name}-${model_name}.log"

    log "$task_name" "$model_name" "开始训练: 数据集=$task_name, 模型=$model_name, GPU=$gpu_id"

    # 为每个任务和模型创建独立的保存路径
    local task_save_dir="$SAVE_DIR/$task_name"
    mkdir -p "$task_save_dir"

    # 根据任务名称设置对应的标签文件
    local train_label_file="$LABEL_PROCESSED_DIR/${task_name}_train_image_labels.xlsx"

    # 检查是否有验证集文件（可选）
    local val_label_file=""
    local val_file="$LABEL_PROCESSED_DIR/${task_name}_val_image_labels.xlsx"
    if [ -f "$val_file" ]; then
        val_label_file="$val_file"
        log "$task_name" "$model_name" "找到验证集文件，将用于最终测试"
    fi

    # 获取模型对应的batch_size
    local batch_size=${MODEL_BATCH_SIZES[$model_name]}
    if [ -z "$batch_size" ]; then
        batch_size=16  # 默认batch_size
    fi

    # 开始时间
    local start_time=$(date +%s)

    # 创建运行标志文件
    local running_file="$SAVE_DIR/running/${task_name}-${model_name}.running"
    touch "$running_file"

    # 执行训练命令 - 设置CUDA_VISIBLE_DEVICES
    # 关键修复：使用--model_name而不是--model_names
    CUDA_VISIBLE_DEVICES=$gpu_id python "$TRAIN_SCRIPT" \
        --data_root "$DATA_ROOT" \
        --train_label_file "$train_label_file" \
        --test_label_file "$val_label_file" \
        --save_dir "$task_save_dir" \
        --model_name "$model_name" \
        --num_classes "$NUM_CLASSES" \
        --epochs "$EPOCHS" \
        --bs "$batch_size" \
        --im_s "$IMAGE_SIZE" \
        --lr "$LR" \
        --seed "$SEED" \
        --pretrained \
        --task_name "$task_name" \
        --k_folds "$K_FOLDS" \
        --bootstrap_iterations "$BOOTSTRAP_ITERATIONS" \
        --run_statistical_tests \
        --ensemble_method "average" \
        2>&1 | tee "$log_file"

    # 检查训练是否成功
    local exit_code=${PIPESTATUS[0]}
    local end_time=$(date +%s)
    local duration=$((end_time - start_time))

    # 删除运行标志文件
    rm -f "$running_file"

    if [ $exit_code -eq 0 ]; then
        log "$task_name" "$model_name" "训练完成! 耗时: $(($duration / 3600))小时$((($duration % 3600) / 60))分钟$(($duration % 60))秒"

        # 从日志中提取关键指标
        local mean_val_acc=$(grep "Mean validation accuracy" "$log_file" | grep -o "[0-9]*\.[0-9]*" | head -1 || echo "N/A")
        local mean_val_auc=$(grep "Mean validation AUC" "$log_file" | grep -o "[0-9]*\.[0-9]*" | head -1 || echo "N/A")

        log "$task_name" "$model_name" "K-fold结果: 平均准确率=${mean_val_acc}%, 平均AUC=${mean_val_auc}"
    else
        log "$task_name" "$model_name" "训练失败! 退出码: $exit_code"
        # 打印错误信息
        tail -20 "$log_file" | grep -A10 -B10 "Error\|Traceback\|Exception"
    fi

    return $exit_code
}

# 批量训练单个任务的所有模型（串行版本）
train_task_models_sequential() {
    local task_name=$1
    local gpu_id=$2

    log "$task_name" "" "开始训练任务 $task_name 的所有模型 (GPU $gpu_id)"

    local success_count=0
    local fail_count=0
    local total_models=${#MODELS[@]}
    local current_model_idx=0

    for model_name in "${MODELS[@]}"; do
        ((current_model_idx++))
        log "$task_name" "" "训练模型 $current_model_idx/$total_models: $model_name"

        # 训练单个模型
        train_model "$task_name" "$model_name" "$gpu_id"
        local result=$?

        if [ $result -eq 0 ]; then
            ((success_count++))
            log "$task_name" "$model_name" "模型训练成功"
        else
            ((fail_count++))
            log "$task_name" "$model_name" "模型训练失败"
        fi

        # 短暂延迟，避免GPU过热
        sleep 5
    done

    log "$task_name" "" "任务 $task_name 完成: $success_count/$total_models 个模型训练成功"
    return $fail_count
}

# 并行训练管理函数（每个任务分配一个GPU，串行训练该任务的所有模型）
parallel_task_manager() {
    local task_name=$1
    local job_id=$2

    # 等待可用的GPU
    local gpu_id=$(wait_for_gpu "resnet50")  # 使用一个中等模型来检查GPU内存

    if [ "$gpu_id" == "-1" ]; then
        log "$task_name" "" "错误: 等待GPU超时，跳过任务"
        return 1
    fi

    # 开始训练该任务的所有模型
    train_task_models_sequential "$task_name" "$gpu_id"
    local result=$?

    return $result
}

# 生成训练摘要的函数
generate_summary() {
    log "MAIN-ALL" "" "生成训练摘要..."

    local summary_file="$SAVE_DIR/training_summary_$(date +%Y%m%d_%H%M%S).csv"
    local summary_file_simple="$SAVE_DIR/training_summary_simple.csv"

    # 创建CSV表头（详细版本）
    echo "task_name,model_name,status,k_folds,bootstrap_iterations,mean_val_acc,mean_val_auc,train_time,batch_size,gpu_used" > "$summary_file"

    # 创建CSV表头（简化版本）
    echo "task_name,model_name,mean_val_acc,mean_val_auc,status" > "$summary_file_simple"

    for task in "${TASKS[@]}"; do
        for model in "${MODELS[@]}"; do
            local task_model_dir="$SAVE_DIR/$task/$model"
            local log_file="$SAVE_DIR/logs/${task}-${model}.log"
            local kfold_summary_file="$SAVE_DIR/$task/$model/kfold_summary.json"

            # 检查模型是否完成训练
            if [ -f "$log_file" ] && grep -q "训练完成" "$log_file"; then
                local status="COMPLETED"

                # 提取训练时间
                local train_time=$(grep "耗时:" "$log_file" | tail -1 | sed 's/.*耗时: //' | sed 's/秒.*//' || echo "N/A")

                # 从K-fold摘要文件中提取指标（如果存在）
                local mean_val_acc="N/A"
                local mean_val_auc="N/A"

                if [ -f "$kfold_summary_file" ]; then
                    mean_val_acc=$(grep -o '"mean_val_acc": [0-9]*\.[0-9]*' "$kfold_summary_file" | cut -d' ' -f2 || echo "N/A")
                    mean_val_auc=$(grep -o '"mean_val_auc": [0-9]*\.[0-9]*' "$kfold_summary_file" | cut -d' ' -f2 || echo "N/A")
                else
                    # 尝试从日志中提取
                    mean_val_acc=$(grep "Mean validation accuracy" "$log_file" | grep -o "[0-9]*\.[0-9]*" | head -1 || echo "N/A")
                    mean_val_auc=$(grep "Mean validation AUC" "$log_file" | grep -o "[0-9]*\.[0-9]*" | head -1 || echo "N/A")
                fi

                # 提取使用的GPU
                local gpu_used=$(grep "GPU=" "$log_file" | head -1 | grep -o "GPU=[0-9]*" | cut -d= -f2 || echo "N/A")

                # 获取batch_size
                local batch_size=${MODEL_BATCH_SIZES[$model]}

            else
                local status="FAILED/INCOMPLETE"
                local train_time="N/A"
                local mean_val_acc="N/A"
                local mean_val_auc="N/A"
                local gpu_used="N/A"
                local batch_size=${MODEL_BATCH_SIZES[$model]}
            fi

            # 写入详细摘要
            echo "$task,$model,$status,$K_FOLDS,$BOOTSTRAP_ITERATIONS,$mean_val_acc,$mean_val_auc,$train_time,$batch_size,$gpu_used" >> "$summary_file"

            # 写入简化摘要
            echo "$task,$model,$mean_val_acc,$mean_val_auc,$status" >> "$summary_file_simple"
        done
    done

    log "MAIN-ALL" "" "详细训练摘要已保存到: $summary_file"
    log "MAIN-ALL" "" "简化训练摘要已保存到: $summary_file_simple"
}

# 计算总任务数
calculate_total_tasks() {
    echo $((${#TASKS[@]} * ${#MODELS[@]}))
}

# 显示GPU状态
show_gpu_status() {
    echo "=== GPU状态 ==="
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu --format=csv
    else
        echo "nvidia-smi 不可用"
    fi
    echo
}

# 清理运行中的任务标志
cleanup_running_tasks() {
    if [ -d "$SAVE_DIR/running" ]; then
        rm -f "$SAVE_DIR/running"/*.running 2>/dev/null
        log "MAIN-ALL" "" "已清理运行中任务标志"
    else
        mkdir -p "$SAVE_DIR/running"
    fi
}

# 显示实验配置
show_experiment_config() {
    echo "============================================="
    echo "实验配置"
    echo "============================================="
    echo "训练脚本: $TRAIN_SCRIPT"
    echo "数据路径: $DATA_ROOT"
    echo "保存目录: $SAVE_DIR"
    echo "标签目录: $LABEL_PROCESSED_DIR"
    echo "可用GPU数量: $NUM_GPUS"
    echo "GPU IDs: ${GPU_IDS[*]}"
    echo "任务数量: ${#TASKS[@]}"
    echo "任务列表: ${TASKS[*]}"
    echo "模型数量: ${#MODELS[@]}"
    echo "K-fold折数: $K_FOLDS"
    echo "Bootstrapping迭代次数: $BOOTSTRAP_ITERATIONS"
    echo "总训练任务数: $(calculate_total_tasks)"
    echo "============================================="
}

# 主执行函数
main() {
    log "MAIN-ALL" "" "开始批量训练皮肤病变分类模型"

    # 显示实验配置
    show_experiment_config

    # 显示初始GPU状态
    show_gpu_status

    # 检查标签文件
    check_label_files

    # 清理可能存在的运行中任务标志
    cleanup_running_tasks

    # 成功和失败的计数
    local total_tasks=$(calculate_total_tasks)
    local success_count=0
    local fail_count=0
    local completed_models=()
    local failed_models=()
    local job_counter=0

    log "MAIN-ALL" "" "总任务数: $total_tasks (${#TASKS[@]}个任务 × ${#MODELS[@]}个模型)"
    log "MAIN-ALL" "" "采用任务级并行策略，每个任务在一个GPU上串行训练所有模型"
    log "MAIN-ALL" "" "最多同时运行 $NUM_GPUS 个任务"

    # 创建任务数组
    local task_list=("${TASKS[@]}")

    # 打乱任务顺序，避免同类型任务集中在同一GPU
    task_list=($(shuf -e "${task_list[@]}"))

    # 使用并行方式执行任务（每个任务一个进程）
    local running_jobs=()

    for task_name in "${task_list[@]}"; do
        local job_id=$((job_counter++))

        log "MAIN-ALL" "" "提交任务: $task_name (任务 $((job_counter))/${#TASKS[@]})"

        # 并行执行任务
        parallel_task_manager "$task_name" "$job_id" &
        local pid=$!
        running_jobs+=($pid)

        # 如果运行的作业数量达到GPU数量，等待一个完成
        if [ ${#running_jobs[@]} -ge $NUM_GPUS ]; then
            wait -n
            # 移除已完成的作业
            for i in "${!running_jobs[@]}"; do
                if ! kill -0 "${running_jobs[i]}" 2>/dev/null; then
                    unset 'running_jobs[i]'
                fi
            done
            running_jobs=("${running_jobs[@]}")  # 重新索引数组
        fi

        # 短暂延迟，避免任务同时启动
        sleep 10
    done

    # 等待所有剩余任务完成
    log "MAIN-ALL" "" "等待所有剩余任务完成..."
    for pid in "${running_jobs[@]}"; do
        wait $pid
    done

    # 生成最终摘要
    generate_summary

    # 显示最终GPU状态
    show_gpu_status

    # 统计成功和失败的任务
    for task in "${TASKS[@]}"; do
        for model in "${MODELS[@]}"; do
            local log_file="$SAVE_DIR/logs/${task}-${model}.log"
            if [ -f "$log_file" ] && grep -q "训练完成" "$log_file"; then
                completed_models+=("$task-$model")
                ((success_count++))
            else
                failed_models+=("$task-$model")
                ((fail_count++))
            fi
        done
    done

    # 输出最终结果
    log "MAIN-ALL" "" "============================================="
    log "MAIN-ALL" "" "批量训练完成!"
    log "MAIN-ALL" "" "总任务数: $total_tasks"
    log "MAIN-ALL" "" "成功: $success_count 个任务"
    log "MAIN-ALL" "" "失败: $fail_count 个任务"
    if [ $total_tasks -gt 0 ]; then
        local success_rate=$((success_count * 100 / total_tasks))
        log "MAIN-ALL" "" "成功率: $success_rate%"
    fi

    if [ ${#completed_models[@]} -gt 0 ]; then
        log "MAIN-ALL" "" "成功任务 (前10个): ${completed_models[*]:0:10}"
        if [ ${#completed_models[@]} -gt 10 ]; then
            log "MAIN-ALL" "" "... 还有 $((${#completed_models[@]} - 10)) 个成功任务"
        fi
    fi

    if [ ${#failed_models[@]} -gt 0 ]; then
        log "MAIN-ALL" "" "失败任务 (前10个): ${failed_models[*]:0:10}"
        if [ ${#failed_models[@]} -gt 10 ]; then
            log "MAIN-ALL" "" "... 还有 $((${#failed_models[@]} - 10)) 个失败任务"
        fi
    fi

    # 输出实验成果目录结构
    log "MAIN-ALL" "" "============================================="
    log "MAIN-ALL" "" "实验成果目录结构:"
    log "MAIN-ALL" "" "  $SAVE_DIR/"
    log "MAIN-ALL" "" "  ├── $TASKS[0]/"
    log "MAIN-ALL" "" "  │   ├── model1/"
    log "MAIN-ALL" "" "  │   │   ├── fold_0/ (K-fold第0折)"
    log "MAIN-ALL" "" "  │   │   ├── fold_1/"
    log "MAIN-ALL" "" "  │   │   ├── ..."
    log "MAIN-ALL" "" "  │   │   ├── bootstrap_analysis/ (Bootstrapping分析)"
    log "MAIN-ALL" "" "  │   │   ├── final_predictions/ (最终预测)"
    log "MAIN-ALL" "" "  │   │   └── final_report/ (最终报告)"
    log "MAIN-ALL" "" "  │   ├── model2/"
    log "MAIN-ALL" "" "  │   └── ..."
    log "MAIN-ALL" "" "  ├── logs/ (训练日志)"
    log "MAIN-ALL" "" "  └── training_summary_*.csv (训练摘要)"
    log "MAIN-ALL" "" "============================================="
}

# 信号处理函数，用于优雅退出
trap 'echo "收到中断信号，正在等待当前任务完成..."; wait; echo "脚本已终止"; exit 1' INT TERM

# 显示帮助信息
show_help() {
    echo "用法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  -h, --help                显示此帮助信息"
    echo "  -m, --models              指定要训练的模型列表（逗号分隔）"
    echo "  -t, --tasks               指定要处理的任务列表（逗号分隔）"
    echo "  -d, --data_root           数据根目录路径"
    echo "  -s, --save_dir            模型保存目录"
    echo "  -l, --label_dir           标签文件目录"
    echo "  -e, --epochs              训练轮数"
    echo "  -k, --k_folds             K-fold折数"
    echo "  -b, --bootstrap_iterations Bootstrapping迭代次数"
    echo "  -g, --gpus                指定使用的GPU IDs（逗号分隔）"
    echo "  -bs, --batch_scale        批大小缩放因子（默认1.0）"
    echo "  --no_statistical_tests    禁用统计检验"
    echo "  --no_bootstrap            禁用Bootstrapping分析"
    echo ""
    echo "示例:"
    echo "  $0                                   # 训练所有4个任务和所有模型"
    echo "  $0 -m resnet50,efficientnet_b2      # 只训练指定模型"
    echo "  $0 -t CLS-ST,CLS-LT                 # 只训练指定任务"
    echo "  $0 -g 0,1                           # 使用GPU 0和1"
    echo "  $0 -k 3                             # 使用3折交叉验证"
    echo "  $0 -b 500                           # 使用500次Bootstrapping迭代"
    echo "  $0 --no_statistical_tests           # 禁用统计检验"
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_help
            exit 0
            ;;
        -m|--models)
            IFS=',' read -ra MODELS <<< "$2"
            shift 2
            ;;
        -t|--tasks)
            IFS=',' read -ra TASKS <<< "$2"
            shift 2
            ;;
        -d|--data_root)
            DATA_ROOT="$2"
            shift 2
            ;;
        -s|--save_dir)
            SAVE_DIR="$2"
            shift 2
            ;;
        -l|--label_dir)
            LABEL_PROCESSED_DIR="$2"
            shift 2
            ;;
        -e|--epochs)
            EPOCHS="$2"
            shift 2
            ;;
        -k|--k_folds)
            K_FOLDS="$2"
            shift 2
            ;;
        -b|--bootstrap_iterations)
            BOOTSTRAP_ITERATIONS="$2"
            shift 2
            ;;
        -g|--gpus)
            IFS=',' read -ra GPU_IDS <<< "$2"
            NUM_GPUS=${#GPU_IDS[@]}
            shift 2
            ;;
        -bs|--batch_scale)
            local batch_scale=$2
            # 缩放所有模型的batch_size
            for model in "${!MODEL_BATCH_SIZES[@]}"; do
                local new_bs=$(echo "${MODEL_BATCH_SIZES[$model]} * $batch_scale" | bc | cut -d. -f1)
                MODEL_BATCH_SIZES[$model]=$new_bs
            done
            shift 2
            ;;
        --no_statistical_tests)
            # 修改训练函数中的参数，但这里需要更复杂的处理
            # 暂时记下这个标志，在调用训练脚本时处理
            NO_STATISTICAL_TESTS=1
            shift
            ;;
        --no_bootstrap)
            NO_BOOTSTRAP=1
            shift
            ;;
        *)
            echo "未知参数: $1"
            show_help
            exit 1
            ;;
    esac
done

# 检查数据目录是否存在
if [ ! -d "$DATA_ROOT" ]; then
    echo "错误: 数据目录不存在: $DATA_ROOT"
    exit 1
fi

# 检查训练脚本是否可执行
if [ ! -x "$TRAIN_SCRIPT" ] && [[ "$TRAIN_SCRIPT" != *.py ]]; then
    echo "警告: 训练脚本可能不是Python脚本或不可执行"
fi

# 检查Python是否可用
if ! command -v python &> /dev/null; then
    echo "错误: Python 不可用，请安装Python"
    exit 1
fi

# 执行主函数
main
