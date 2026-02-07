import itertools
import inspect
import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.stats import ttest_ind
from sklearn.model_selection import StratifiedKFold  # Added missing import
from tqdm import tqdm

# Assuming these are imported from your local skin_train module
from skin_train import (
    args,
    calculate_metrics,
    create_model,
    CustomDataset,
    device,
    build_criterion,
    build_optimizer,
    build_scheduler,
    augmentor,
    perform_statistical_tests,
    plot_history,
    safe_load_model,
    test_df,
    test_loader,
    train_df,
    visualize_model,
    # Assuming train_single_fold is also in skin_train, adding it here based on context
    measure_inference_time, # Added based on context
    count_parameters # Added based on context
)

def _calculate_metrics_compat(labels, preds, probs, num_classes: int, results_dir: str) -> dict:
    """
    Compatibility wrapper for `skin_train.calculate_metrics` across revisions.

    Some versions accept: (labels, preds, num_classes, results_dir)
    Others accept:       (labels, preds, probs, num_classes, results_dir)
    """
    probs_arr = None
    if probs is not None:
        probs_arr = np.asarray(probs)

    try:
        n_params = len(inspect.signature(calculate_metrics).parameters)
    except Exception:
        n_params = None

    if n_params == 4:
        return calculate_metrics(labels, preds, num_classes, results_dir) or {}
    if n_params == 5:
        return calculate_metrics(labels, preds, probs_arr, num_classes, results_dir) or {}

    # Fallback: try the 5-arg form first (newer), then the 4-arg form (older).
    try:
        return calculate_metrics(labels, preds, probs_arr, num_classes, results_dir) or {}
    except TypeError:
        return calculate_metrics(labels, preds, num_classes, results_dir) or {}

def _compute_auc(labels: List[int], probs: np.ndarray) -> Optional[float]:
    try:
        from sklearn.metrics import roc_auc_score

        if len(labels) == 0:
            return None

        labels_np = np.asarray(labels)
        if np.unique(labels_np).size < 2:
            return None

        if args.num_classes > 2:
            if probs.ndim != 2 or probs.shape[1] != args.num_classes:
                return None
            return float(roc_auc_score(labels_np, probs, multi_class='ovr', average='macro'))

        pos_probs = probs[:, 1] if probs.ndim == 2 else probs
        return float(roc_auc_score(labels_np, pos_probs))
    except Exception:
        return None


def train_epoch_with_auc(model, loader, optimizer, criterion, device, desc: str = "Training"):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[int] = []

    pbar = tqdm(loader, desc=desc, dynamic_ncols=True)
    for inputs, labels, _ in pbar:
        inputs, labels = inputs.to(device), labels.to(device)

        valid_mask = labels != -1
        if valid_mask.sum() == 0:
            continue

        inputs = inputs[valid_mask]
        labels = labels[valid_mask]

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        probs = F.softmax(outputs.detach(), dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.extend(labels.detach().cpu().numpy().tolist())

        pbar.set_postfix({
            'loss': running_loss / total if total > 0 else 0,
            'acc': 100. * correct / total if total > 0 else 0
        })

    epoch_loss = running_loss / total if total > 0 else 0
    epoch_acc = 100. * correct / total if total > 0 else 0

    epoch_auc = None
    if all_probs:
        epoch_auc = _compute_auc(all_labels, np.concatenate(all_probs, axis=0))

    return epoch_loss, epoch_acc, epoch_auc


def validate_epoch_with_auc(model, loader, criterion, device, desc: str = "Validation"):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds: List[int] = []
    all_labels: List[int] = []
    all_probs: List[np.ndarray] = []

    with torch.no_grad():
        pbar = tqdm(loader, desc=desc, dynamic_ncols=True)
        for inputs, labels, _ in pbar:
            inputs, labels = inputs.to(device), labels.to(device)

            valid_mask = labels != -1
            if valid_mask.sum() == 0:
                continue

            inputs = inputs[valid_mask]
            labels = labels[valid_mask]

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            probs = F.softmax(outputs, dim=1).cpu().numpy()
            all_probs.append(probs)

            all_preds.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

            pbar.set_postfix({
                'loss': running_loss / total if total > 0 else 0,
                'acc': 100. * correct / total if total > 0 else 0
            })

    epoch_loss = running_loss / total if total > 0 else 0
    epoch_acc = 100. * correct / total if total > 0 else 0

    epoch_auc = None
    probs_concat = None
    if all_probs:
        probs_concat = np.concatenate(all_probs, axis=0)
        epoch_auc = _compute_auc(all_labels, probs_concat)

    return epoch_loss, epoch_acc, epoch_auc, all_preds, all_labels, probs_concat


def train_single_fold_with_auc(
    model_name: str,
    fold_idx: int,
    train_fold_df: pd.DataFrame,
    val_fold_df: pd.DataFrame,
    experiment_root: str,
) -> Dict[str, Any]:
    model_dir = os.path.join(experiment_root, model_name)
    fold_dir = os.path.join(model_dir, f'fold_{fold_idx}')
    os.makedirs(fold_dir, exist_ok=True)

    train_dataset = CustomDataset(
        root_dir=args.data_root,
        label_df=train_fold_df,
        transform=augmentor.train_transforms()
    )
    val_dataset = CustomDataset(
        root_dir=args.data_root,
        label_df=val_fold_df,
        transform=augmentor.valid_transforms()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.bs,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.bs,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    model = create_model(model_name, args.num_classes, args.pretrained).to(device)

    if getattr(args, "derm_pretrained_ckpt", ""):
        if os.path.exists(args.derm_pretrained_ckpt):
            print(f"[INFO] Loading dermatology pretrained checkpoint from {args.derm_pretrained_ckpt}")
            model = safe_load_model(model, args.derm_pretrained_ckpt, device)
        else:
            print(f"[WARN] derm_pretrained_ckpt not found: {args.derm_pretrained_ckpt}, skip.")

    criterion = build_criterion()
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer)

    best_val_acc = 0.0
    best_epoch = -1
    best_metrics: Dict[str, Any] = {}
    best_ckpt_path = ''
    early_stopping_counter = 0

    history: Dict[str, List[float]] = {
        'train_loss': [], 'train_acc': [], 'train_auc': [],
        'val_loss': [], 'val_acc': [], 'val_auc': []
    }

    fold_start = time.time()

    for epoch in range(args.epochs):
        print(f"\n[Model: {model_name}] Fold {fold_idx+1}/{args.k_folds} | Epoch {epoch+1}/{args.epochs}")

        train_loss, train_acc, train_auc = train_epoch_with_auc(
            model, train_loader, optimizer, criterion, device,
            desc=f"Train Fold {fold_idx+1}"
        )
        val_loss, val_acc, val_auc, val_preds, val_labels, val_probs = validate_epoch_with_auc(
            model, val_loader, criterion, device,
            desc=f"Val Fold {fold_idx+1}"
        )

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        history['train_loss'].append(float(train_loss))
        history['train_acc'].append(float(train_acc))
        history['train_auc'].append(float(train_auc) if train_auc is not None else 0.0)
        history['val_loss'].append(float(val_loss))
        history['val_acc'].append(float(val_acc))
        history['val_auc'].append(float(val_auc) if val_auc is not None else 0.0)

        improvement = val_acc - best_val_acc
        if improvement > args.min_delta:
            print(f"[Fold {fold_idx+1}] Val acc improved by {improvement:.4f}%")
            best_val_acc = val_acc
            best_epoch = epoch
            early_stopping_counter = 0

            checkpoint = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'best_acc': best_val_acc,
                'args': vars(args),
                'val_preds': val_preds,
                'val_labels': val_labels,
                'val_probs': val_probs,
            }
            best_ckpt_path = os.path.join(fold_dir, f'{model_name}_fold{fold_idx}_best.pth')
            torch.save(checkpoint, best_ckpt_path)

            metrics_dir = os.path.join(fold_dir, 'val_evaluation')
            best_metrics = _calculate_metrics_compat(val_labels, val_preds, val_probs, args.num_classes, metrics_dir)
            if val_auc is not None:
                best_metrics['auc_score'] = float(val_auc)
        else:
            early_stopping_counter += 1
            print(f"[Fold {fold_idx+1}] Early stopping counter: {early_stopping_counter}/{args.patience}")
            if early_stopping_counter >= args.patience:
                print(f"[Fold {fold_idx+1}] Early stopping triggered at epoch {epoch+1}")
                break

        torch.save(model.state_dict(), os.path.join(fold_dir, f'{model_name}_fold{fold_idx}_last.pth'))

    fold_time = time.time() - fold_start
    try:
        plot_history(history, fold_dir, model_name, fold_idx)
    except Exception as e:
        print(f"Warning: failed to plot history: {e}")

    return {
        'fold_idx': fold_idx,
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'best_metrics': best_metrics,
        'best_ckpt_path': best_ckpt_path,
        'train_history': history,
        'fold_time_sec': fold_time
    }


def run_kfold_for_model(model_name: str,
                        train_df: pd.DataFrame,
                        experiment_root: str) -> Dict[str, Any]:
    print(f"\n========== Model: {model_name} | Task: {args.task_name} ==========")

    # Profile the model
    tmp_model = create_model(model_name, args.num_classes, args.pretrained).to(device)
    param_count = count_parameters(tmp_model)
    inf_time = measure_inference_time(tmp_model, device, args.im_s, batch_size=min(args.bs, 16))
    del tmp_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Profile] {model_name}: params = {param_count/1e6:.2f} M, "
          f"inference time ≈ {inf_time*1000:.2f} ms / image")

    # Prepare K-Fold
    skf = StratifiedKFold(
        n_splits=args.k_folds,
        shuffle=True,
        random_state=args.seed
    )
    labels = train_df['label'].values
    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(train_df, labels)):
        train_fold_df = train_df.iloc[train_idx].reset_index(drop=True)
        val_fold_df = train_df.iloc[val_idx].reset_index(drop=True)

        print(f"\n[Model: {model_name}] Fold {fold_idx+1}/{args.k_folds} "
              f"| Train={len(train_fold_df)}, Val={len(val_fold_df)}")

        fold_result = train_single_fold_with_auc(
            model_name=model_name,
            fold_idx=fold_idx,
            train_fold_df=train_fold_df,
            val_fold_df=val_fold_df,
            experiment_root=experiment_root
        )
        fold_results.append(fold_result)

    # Calculate average performance across 5 folds
    fold_best_accs = [fr['best_val_acc'] for fr in fold_results]
    fold_best_aucs = []
    for fr in fold_results:
        best_metrics = fr.get('best_metrics') or {}
        auc_val = best_metrics.get('auc_score')
        if auc_val is None:
            continue
        try:
            fold_best_aucs.append(float(auc_val))
        except Exception:
            continue
    fold_times = [fr['fold_time_sec'] for fr in fold_results]

    mean_val_acc = float(np.mean(fold_best_accs))
    std_val_acc = float(np.std(fold_best_accs))
    mean_val_auc = float(np.mean(fold_best_aucs)) if fold_best_aucs else 0
    std_val_auc = float(np.std(fold_best_aucs)) if fold_best_aucs else 0
    total_time = float(np.sum(fold_times))

    # --- FIX ISSUE 1 START: Robustly Aggregate Training History ---
    aggregated_history = {}
    if fold_results and fold_results[0].get('train_history'):
        try:
            history_keys = set()
            for fr in fold_results:
                hist = fr.get('train_history')
                if isinstance(hist, dict):
                    history_keys.update(hist.keys())

            for key in sorted(history_keys):
                all_fold_values = []
                for fr in fold_results:
                    hist = fr.get('train_history')
                    if isinstance(hist, dict) and key in hist and isinstance(hist[key], list) and hist[key]:
                        all_fold_values.append(hist[key])

                if all_fold_values:
                    # Find minimum length to handle cases where EarlyStopping stopped folds at different epochs
                    min_len = min(len(v) for v in all_fold_values)

                    # Truncate all curves to the minimum length
                    truncated_values = [v[:min_len] for v in all_fold_values]

                    # Calculate mean across folds for each epoch
                    mean_curve = np.mean(truncated_values, axis=0).tolist()
                    aggregated_history[key] = mean_curve

            print(f"Aggregated history keys: {list(aggregated_history.keys())}")

        except Exception as e:
            print(f"Warning: Failed to aggregate training history: {e}")
    # --- FIX ISSUE 1 END ---

    print(f"\n[Model: {model_name}] K-fold summary:")
    print(f"  Mean validation accuracy: {mean_val_acc:.2f} ± {std_val_acc:.2f} %")
    if mean_val_auc > 0:
        print(f"  Mean validation AUC:     {mean_val_auc:.4f} ± {std_val_auc:.4f}")
    print(f"  Total training time:     {total_time/3600:.2f} h")

    model_summary = {
        'model_name': model_name,
        'params_M': param_count / 1e6,
        'inference_time_ms_per_img': inf_time * 1000,
        'mean_val_acc': mean_val_acc,
        'std_val_acc': std_val_acc,
        'mean_val_auc': mean_val_auc,
        'std_val_auc': std_val_auc,
        'fold_best_accs': fold_best_accs,
        'fold_best_aucs': fold_best_aucs,
        'total_train_time_sec': total_time,
        'train_history': aggregated_history, # Ensure this populates the JSON
        'fold_results': fold_results
    }

    # Save summary
    model_dir = os.path.join(experiment_root, model_name)
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, 'kfold_summary.json'), 'w') as f:
        json.dump(model_summary, f, indent=4)

    return model_summary

# Unify Random Seed
np.random.seed(getattr(args, "seed", 42))

# ======================
# Model Ensemble Functions
# ======================
def ensemble_predict(models_list, test_loader, ensemble_method: str = 'average',
                     model_weights: Optional[List[float]] = None):
    """
    Ensemble prediction using multiple models.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_model_probs = []
    all_model_preds = []

    for i, model in enumerate(models_list):
        print(f"Predicting with model {i+1}/{len(models_list)}...")
        model.eval()
        model.to(device)

        fold_probs = []
        fold_preds = []

        with torch.no_grad():
            for inputs, _, _ in test_loader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                probs = F.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)

                fold_probs.append(probs.cpu().numpy())
                fold_preds.append(preds.cpu().numpy())

        fold_probs = np.concatenate(fold_probs, axis=0)
        fold_preds = np.concatenate(fold_preds, axis=0)

        all_model_probs.append(fold_probs)
        all_model_preds.append(fold_preds)

    # Convert to numpy
    all_model_probs = np.array(all_model_probs)  # [n_models, n_samples, n_classes]
    all_model_preds = np.array(all_model_preds)  # [n_models, n_samples]

    # Ensemble methods
    if ensemble_method == 'average':
        avg_probs = np.mean(all_model_probs, axis=0)
        final_predictions = np.argmax(avg_probs, axis=1)
        final_probabilities = avg_probs

    elif ensemble_method == 'vote':
        from scipy.stats import mode
        final_predictions, _ = mode(all_model_preds, axis=0)
        final_predictions = final_predictions.flatten()

        n_models = all_model_preds.shape[0]
        final_probabilities = np.zeros((all_model_preds.shape[1], args.num_classes))
        for i in range(args.num_classes):
            votes = np.sum(all_model_preds == i, axis=0)
            final_probabilities[:, i] = votes / n_models

    elif ensemble_method == 'weighted':
        if model_weights is None:
            weights = np.ones(len(models_list))
        else:
            weights = np.array(model_weights, dtype=float)
            if len(weights) != len(models_list):
                raise ValueError("Length of model_weights must match number of models for weighted ensemble.")
        weights = weights / weights.sum()
        weighted_probs = np.zeros_like(all_model_probs[0])

        for i, weight in enumerate(weights):
            weighted_probs += all_model_probs[i] * weight

        final_predictions = np.argmax(weighted_probs, axis=1)
        final_probabilities = weighted_probs
    else:
        raise ValueError(f"Unsupported ensemble method: {ensemble_method}")

    return final_predictions, final_probabilities, {
        'all_probs': all_model_probs,
        'all_preds': all_model_preds
    }


def perform_bootstrap_analysis(all_fold_results: Dict[str, List[Dict[str, Any]]],
                               experiment_root: str,
                               n_iterations: int = 1000) -> Dict[str, Any]:
    """
    Perform bootstrap analysis on fold results.
    """
    analysis_dir = os.path.join(experiment_root, 'bootstrap_analysis')
    os.makedirs(analysis_dir, exist_ok=True)

    summary: Dict[str, Any] = {
        'n_iterations': n_iterations,
        'models': {}
    }
    summary_rows = []

    for model_name, fold_results in all_fold_results.items():
        fold_accs = [float(fr.get('best_val_acc', 0)) for fr in fold_results if fr]
        fold_aucs = []
        for fr in fold_results:
            metrics = fr.get('best_metrics') or {}
            auc_val = metrics.get('auc_score') or metrics.get('auc') or metrics.get('AUC')
            if auc_val is not None:
                fold_aucs.append(float(auc_val))

        acc_samples: List[float] = []
        auc_samples: List[float] = []
        if fold_accs:
            for _ in range(n_iterations):
                sampled_accs = np.random.choice(fold_accs, size=len(fold_accs), replace=True)
                acc_samples.append(float(np.mean(sampled_accs)))
                if fold_aucs:
                    sampled_aucs = np.random.choice(fold_aucs, size=len(fold_aucs), replace=True)
                    auc_samples.append(float(np.mean(sampled_aucs)))

        def ci(values: List[float]):
            if not values:
                return None
            return (
                float(np.percentile(values, 2.5)),
                float(np.percentile(values, 97.5))
            )

        summary['models'][model_name] = {
            'fold_accs': fold_accs,
            'fold_aucs': fold_aucs,
            'acc_samples': acc_samples,
            'auc_samples': auc_samples,
            'acc_mean': float(np.mean(acc_samples)) if acc_samples else (float(np.mean(fold_accs)) if fold_accs else None),
            'acc_std': float(np.std(acc_samples)) if acc_samples else 0.0,
            'acc_ci': ci(acc_samples),
            'auc_mean': float(np.mean(auc_samples)) if auc_samples else (float(np.mean(fold_aucs)) if fold_aucs else None),
            'auc_std': float(np.std(auc_samples)) if auc_samples else 0.0,
            'auc_ci': ci(auc_samples)
        }

        acc_ci = summary['models'][model_name]['acc_ci']
        auc_ci = summary['models'][model_name]['auc_ci']
        summary_rows.append({
            'model': model_name,
            'folds': len(fold_accs),
            'acc_mean': summary['models'][model_name]['acc_mean'],
            'acc_ci_low': acc_ci[0] if acc_ci else None,
            'acc_ci_high': acc_ci[1] if acc_ci else None,
            'auc_mean': summary['models'][model_name]['auc_mean'],
            'auc_ci_low': auc_ci[0] if auc_ci else None,
            'auc_ci_high': auc_ci[1] if auc_ci else None,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(analysis_dir, 'bootstrap_summary.csv'), index=False)
    with open(os.path.join(analysis_dir, 'bootstrap_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"Bootstrap analysis saved to: {analysis_dir}")
    return summary


def load_existing_summaries(experiment_root: str) -> List[Dict[str, Any]]:
    """
    Load existing kfold_summary.json files.
    """
    def _backfill_aggregated_train_history(summary_obj: Dict[str, Any], summary_file_path: str) -> None:
        train_history = summary_obj.get('train_history')
        if isinstance(train_history, dict) and train_history:
            return

        fold_results = summary_obj.get('fold_results')
        if not isinstance(fold_results, list) or not fold_results:
            return

        aggregated_history: Dict[str, List[float]] = {}
        history_keys = set()
        for fr in fold_results:
            hist = fr.get('train_history') if isinstance(fr, dict) else None
            if isinstance(hist, dict):
                history_keys.update(hist.keys())

        for key in sorted(history_keys):
            all_fold_values = []
            for fr in fold_results:
                hist = fr.get('train_history') if isinstance(fr, dict) else None
                if isinstance(hist, dict) and key in hist and isinstance(hist[key], list) and hist[key]:
                    all_fold_values.append(hist[key])

            if not all_fold_values:
                continue

            min_len = min(len(v) for v in all_fold_values)
            truncated_values = [v[:min_len] for v in all_fold_values]
            aggregated_history[key] = np.mean(truncated_values, axis=0).tolist()

        if not aggregated_history:
            return

        summary_obj['train_history'] = aggregated_history
        try:
            with open(summary_file_path, 'w') as f:
                json.dump(summary_obj, f, indent=4)
        except Exception as e:
            print(f"Warning: failed to backfill train_history for {summary_file_path}: {e}")

    summaries: List[Dict[str, Any]] = []
    if not os.path.isdir(experiment_root):
        return summaries

    for item in os.listdir(experiment_root):
        item_path = os.path.join(experiment_root, item)
        if not os.path.isdir(item_path):
            continue

        summary_path = os.path.join(item_path, 'kfold_summary.json')
        if os.path.isfile(summary_path):
            try:
                with open(summary_path, 'r') as f:
                    summary = json.load(f)
                    if isinstance(summary, dict) and summary.get('model_name'):
                        _backfill_aggregated_train_history(summary, summary_path)
                        summaries.append(summary)
            except Exception as e:
                print(f"Warning: failed to load existing summary for {item}: {e}")
        else:
            for subitem in os.listdir(item_path):
                subitem_path = os.path.join(item_path, subitem)
                if os.path.isdir(subitem_path) and subitem.startswith('fold_'):
                    summary_path = os.path.join(item_path, 'kfold_summary.json')
                    if os.path.isfile(summary_path):
                        try:
                            with open(summary_path, 'r') as f:
                                summary = json.load(f)
                                if isinstance(summary, dict) and summary.get('model_name'):
                                    _backfill_aggregated_train_history(summary, summary_path)
                                    summaries.append(summary)
                        except Exception as e:
                            print(f"Warning: failed to load existing summary for {item}: {e}")
                    break
    return summaries


def perform_bootstrap_ttest(bootstrap_summary: Dict[str, Any],
                            experiment_root: str) -> List[Dict[str, Any]]:
    """
    Perform pairwise T-tests on bootstrap samples.
    """
    results: List[Dict[str, Any]] = []
    model_names = list(bootstrap_summary.get('models', {}).keys())
    if len(model_names) < 2:
        return results

    analysis_dir = os.path.join(experiment_root, 'bootstrap_analysis')
    os.makedirs(analysis_dir, exist_ok=True)

    for m1, m2 in itertools.combinations(model_names, 2):
        acc1 = bootstrap_summary['models'][m1].get('acc_samples', [])
        acc2 = bootstrap_summary['models'][m2].get('acc_samples', [])
        auc1 = bootstrap_summary['models'][m1].get('auc_samples', [])
        auc2 = bootstrap_summary['models'][m2].get('auc_samples', [])

        acc_stat = acc_p = auc_stat = auc_p = None
        if acc1 and acc2:
            acc_stat, acc_p = ttest_ind(acc1, acc2, equal_var=False)
        if auc1 and auc2:
            auc_stat, auc_p = ttest_ind(auc1, auc2, equal_var=False)

        results.append({
            'model1': m1,
            'model2': m2,
            'acc_t_stat': float(acc_stat) if acc_stat is not None else None,
            'acc_p_value': float(acc_p) if acc_p is not None else None,
            'auc_t_stat': float(auc_stat) if auc_stat is not None else None,
            'auc_p_value': float(auc_p) if auc_p is not None else None
        })

    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv(os.path.join(analysis_dir, 'bootstrap_pairwise_ttests.csv'), index=False)
        with open(os.path.join(analysis_dir, 'bootstrap_pairwise_ttests.json'), 'w') as f:
            json.dump(results, f, indent=4)

    return results


def create_comparison_report(bootstrap_summary: Dict[str, Any],
                             ttest_results: List[Dict[str, Any]],
                             experiment_root: str) -> str:
    """
    Create a text report of the analysis.
    """
    analysis_dir = os.path.join(experiment_root, 'bootstrap_analysis')
    os.makedirs(analysis_dir, exist_ok=True)
    report_path = os.path.join(analysis_dir, 'bootstrap_report.txt')

    def fmt(val):
        return "N/A" if val is None else f"{val:.4f}"

    lines = []
    lines.append("=== BOOTSTRAP SUMMARY ===")
    for model_name, info in bootstrap_summary.get('models', {}).items():
        acc_ci = info.get('acc_ci')
        auc_ci = info.get('auc_ci')
        acc_ci_str = f"{fmt(acc_ci[0])}~{fmt(acc_ci[1])}" if acc_ci else "N/A"
        auc_ci_str = f"{fmt(auc_ci[0])}~{fmt(auc_ci[1])}" if auc_ci else "N/A"
        lines.append(f"{model_name}:")
        lines.append(f"  Acc mean={fmt(info.get('acc_mean'))} CI95%={acc_ci_str}")
        if info.get('auc_mean') is not None:
            lines.append(f"  AUC mean={fmt(info.get('auc_mean'))} CI95%={auc_ci_str}")

    if ttest_results:
        lines.append("\n=== PAIRWISE T-TESTS (bootstrap distributions) ===")
        for res in ttest_results:
            acc_sig = res.get('acc_p_value') is not None and res['acc_p_value'] < 0.05
            auc_sig = res.get('auc_p_value') is not None and res['auc_p_value'] < 0.05
            lines.append(f"{res['model1']} vs {res['model2']}: "
                         f"acc_p={fmt(res.get('acc_p_value'))} "
                         f"{'(significant)' if acc_sig else ''} "
                         f"| auc_p={fmt(res.get('auc_p_value'))} "
                         f"{'(significant)' if auc_sig else ''}")

    with open(report_path, 'w') as f:
        f.write("\n".join(lines))

    print(f"Bootstrap report saved to: {report_path}")
    return report_path


def create_final_model_and_predict(all_summaries, experiment_root, ensemble_method: Optional[str] = None):
    """
    Strategy 1: Best Single Model.
    Strategy 2: 5-Fold Ensemble.
    """
    print("\n" + "="*60)
    print("Creating Final Models and Making Predictions")
    print("="*60)

    if test_loader is None:
        print("No test set provided. Skipping final prediction.")
        return

    prediction_dir = os.path.join(experiment_root, 'final_predictions')
    os.makedirs(prediction_dir, exist_ok=True)

    # Strategy 1: Best Single Model
    print("\n[Strategy 1] Using best single model (single fold)...")

    best_model_summary = max(all_summaries, key=lambda x: x['mean_val_acc'])
    best_model_name = best_model_summary['model_name']

    print(f"Best model: {best_model_name}")
    print(f"Mean validation accuracy: {best_model_summary['mean_val_acc']:.4f}")

    best_fold_idx = np.argmax(best_model_summary['fold_best_accs'])
    best_fold_acc = best_model_summary['fold_best_accs'][best_fold_idx]

    print(f"Best fold: {best_fold_idx} (accuracy: {best_fold_acc:.4f})")

    model_dir = find_model_directory(experiment_root, best_model_name)

    if model_dir:
        best_fold_path = os.path.join(
            model_dir, f'fold_{best_fold_idx}',
            f'{best_model_name}_fold{best_fold_idx}_best.pth'
        )

        if os.path.exists(best_fold_path):
            model = create_model(best_model_name, args.num_classes, args.pretrained)
            model = safe_load_model(model, best_fold_path, device)
            model.eval()

            all_preds = []
            all_probs = []
            all_labels = []

            with torch.no_grad():
                for inputs, labels, _ in tqdm(test_loader, desc="Predicting with best single model"):
                    inputs = inputs.to(device)
                    outputs = model(inputs)
                    probs = F.softmax(outputs, dim=1)
                    preds = torch.argmax(outputs, dim=1)

                    all_preds.extend(preds.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
                    all_labels.extend(labels.numpy())

            single_model_results = {
                'model_name': best_model_name,
                'fold_idx': int(best_fold_idx),
                'fold_val_acc': float(best_fold_acc),
                'predictions': all_preds,
                'probabilities': all_probs,
                'true_labels': all_labels if all_labels[0] != -1 else None
            }

            single_model_dir = os.path.join(prediction_dir, 'single_best_model')
            os.makedirs(single_model_dir, exist_ok=True)

            with open(os.path.join(single_model_dir, 'predictions.json'), 'w') as f:
                json.dump(single_model_results, f, indent=4)

            if all_labels and all_labels[0] != -1:
                metrics = _calculate_metrics_compat(all_labels, all_preds, all_probs,
                                                    args.num_classes, single_model_dir)
                print(f"Test set performance of best single model:")
                print(f"  Accuracy: {metrics.get('accuracy', 0):.4f}")
                if metrics.get('auc_score'):
                    print(f"  AUC: {metrics['auc_score']:.4f}")
    else:
        print(f"Warning: Could not find directory for model {best_model_name}")

    # Strategy 2: Ensemble
    print("\n[Strategy 2] Using 5-fold ensemble for each model...")

    ensemble_results = {}
    method = ensemble_method or getattr(args, "ensemble_method", "average")

    for model_summary in all_summaries:
        model_name = model_summary['model_name']
        print(f"\nCreating ensemble for model: {model_name}")

        model_dir = find_model_directory(experiment_root, model_name)
        if not model_dir:
            print(f"Warning: Could not find directory for model {model_name}")
            continue

        fold_models = []
        for fold_idx in range(args.k_folds):
            fold_path = os.path.join(
                model_dir, f'fold_{fold_idx}',
                f'{model_name}_fold{fold_idx}_best.pth'
            )

            if os.path.exists(fold_path):
                model = create_model(model_name, args.num_classes, args.pretrained)
                model = safe_load_model(model, fold_path, device)
                fold_models.append(model)
            else:
                print(f"Warning: Missing fold {fold_idx} for {model_name} at path: {fold_path}")

        if len(fold_models) == 0:
            print(f"No valid folds found for {model_name}")
            continue

        final_preds, final_probs, all_fold_results = ensemble_predict(
            fold_models, test_loader, ensemble_method=method
        )

        model_ensemble_dir = os.path.join(prediction_dir, f'{model_name}_ensemble')
        os.makedirs(model_ensemble_dir, exist_ok=True)

        test_labels = []
        if test_df is not None and 'label' in test_df.columns:
            test_labels = test_df['label'].values

        ensemble_results[model_name] = {
            'n_folds_used': len(fold_models),
            'predictions': final_preds.tolist(),
            'probabilities': final_probs.tolist(),
            'true_labels': test_labels.tolist() if len(test_labels) > 0 else None
        }

        with open(os.path.join(model_ensemble_dir, 'ensemble_predictions.json'), 'w') as f:
            json.dump(ensemble_results[model_name], f, indent=4)

        np.save(os.path.join(model_ensemble_dir, 'all_fold_probs.npy'),
                all_fold_results['all_probs'])
        np.save(os.path.join(model_ensemble_dir, 'all_fold_preds.npy'),
                all_fold_results['all_preds'])

        if len(test_labels) > 0:
            metrics = _calculate_metrics_compat(test_labels, final_preds, final_probs,
                                                args.num_classes, model_ensemble_dir)

            print(f"  Ensemble test performance for {model_name}:")
            print(f"    Accuracy: {metrics.get('accuracy', 0):.4f}")
            if metrics.get('auc_score'):
                print(f"    AUC: {metrics['auc_score']:.4f}")

    if ensemble_results:
        comparison_data = []

        for model_name, results in ensemble_results.items():
            if results['true_labels']:
                from sklearn.metrics import accuracy_score
                acc = accuracy_score(results['true_labels'], results['predictions'])

                comparison_data.append({
                    'model': model_name,
                    'ensemble_folds': results['n_folds_used'],
                    'test_accuracy': acc
                })

        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            comparison_df = comparison_df.sort_values('test_accuracy', ascending=False)
            comparison_df.to_csv(os.path.join(prediction_dir, 'ensemble_comparison.csv'), index=False)

            print("\nEnsemble model comparison:")
            print(comparison_df.to_string(index=False))

    return {
        'single_best_model': best_model_name if 'best_model_name' in locals() else None,
        'ensemble_results': ensemble_results
    }


def create_final_report(all_summaries, final_predictions_info, experiment_root):
    """
    Create Final Report.
    """
    report_dir = os.path.join(experiment_root, 'final_report')
    os.makedirs(report_dir, exist_ok=True)

    kfold_results = []
    for summary in all_summaries:
        kfold_results.append({
            'Model': summary['model_name'],
            'Mean_Val_Acc': f"{summary['mean_val_acc']:.4f}",
            'Std_Val_Acc': f"{summary['std_val_acc']:.4f}",
            'Mean_Val_AUC': f"{summary['mean_val_auc']:.4f}" if summary['mean_val_auc'] > 0 else 'N/A',
            'Std_Val_AUC': f"{summary['std_val_auc']:.4f}" if summary['mean_val_auc'] > 0 else 'N/A',
            'Params_M': f"{summary['params_M']:.2f}",
            'Inference_Time_ms': f"{summary['inference_time_ms_per_img']:.2f}"
        })

    kfold_df = pd.DataFrame(kfold_results)
    kfold_df = kfold_df.sort_values('Mean_Val_Acc', ascending=False)
    kfold_df.to_csv(os.path.join(report_dir, 'kfold_cv_summary.csv'), index=False)

    with open(os.path.join(report_dir, 'final_recommendations.txt'), 'w') as f:
        f.write("="*70 + "\n")
        f.write("FINAL MODEL SELECTION RECOMMENDATIONS\n")
        f.write("="*70 + "\n\n")

        best_kfold = kfold_df.iloc[0]
        f.write("1. BASED ON K-FOLD CROSS VALIDATION:\n")
        f.write("-"*50 + "\n")
        f.write(f"Recommended model: {best_kfold['Model']}\n")
        f.write(f"Validation accuracy: {best_kfold['Mean_Val_Acc']} ± {best_kfold['Std_Val_Acc']}\n")
        f.write(f"Parameters: {best_kfold['Params_M']}M\n")
        f.write(f"Inference time: {best_kfold['Inference_Time_ms']} ms/image\n\n")

        if final_predictions_info and 'ensemble_results' in final_predictions_info:
            f.write("2. BASED ON TEST SET PERFORMANCE (if available):\n")
            f.write("-"*50 + "\n")

            ensemble_results = final_predictions_info['ensemble_results']
            if ensemble_results:
                test_accuracies = []
                for model_name, results in ensemble_results.items():
                    if results['true_labels']:
                        from sklearn.metrics import accuracy_score
                        acc = accuracy_score(results['true_labels'], results['predictions'])
                        test_accuracies.append((model_name, acc))

                if test_accuracies:
                    best_test_model = max(test_accuracies, key=lambda x: x[1])
                    f.write(f"Best test performance: {best_test_model[0]} ({best_test_model[1]:.4f})\n")

        f.write("\n3. DEPLOYMENT RECOMMENDATIONS:\n")
        f.write("-"*50 + "\n")
        f.write("a) For maximum accuracy: Use 5-fold ensemble of the best model\n")
        f.write("b) For efficiency: Use the single best fold model\n")
        f.write("c) For edge deployment: Consider lightweight models (EfficientNet, RegNet)\n")
        f.write("d) For research/publication: Report both single and ensemble results\n")

    print(f"\nFinal report saved to: {report_dir}")


# ======================
# AUC Helper Functions
# ======================
def extract_auc_from_history(train_history):
    """
    Extract AUC values from training history.
    """
    auc_history = []

    if not train_history:
        return auc_history

    if isinstance(train_history, dict):
        for key in ('val_auc', 'train_auc', 'auc', 'auc_score', 'roc_auc'):
            values = train_history.get(key)
            if isinstance(values, list):
                return [float(v) if v is not None else 0.0 for v in values]
        return auc_history

    for epoch_data in train_history:
        auc_val = None
        auc_keys = ['auc', 'AUC', 'auc_score', 'val_auc', 'test_auc', 'roc_auc']

        for key in auc_keys:
            if key in epoch_data:
                auc_val = epoch_data[key]
                break

        if auc_val is None and 'metrics' in epoch_data:
            metrics = epoch_data['metrics']
            for key in auc_keys:
                if key in metrics:
                    auc_val = metrics[key]
                    break

        if auc_val is None and 'val_predictions' in epoch_data and 'val_labels' in epoch_data:
            try:
                from sklearn.metrics import roc_auc_score
                val_labels = epoch_data['val_labels']
                val_probs = epoch_data['val_probs'] if 'val_probs' in epoch_data else None

                if val_probs is not None and len(val_labels) > 0:
                    if args.num_classes > 2:
                        auc_val = roc_auc_score(val_labels, val_probs,
                                                multi_class='ovr', average='macro')
                    else:
                        auc_val = roc_auc_score(val_labels, val_probs[:, 1])
            except:
                auc_val = None

        auc_history.append(auc_val if auc_val is not None else 0.0)

    return auc_history


def find_model_directory(experiment_root: str, model_name: str) -> Optional[str]:
    """
    Find model directory allowing for nested structures.
    """
    direct_path = os.path.join(experiment_root, model_name)
    if os.path.exists(direct_path) and os.path.isdir(direct_path):
        has_fold_dirs = any(item.startswith('fold_') for item in os.listdir(direct_path))
        if has_fold_dirs:
            return direct_path

    for item in os.listdir(experiment_root):
        item_path = os.path.join(experiment_root, item)
        if os.path.isdir(item_path):
            model_path = os.path.join(item_path, model_name)
            if os.path.exists(model_path) and os.path.isdir(model_path):
                has_fold_dirs = any(subitem.startswith('fold_') for subitem in os.listdir(model_path))
                if has_fold_dirs:
                    return model_path

    for root, dirs, files in os.walk(experiment_root):
        if model_name in dirs:
            model_path = os.path.join(root, model_name)
            has_fold_dirs = any(item.startswith('fold_') for item in os.listdir(model_path))
            if has_fold_dirs:
                return model_path

    return None


def enhance_kfold_summary_with_auc(experiment_root: str):
    """
    Enhance existing kfold_summary.json with AUC info.
    """
    if not os.path.isdir(experiment_root):
        return

    model_dirs = []

    for item in os.listdir(experiment_root):
        item_path = os.path.join(experiment_root, item)
        if os.path.isdir(item_path):
            summary_path = os.path.join(item_path, 'kfold_summary.json')
            if os.path.isfile(summary_path):
                model_dirs.append(item_path)
            else:
                for subitem in os.listdir(item_path):
                    subitem_path = os.path.join(item_path, subitem)
                    if os.path.isdir(subitem_path):
                        summary_path = os.path.join(subitem_path, 'kfold_summary.json')
                        if os.path.isfile(summary_path):
                            model_dirs.append(subitem_path)

    for model_dir in model_dirs:
        summary_path = os.path.join(model_dir, 'kfold_summary.json')

        try:
            with open(summary_path, 'r') as f:
                summary = json.load(f)

            need_update = False

            if 'fold_results' in summary:
                for fold_result in summary['fold_results']:
                    if fold_result and 'train_history' in fold_result:
                        train_history = fold_result['train_history']
                        if not isinstance(train_history, list):
                            continue
                        for epoch_data in train_history:
                            if 'auc' in epoch_data or 'AUC' in epoch_data:
                                continue

                            epoch_auc = None
                            if 'val_metrics' in epoch_data and isinstance(epoch_data['val_metrics'], dict):
                                val_metrics = epoch_data['val_metrics']
                                auc_keys = ['auc', 'AUC', 'auc_score', 'roc_auc']
                                for key in auc_keys:
                                    if key in val_metrics:
                                        epoch_auc = val_metrics[key]
                                        break

                            if epoch_auc is None and 'metrics' in epoch_data:
                                metrics = epoch_data['metrics']
                                auc_keys = ['auc', 'AUC', 'auc_score', 'roc_auc']
                                for key in auc_keys:
                                    if key in metrics:
                                        epoch_auc = metrics[key]
                                        break

                            if epoch_auc is not None:
                                epoch_data['auc'] = float(epoch_auc) if not isinstance(epoch_auc, str) else epoch_auc
                                need_update = True

            if need_update:
                with open(summary_path, 'w') as f:
                    json.dump(summary, f, indent=4)
                print(f"Updated kfold_summary.json at {summary_path} with AUC information")

        except Exception as e:
            print(f"Warning: failed to enhance kfold_summary.json at {summary_path}: {e}")


def collect_auc_from_training_history(all_fold_results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[List[float]]]:
    """
    Collect AUC data for plotting.
    """
    auc_histories = {}

    for model_name, fold_results in all_fold_results.items():
        model_auc_histories = []

        for fold_result in fold_results:
            if not fold_result or 'train_history' not in fold_result:
                model_auc_histories.append([])
                continue

            train_history = fold_result['train_history']
            fold_auc_history = extract_auc_from_history(train_history)
            model_auc_histories.append(fold_auc_history)

        auc_histories[model_name] = model_auc_histories

    return auc_histories


def create_auc_training_curves(auc_histories: Dict[str, List[List[float]]],
                               experiment_root: str):
    """
    Create plots for AUC curves.
    """
    try:
        import matplotlib.pyplot as plt

        analysis_dir = os.path.join(experiment_root, 'bootstrap_analysis')
        auc_curve_dir = os.path.join(analysis_dir, 'auc_training_curves')
        os.makedirs(auc_curve_dir, exist_ok=True)

        for model_name, fold_aucs in auc_histories.items():
            if not fold_aucs or all(len(f) == 0 for f in fold_aucs):
                continue

            plt.figure(figsize=(12, 8))

            for fold_idx, fold_auc in enumerate(fold_aucs):
                if fold_auc:
                    plt.plot(range(1, len(fold_auc) + 1), fold_auc,
                             label=f'Fold {fold_idx+1}', alpha=0.7, linewidth=2)

            max_length = max(len(f) for f in fold_aucs if f)
            if max_length > 0:
                avg_auc = np.zeros(max_length)
                count = np.zeros(max_length)

                for fold_auc in fold_aucs:
                    if fold_auc:
                        for i, auc_val in enumerate(fold_auc):
                            if auc_val > 0:
                                avg_auc[i] += auc_val
                                count[i] += 1

                valid_indices = count > 0
                avg_auc[valid_indices] = avg_auc[valid_indices] / count[valid_indices]

                epochs = np.arange(1, max_length + 1)[valid_indices]
                plt.plot(epochs, avg_auc[valid_indices],
                         label='Average', color='black', linewidth=3, linestyle='--')

            plt.title(f'AUC Training Curves - {model_name}', fontsize=16, fontweight='bold')
            plt.xlabel('Epoch', fontsize=14)
            plt.ylabel('AUC', fontsize=14)
            plt.legend(fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.xticks(fontsize=12)
            plt.yticks(fontsize=12)

            plt.tight_layout()
            plt.savefig(os.path.join(auc_curve_dir, f'{model_name}_auc_curves.png'),
                        dpi=300, bbox_inches='tight')
            plt.savefig(os.path.join(auc_curve_dir, f'{model_name}_auc_curves.pdf'))
            plt.close()

            print(f"Created AUC training curves for {model_name}")

    except ImportError:
        print("Warning: matplotlib not installed. Skipping AUC training curves.")
    except Exception as e:
        print(f"Warning: failed to create AUC training curves: {e}")


# ======================
# MAIN EXECUTION
# ======================
if __name__ == "__main__":
    # --- FIX ISSUE 2 START: Clean Directory Structure ---
    # Directly use save_dir/task_name to prevent double nesting (e.g., PRD-LT/PRD-LT)
    save_dir_norm = os.path.normpath(args.save_dir)
    experiment_root = save_dir_norm if os.path.basename(save_dir_norm) == args.task_name else os.path.join(save_dir_norm, args.task_name)
    os.makedirs(experiment_root, exist_ok=True)
    # --- FIX ISSUE 2 END ---

    model_names_to_train = []
    if args.model_names and args.model_names.strip():
        model_names_to_train = [m.strip() for m in args.model_names.split(',') if m.strip()]
    else:
        model_names_to_train = [args.model_name]

    print(f"[INFO] Task: {args.task_name}")
    print(f"[INFO] Models to train: {model_names_to_train}")
    print(f"[INFO] Train samples: {len(train_df)}")
    if test_df is not None:
        print(f"[INFO] External test samples: {len(test_df)}")
    print(f"[INFO] Experiment root: {experiment_root}")

    existing_summaries = load_existing_summaries(experiment_root)
    all_summaries_map: Dict[str, Any] = {
        s['model_name']: s for s in existing_summaries if s.get('model_name')
    }
    all_fold_results: Dict[str, List[Dict[str, Any]]] = {
        s['model_name']: s.get('fold_results', []) for s in existing_summaries if s.get('model_name')
    }

    for mname in model_names_to_train:
        if mname not in all_summaries_map:
            print(f"\n[INFO] Training model: {mname}")
            summary = run_kfold_for_model(mname, train_df, experiment_root)
            all_summaries_map[mname] = summary
            all_fold_results[mname] = summary['fold_results']
        else:
            print(f"\n[INFO] Model {mname} already exists. Skipping training.")

    all_summaries = list(all_summaries_map.values())

    comparison_df = pd.DataFrame(all_summaries)
    comparison_csv_path = os.path.join(experiment_root, 'model_comparison.csv')
    comparison_df.to_csv(comparison_csv_path, index=False)

    print("\n========== All models finished training ==========")
    print(f"Model comparison saved to: {comparison_csv_path}")

    print("\n" + "="*60)
    print("Enhancing kfold_summary.json with AUC information")
    print("="*60)
    enhance_kfold_summary_with_auc(experiment_root)

    print("\n" + "="*60)
    print("Collecting AUC from training history")
    print("="*60)
    auc_histories = collect_auc_from_training_history(all_fold_results)

    if auc_histories:
        create_auc_training_curves(auc_histories, experiment_root)

    if len(all_fold_results) >= 1:
        print("\n" + "="*60)
        print("Starting Bootstrap Analysis")
        print("="*60)

        bootstrap_summary = perform_bootstrap_analysis(
            all_fold_results, experiment_root,
            n_iterations=getattr(args, "bootstrap_iterations", 1000)
        )

        if len(all_fold_results) >= 2:
            ttest_results = perform_bootstrap_ttest(bootstrap_summary, experiment_root)
            create_comparison_report(bootstrap_summary, ttest_results, experiment_root)
        else:
            print("\nOnly one model available. Skipping bootstrap t-tests.")

    if args.run_statistical_tests and len(all_fold_results) >= 2:
        perform_statistical_tests(all_fold_results, experiment_root)

    final_predictions_info = None
    if test_loader is not None:
        final_predictions_info = create_final_model_and_predict(
            all_summaries,
            experiment_root,
            ensemble_method=getattr(args, "ensemble_method", "average")
        )

    create_final_report(all_summaries, final_predictions_info, experiment_root)

    if args.visualize and test_loader is not None and len(all_summaries) > 0:
        best_idx = np.argmax([s['mean_val_acc'] for s in all_summaries])
        best_model_name = all_summaries[best_idx]['model_name']
        print(f"\n[Visualization] Using best model: {best_model_name} for Grad-CAM")

        model_dir = find_model_directory(experiment_root, best_model_name)
        if model_dir:
            best_fold_idx = np.argmax(all_summaries[best_idx]['fold_best_accs'])
            best_fold_path = os.path.join(
                model_dir, f'fold_{best_fold_idx}',
                f'{best_model_name}_fold{best_fold_idx}_best.pth'
            )

            if os.path.exists(best_fold_path):
                model = create_model(best_model_name, args.num_classes, args.pretrained).to(device)
                model = safe_load_model(model, best_fold_path, device)

                visualize_dir = os.path.join(experiment_root, 'visualizations')
                os.makedirs(visualize_dir, exist_ok=True)

                visualize_model(model, test_loader, save_dir=visualize_dir,
                                model_name=f"{best_model_name}_fold{best_fold_idx}")
        else:
            print(f"Warning: Could not find directory for model {best_model_name} for visualization")

    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE")
    print("="*60)
    print(f"All results saved to: {experiment_root}")
