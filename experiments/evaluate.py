"""
experiments/evaluate.py
3가지 실험 결과 비교 및 시각화
"""

import os
import json
import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

RESULT_DIR = os.path.join(os.path.dirname(__file__))
os.makedirs(RESULT_DIR, exist_ok=True)


def save_history(history, mode):
    path = os.path.join(RESULT_DIR, f"{mode}_history.json")
    clean = {k: (float(v) if isinstance(v, (float, int)) else [float(i) for i in v])
             for k, v in history.items()}
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)
    print(f"💾 히스토리 저장: {path}")


def load_history(mode):
    path = os.path.join(RESULT_DIR, f"{mode}_history.json")
    with open(path) as f:
        return json.load(f)


def model_size_kb(model):
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    return total / 1024


def print_comparison_table(results, model_sizes):
    print("\n" + "="*70)
    print(f"{'실험':^15} | {'Val MSE':^10} | {'Val MAE':^10} | {'학습시간(s)':^12} | {'모델크기(KB)':^12}")
    print("="*70)
    for mode, hist in results.items():
        mse  = hist["best_val_mse"]
        mae  = min(hist["val_mae"])
        t    = hist["train_time_sec"]
        size = model_sizes.get(mode, 0)
        print(f"  {mode:<13} | {mse:^10.4f} | {mae:^10.4f} | {t:^12.1f} | {size:^12.1f}")
    print("="*70)


def plot_learning_curves(results, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = {"baseline": "#2196F3", "vanilla_kd": "#FF9800", "fisher_kd": "#4CAF50"}
    labels = {"baseline": "Baseline", "vanilla_kd": "Vanilla KD", "fisher_kd": "Fisher KD (Ours)"}

    for mode, hist in results.items():
        c      = colors.get(mode, "gray")
        l      = labels.get(mode, mode)
        epochs = range(1, len(hist["val_mse"]) + 1)
        axes[0].plot(epochs, hist["train_loss"], label=l, color=c, linewidth=2)
        axes[1].plot(epochs, hist["val_mse"],    label=l, color=c, linewidth=2)

    for ax, title, ylabel in zip(axes,
                                  ["Train Loss", "Validation MSE"],
                                  ["Loss", "MSE"]):
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.suptitle("Fisher KD vs Baselines — M5 Demand Forecasting", fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"📊 학습 곡선 저장: {save_path}")
    plt.show()


def plot_bar_comparison(results, model_sizes, save_path=None):
    modes  = list(results.keys())
    labels = {"baseline": "Baseline", "vanilla_kd": "Vanilla KD", "fisher_kd": "Fisher KD"}
    colors = ["#2196F3", "#FF9800", "#4CAF50"]

    mse_vals  = [results[m]["best_val_mse"]   for m in modes]
    time_vals = [results[m]["train_time_sec"] for m in modes]
    size_vals = [model_sizes.get(m, 0)        for m in modes]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, vals, title, ylabel in zip(
        axes,
        [mse_vals, time_vals, size_vals],
        ["Validation MSE ↓", "Train Time (s) ↓", "Model Size (KB) ↓"],
        ["MSE", "Seconds", "KB"]
    ):
        bars = ax.bar([labels[m] for m in modes], vals,
                      color=colors, edgecolor="white", width=0.5)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.02,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=10)

    plt.suptitle("Performance-Efficiency Trade-off Comparison", fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"📊 막대 그래프 저장: {save_path}")
    plt.show()
