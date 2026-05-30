"""
train/train.py
3가지 실험 학습 스크립트
  1. Baseline  : Student 단독 학습
  2. Vanilla KD: Teacher soft label 활용
  3. Fisher KD : Feature-level Diagonal FIM 가중 증류
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

CKPT_DIR = os.path.join(os.path.dirname(__file__), "..", "experiments", "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)


# ── Loss 함수 ──────────────────────────────────────────────

def baseline_loss(pred, target):
    return F.mse_loss(pred, target)


def vanilla_kd_loss(student_pred, teacher_pred, target, alpha=0.5):
    task_loss = F.mse_loss(student_pred, target)
    kd_loss   = F.mse_loss(student_pred, teacher_pred.detach())
    return alpha * task_loss + (1 - alpha) * kd_loss


def fisher_kd_loss(student_pred, teacher_pred, target,
                   student_feat, teacher_feat, feature_importance,
                   alpha=0.5, beta=0.3):
    """
    Feature-level Fisher KD Loss

    Loss = α * MSE(student_pred, target)
         + (1-α) * MSE(student_pred, teacher_pred)
         + β * mean( FIM[:min_dim] * (student_feat - teacher_feat[:,:min_dim])² )

    - feature_importance: (teacher_hidden=128,) 중요도 벡터
    - student_feat : (batch, student_hidden=64)
    - teacher_feat : (batch, teacher_hidden=128)
    → min_dim=64 으로 맞춰서 비교
    """
    task_loss = F.mse_loss(student_pred, target)
    kd_loss   = F.mse_loss(student_pred, teacher_pred.detach())

    # 차원 맞추기
    min_dim = min(student_feat.shape[-1], teacher_feat.shape[-1])
    fim_w   = feature_importance[:min_dim]                         # (min_dim,)

    feat_diff  = student_feat[:, :min_dim] - teacher_feat[:, :min_dim].detach()
    feat_loss  = (fim_w * feat_diff.pow(2)).mean()

    total = alpha * task_loss + (1 - alpha) * kd_loss + beta * feat_loss
    return total, task_loss.item(), kd_loss.item(), feat_loss.item()


# ── 학습 루프 ──────────────────────────────────────────────

def train_one_epoch(mode, student, teacher, loader, optimizer, device,
                    feature_importance=None, alpha=0.5, beta=0.3):
    student.train()
    if teacher:
        teacher.eval()

    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        if mode == "baseline":
            pred, _ = student(x)
            loss    = baseline_loss(pred, y)

        elif mode == "vanilla_kd":
            pred, _          = student(x)
            with torch.no_grad():
                teacher_pred, _ = teacher(x)
            loss = vanilla_kd_loss(pred, teacher_pred, y, alpha)

        elif mode == "fisher_kd":
            pred, student_feat = student(x)
            with torch.no_grad():
                teacher_pred, teacher_feat = teacher(x)
            loss, *_ = fisher_kd_loss(
                pred, teacher_pred, y,
                student_feat, teacher_feat, feature_importance,
                alpha, beta
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_mse, total_mae = 0.0, 0.0
    for x, y in loader:
        x, y   = x.to(device), y.to(device)
        pred, _ = model(x)
        total_mse += F.mse_loss(pred, y).item()
        total_mae += (pred - y).abs().mean().item()
    return total_mse / len(loader), total_mae / len(loader)


def run_experiment(mode, student, teacher, train_loader, val_loader,
                   device, epochs=30, feature_importance=None,
                   lr=1e-3, alpha=0.5, beta=0.3):
    print(f"\n{'='*50}")
    print(f"🚀 실험: {mode.upper()}")
    print(f"{'='*50}")

    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    best_val_mse = float("inf")
    history      = {"train_loss": [], "val_mse": [], "val_mae": []}
    start_time   = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        train_loss = train_one_epoch(
            mode, student, teacher, train_loader, optimizer, device,
            feature_importance=feature_importance, alpha=alpha, beta=beta
        )
        val_mse, val_mae = evaluate(student, val_loader, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_mse"].append(val_mse)
        history["val_mae"].append(val_mae)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            ckpt_path    = os.path.join(CKPT_DIR, f"{mode}_best.pt")
            torch.save(student.state_dict(), ckpt_path)

        epoch_sec  = time.time() - epoch_start
        elapsed    = time.time() - start_time
        remaining  = epoch_sec * (epochs - epoch)
        best_mark  = " *" if val_mse == best_val_mse else ""
        print(f"  Epoch {epoch:3d}/{epochs} | "
              f"{epoch_sec:5.1f}s/epoch | "
              f"elapsed {elapsed:6.0f}s | eta {remaining:6.0f}s | "
              f"Train: {train_loss:.4f} | "
              f"Val MSE: {val_mse:.4f} | Val MAE: {val_mae:.4f}{best_mark}",
              flush=True)

    elapsed = time.time() - start_time
    history["train_time_sec"] = elapsed
    history["best_val_mse"]   = best_val_mse

    print(f"\n⏱  학습 시간: {elapsed:.1f}초")
    print(f"✅ Best Val MSE: {best_val_mse:.4f}")
    return history
