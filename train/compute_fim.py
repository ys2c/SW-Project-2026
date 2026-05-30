"""
train/compute_fim.py
Feature-level Diagonal FIM 계산
- Teacher의 hidden state 각 차원에 대한 중요도 추출
- feature_importance: (hidden_size,) 벡터
"""

import torch
import torch.nn as nn
from tqdm import tqdm


def compute_feature_fim(model, dataloader, device, n_batches=None):
    """
    Feature-level Diagonal FIM 계산

    hidden state h의 각 차원 i에 대해:
        F_i ≈ E[(∂L/∂h_i)²]

    Args:
        model      : Teacher 모델 (학습 완료 상태)
        dataloader : train_loader
        device     : cuda / mps / cpu
        n_batches  : 계산에 사용할 배치 수 (None이면 전체)

    Returns:
        feature_importance: Tensor (hidden_size,) — 각 차원의 중요도
    """
    model.eval()
    criterion = nn.MSELoss()

    hidden_size       = model.hidden_size
    fim_accum         = torch.zeros(hidden_size, device=device)
    total_batches     = 0

    print("📐 Feature-level Diagonal FIM 계산 중...")
    for batch_idx, (x, y) in enumerate(tqdm(dataloader)):
        if n_batches and batch_idx >= n_batches:
            break

        x, y = x.to(device), y.to(device)

        # hidden_feat에 대한 gradient 추적
        pred, hidden_feat = model(x)
        hidden_feat       = hidden_feat.detach().requires_grad_(True)

        # hidden_feat → pred 다시 계산 (gradient flow 위해)
        pred_from_feat = model.fc(hidden_feat)
        loss           = criterion(pred_from_feat, y)
        loss.backward()

        if hidden_feat.grad is not None:
            # gradient²의 배치 평균: (hidden_size,)
            fim_accum += hidden_feat.grad.pow(2).mean(dim=0)

        total_batches += 1

    # 전체 평균
    feature_importance = fim_accum / total_batches

    print(f"\n✅ Feature FIM 계산 완료!")
    print(f"  사용 배치 수 : {total_batches}")
    print(f"  중요도 평균  : {feature_importance.mean().item():.6f}")
    print(f"  중요도 최대  : {feature_importance.max().item():.6f}")
    print(f"  중요도 최소  : {feature_importance.min().item():.6f}")

    return feature_importance   # shape: (hidden_size=128,)


def save_fim(fim, path):
    torch.save(fim, path)
    print(f"💾 FIM 저장: {path}")


def load_fim(path, device):
    fim = torch.load(path, map_location=device, weights_only=True)
    print(f"📂 FIM 로드: {path}")
    return fim
