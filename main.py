"""
main.py
전체 파이프라인 실행
  1. 데이터 로드
  2. Teacher 학습
  3. Feature-level FIM 계산
  4. 3가지 실험 (Baseline / Vanilla KD / Fisher KD)
  5. 결과 비교 및 시각화
"""

import os
import time
import torch
import torch.nn as nn

from preprocess            import get_dataloaders
from models.lstm_models    import TeacherLSTM, StudentGRU, count_params
from train.compute_fim     import compute_feature_fim, save_fim, load_fim
from train.train           import run_experiment, evaluate
from experiments.evaluate  import (save_history, print_comparison_table,
                                   plot_learning_curves, plot_bar_comparison,
                                   model_size_kb)

# ── 디바이스 설정 ───────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"✅ CUDA 사용: {name}")
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        print("✅ MPS (Apple Silicon) 사용")
        return torch.device("mps")
    print("⚠️  GPU 없음 → CPU 사용")
    return torch.device("cpu")


# ── Teacher 학습 ────────────────────────────────────────────
def train_teacher(teacher, train_loader, val_loader, device, epochs=30, lr=1e-3):
    print("\n" + "="*50)
    print("🎓 Teacher 모델 학습")
    print("="*50)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(teacher.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    best_val   = float("inf")
    ckpt_path  = "experiments/checkpoints/teacher_best.pt"
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        teacher.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred, _ = teacher(x)
            loss    = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        teacher.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y     = x.to(device), y.to(device)
                pred, _  = teacher(x)
                val_loss += criterion(pred, y).item()
        val_loss /= len(val_loader)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(teacher.state_dict(), ckpt_path)

        epoch_sec = time.time() - epoch_start
        elapsed   = time.time() - start_time
        remaining = epoch_sec * (epochs - epoch)
        best_mark = " *" if val_loss == best_val else ""
        print(f"  Epoch {epoch:3d}/{epochs} | "
              f"{epoch_sec:5.1f}s/epoch | "
              f"elapsed {elapsed:6.0f}s | eta {remaining:6.0f}s | "
              f"Train: {total_loss/len(train_loader):.4f} | Val: {val_loss:.4f}{best_mark}",
              flush=True)

    teacher.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    print(f"✅ Teacher 최종 Val MSE: {best_val:.4f}")
    return teacher


# ── 메인 ────────────────────────────────────────────────────
def main():
    EPOCHS      = 30
    BATCH_SIZE  = 512
    LR          = 1e-3
    FIM_BATCHES = 150
    FIM_PATH    = "experiments/fim.pt"

    device = get_device()

    # 1. 데이터
    print("\n📦 데이터 준비 중...")
    train_loader, val_loader, test_loader, scaler, input_size = get_dataloaders(BATCH_SIZE)
    print(f"   input_size: {input_size}")

    # 2. Teacher
    teacher = TeacherLSTM(input_size=input_size).to(device)
    t_params, _ = count_params(teacher)
    print(f"\n🏫 Teacher 파라미터: {t_params:,}")

    teacher = train_teacher(teacher, train_loader, val_loader, device, EPOCHS, LR)

    # 3. Feature-level FIM
    if os.path.exists(FIM_PATH):
        print(f"\n📂 캐시된 FIM 로드: {FIM_PATH}")
        feature_importance = load_fim(FIM_PATH, device)
    else:
        feature_importance = compute_feature_fim(
            teacher, train_loader, device, n_batches=FIM_BATCHES
        )
        save_fim(feature_importance, FIM_PATH)

    # 4. 3가지 실험
    results     = {}
    model_sizes = {}

    for mode in ["baseline", "vanilla_kd", "fisher_kd"]:
        student  = StudentGRU(input_size=input_size).to(device)

        history = run_experiment(
            mode               = mode,
            student            = student,
            teacher            = teacher if mode != "baseline" else None,
            train_loader       = train_loader,
            val_loader         = val_loader,
            device             = device,
            epochs             = EPOCHS,
            feature_importance = feature_importance if mode == "fisher_kd" else None,
            lr                 = LR,
        )

        # Test 평가
        ckpt = f"experiments/checkpoints/{mode}_best.pt"
        student.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        test_mse, test_mae = evaluate(student, test_loader, device)
        history["test_mse"] = test_mse
        history["test_mae"] = test_mae
        print(f"  📊 Test MSE: {test_mse:.4f} | Test MAE: {test_mae:.4f}")

        save_history(history, mode)
        results[mode]     = history
        model_sizes[mode] = model_size_kb(student)

    print(f"\n🏫 Teacher 크기: {model_size_kb(teacher):.1f} KB")
    print(f"📚 Student 크기: {list(model_sizes.values())[0]:.1f} KB")

    # 5. 결과 비교
    print_comparison_table(results, model_sizes)
    plot_learning_curves(results, save_path="experiments/learning_curves.png")
    plot_bar_comparison(results, model_sizes, save_path="experiments/bar_comparison.png")

    print("\n🎉 모든 실험 완료!")


if __name__ == "__main__":
    main()
