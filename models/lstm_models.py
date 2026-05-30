"""
models/lstm_models.py
Teacher (2-layer LSTM) & Student (1-layer GRU)
- forward()가 (pred, hidden_feat) 튜플 반환
- hidden_feat: 마지막 타임스텝 hidden state → Feature-level FIM에 사용
"""

import torch
import torch.nn as nn


class TeacherLSTM(nn.Module):
    """Teacher: 2-layer LSTM, hidden_size=128"""
    def __init__(self, input_size=5, hidden_size=128, pred_len=7, dropout=0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.pred_len    = pred_len

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = 2,
            batch_first = True,
            dropout     = dropout
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, pred_len)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, (h_n, _) = self.lstm(x)
        hidden_feat   = h_n[-1]          # 마지막 레이어 hidden state: (batch, hidden_size)
        pred          = self.fc(hidden_feat)
        return pred, hidden_feat          # ← 튜플 반환


class StudentGRU(nn.Module):
    """Student: 1-layer GRU, hidden_size=64 (경량화)"""
    def __init__(self, input_size=5, hidden_size=64, pred_len=7):
        super().__init__()
        self.hidden_size = hidden_size
        self.pred_len    = pred_len

        self.gru = nn.GRU(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = 1,
            batch_first = True
        )
        self.fc = nn.Linear(hidden_size, pred_len)

    def forward(self, x):
        out, h_n      = self.gru(x)
        hidden_feat   = h_n[-1]          # (batch, hidden_size)
        pred          = self.fc(hidden_feat)
        return pred, hidden_feat          # ← 튜플 반환


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train


if __name__ == "__main__":
    teacher = TeacherLSTM()
    student = StudentGRU()

    t_total, _ = count_params(teacher)
    s_total, _ = count_params(student)
    print(f"Teacher 파라미터: {t_total:,}")
    print(f"Student 파라미터: {s_total:,}")
    print(f"경량화 비율: {t_total/s_total:.1f}x")

    x = torch.randn(32, 28, 5)
    pred_t, feat_t = teacher(x)
    pred_s, feat_s = student(x)
    print(f"\nTeacher pred: {pred_t.shape}, hidden: {feat_t.shape}")
    print(f"Student pred: {pred_s.shape}, hidden: {feat_s.shape}")
