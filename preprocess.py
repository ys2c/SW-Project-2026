"""
preprocess.py
M5 데이터 로딩 및 전처리
- CA_1 store만 사용 (메모리 절약)
- 슬라이딩 윈도우로 시계열 시퀀스 생성
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

SEQ_LEN     = 28
PRED_LEN    = 7
TRAIN_RATIO = 0.7
VAL_RATIO   = 0.15


def load_data(store_id="CA_1"):
    print(f"[1/4] 데이터 로딩 중... (store: {store_id})")
    sales    = pd.read_csv(os.path.join(DATA_DIR, "sales_train_validation.csv"))
    calendar = pd.read_csv(os.path.join(DATA_DIR, "calendar.csv"))
    prices   = pd.read_csv(os.path.join(DATA_DIR, "sell_prices.csv"))

    sales = sales[sales["store_id"] == store_id].reset_index(drop=True)
    print(f"  → 아이템 수: {len(sales)}")

    day_cols   = [c for c in sales.columns if c.startswith("d_")]
    sales_vals = sales[day_cols].values.astype(np.float32)
    print(f"  → 시계열 길이: {sales_vals.shape[1]}일")
    return sales_vals, sales, calendar, prices


def add_calendar_features(calendar):
    print("[2/4] 캘린더 피처 생성 중...")
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal["weekday_enc"] = cal["weekday"].map(
        {"Saturday":0,"Sunday":1,"Monday":2,"Tuesday":3,
         "Wednesday":4,"Thursday":5,"Friday":6}
    )
    cal["month"]      = cal["date"].dt.month
    cal["event_flag"] = cal["event_name_1"].notna().astype(int)
    cal["snap_flag"]  = cal["snap_CA"].fillna(0).astype(int)

    feat_cols = ["weekday_enc", "month", "event_flag", "snap_flag"]
    return cal[feat_cols].values.astype(np.float32)


def make_sequences(sales_vals, cal_feats):
    print("[3/4] 슬라이딩 윈도우 생성 중...")
    n_items, n_days = sales_vals.shape

    X_list, y_list = [], []
    for i in range(n_days - SEQ_LEN - PRED_LEN + 1):
        x_sales    = sales_vals[:, i : i + SEQ_LEN]
        x_cal      = np.tile(cal_feats[i : i + SEQ_LEN], (n_items, 1, 1))
        x_sales_3d = x_sales[:, :, np.newaxis]
        x          = np.concatenate([x_sales_3d, x_cal], axis=-1)
        y          = sales_vals[:, i + SEQ_LEN : i + SEQ_LEN + PRED_LEN]
        X_list.append(x)
        y_list.append(y)

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    print(f"  → X shape: {X.shape}, y shape: {y.shape}")
    return X, y


def split_and_scale(X, y):
    print("[4/4] 데이터 분할 및 정규화 중...")
    n       = len(X)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    X_train, y_train = X[:n_train],               y[:n_train]
    X_val,   y_val   = X[n_train:n_train+n_val],  y[n_train:n_train+n_val]
    X_test,  y_test  = X[n_train+n_val:],         y[n_train+n_val:]

    scaler = StandardScaler()
    X_train[:, :, 0] = scaler.fit_transform(X_train[:, :, 0])
    X_val[:, :, 0]   = scaler.transform(X_val[:, :, 0])
    X_test[:, :, 0]  = scaler.transform(X_test[:, :, 0])

    print(f"  → Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler


class M5Dataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_dataloaders(batch_size=64):
    sales_vals, _, calendar, _ = load_data()
    cal_feats = add_calendar_features(calendar)
    cal_feats = cal_feats[:sales_vals.shape[1]]

    X, y = make_sequences(sales_vals, cal_feats)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te), scaler = split_and_scale(X, y)

    train_loader = DataLoader(M5Dataset(X_tr, y_tr), batch_size=batch_size, shuffle=True,
                             num_workers=4, pin_memory=True)
    val_loader   = DataLoader(M5Dataset(X_val, y_val), batch_size=batch_size,
                             num_workers=4, pin_memory=True)
    test_loader  = DataLoader(M5Dataset(X_te, y_te), batch_size=batch_size,
                             num_workers=4, pin_memory=True)

    input_size = X_tr.shape[-1]
    return train_loader, val_loader, test_loader, scaler, input_size


if __name__ == "__main__":
    train_loader, val_loader, test_loader, scaler, input_size = get_dataloaders()
    print(f"\n✅ 완료! input_size={input_size}")
    x, y = next(iter(train_loader))
    print(f"  배치 X: {x.shape}, y: {y.shape}")
