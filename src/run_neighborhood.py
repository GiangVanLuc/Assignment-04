"""Phép tích chập có khai thác quan hệ lân cận không?

So sánh mỗi mạng trên dữ liệu gốc và trên dữ liệu bị xáo trộn thứ tự đầu vào (cùng một hoán vị cho mọi mẫu).
Nếu mạng tận dụng quan hệ lân cận, xáo trộn phải làm Macro-F1 giảm.

  * Wine, Breast Cancer: Softmax và Conv1D
  * Digits (ảnh 8x8)   : Conv1D (3.754 tham số) và Conv2D (3.710 tham số)

Mỗi cấu hình chạy với 10 giá trị khởi tạo trên cùng một cách chia 60/20/20. Dữ liệu có sẵn trong scikit-learn.
Chạy: python src/run_neighborhood.py   ->  results/neighborhood/results.json
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

SEEDS = range(10)
EPOCHS, LR, BATCH = 22, 0.009, 64
OUT = Path(__file__).resolve().parents[1] / "results" / "neighborhood"
DATASETS = {"Digits": load_digits, "Wine": load_wine, "Breast Cancer": load_breast_cancer}


def split(loader):
    """Chia 60/20/20 có phân tầng; bộ chuẩn hóa chỉ ước lượng trên tập huấn luyện."""
    X, y = loader(return_X_y=True)
    X_train, X_rest, y_train, y_rest = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
    _, X_test, _, y_test = train_test_split(X_rest, y_rest, test_size=0.5, random_state=42, stratify=y_rest)
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), y_train, scaler.transform(X_test), y_test


def build(kind, length, classes):
    if kind == "softmax":
        return nn.Linear(length, classes)
    if kind == "conv1d":
        return nn.Sequential(nn.Unflatten(1, (1, length)), nn.Conv1d(1, 6, 3), nn.ReLU(), nn.Flatten(),
                             nn.Linear((length - 2) * 6, classes))
    return nn.Sequential(nn.Unflatten(1, (1, 8, 8)), nn.Conv2d(1, 10, 3), nn.ReLU(), nn.Flatten(),
                         nn.Linear(360, classes))


def train_and_score(kind, X_train, y_train, X_test, y_test, seed):
    torch.manual_seed(seed)
    model = build(kind, X_train.shape[1], len(set(y_train)))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    X = torch.tensor(X_train.astype("float32"))
    y = torch.tensor(y_train).long()
    order = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(X), generator=order).split(BATCH):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(X[batch]), y[batch]).backward()
            optimizer.step()
    with torch.no_grad():
        pred = model(torch.tensor(X_test.astype("float32"))).argmax(1).numpy()
    return float(f1_score(y_test, pred, average="macro"))


def gradient_check():
    """Sai lệch tương đối lớn nhất giữa gradient giải tích của kernel Conv1D và sai phân trung tâm."""
    rng = np.random.default_rng(0)
    L, K, N = 12, 3, 8
    X, y = rng.normal(size=(N, L)), rng.integers(0, K, N)
    W, b = rng.normal(size=(6, 3)) * 0.5, rng.normal(size=6) * 0.1
    D, d = rng.normal(size=((L - 2) * 6, K)) * 0.3, np.zeros(K)
    windows = np.stack([X[:, i:i + 3] for i in range(L - 2)], 1)

    def forward(W):
        z = np.einsum("ntk,fk->ntf", windows, W) + b
        h = np.maximum(z, 0).reshape(N, -1)
        logits = h @ D + d
        logits = logits - logits.max(1, keepdims=True)
        p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        return z, p, -np.log(p[np.arange(N), y]).mean()

    z, p, _ = forward(W)
    dz = (((p - np.eye(K)[y]) / N) @ D.T).reshape(-1, L - 2, 6) * (z > 0)
    analytic = np.einsum("ntf,ntk->fk", dz, windows)
    numeric = np.zeros_like(analytic)
    for i in np.ndindex(W.shape):
        plus, minus = W.copy(), W.copy()
        plus[i] += 1e-5
        minus[i] -= 1e-5
        numeric[i] = (forward(plus)[2] - forward(minus)[2]) / 2e-5
    return float((abs(numeric - analytic) / (abs(numeric) + abs(analytic) + 1e-12)).max())


def main():
    results = {"config": {"seeds": list(SEEDS), "epochs": EPOCHS, "lr": LR, "batch": BATCH},
               "gradient_check_max_relative_error": gradient_check(), "macro_f1": {}}
    print("gradient check:", results["gradient_check_max_relative_error"])
    for name, loader in DATASETS.items():
        X_train, y_train, X_test, y_test = split(loader)
        length = X_train.shape[1]
        kinds = ["softmax", "conv1d"] + (["conv2d"] if name == "Digits" else [])
        for kind in kinds:
            for shuffled in ([False] if kind == "softmax" else [False, True]):
                runs = []
                for seed in SEEDS:
                    order = np.random.default_rng(100 + seed).permutation(length) if shuffled else np.arange(length)
                    runs.append(train_and_score(kind, X_train[:, order], y_train, X_test[:, order], y_test, seed))
                key = f"{name}/{kind}{'/shuffled' if shuffled else ''}"
                results["macro_f1"][key] = {"mean": round(float(np.mean(runs)), 4), "sd": round(float(np.std(runs, ddof=1)), 4),
                                            "runs": [round(r, 4) for r in runs]}
                print(f"{key:32s} {np.mean(runs):.3f} ± {np.std(runs, ddof=1):.3f}", flush=True)
    a, b = (np.array(results["macro_f1"][f"Digits/{k}"]["runs"]) for k in ("conv2d", "conv1d"))
    results["digits_conv2d_better_than_conv1d"] = f"{int((a > b).sum())}/{len(a)}"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
