"""Train a simple burst classifier, split by recording session, logged to MLflow.

Multinomial logistic regression (one linear layer + softmax) on standardised features.
Deliberately simple: with this few bursts anything bigger just memorises, and the
weights are readable, which matters when hunting for leakage.

Run after `uv run features`:
    uv run train --test-sessions s01                  # which transmitter (device)
    uv run train --test-sessions s01 --label button   # which button
Browse runs with:
    uv run mlflow ui
"""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import mlflow
import numpy as np
import plotly.graph_objects as go
import torch
from torch import nn

from rf_emitter.features import FEATURE_NAMES, FEATURES_PATH, BurstFeatures, load_features

EXPERIMENT = "burst-classifier"
# Metadata fields that can be the class label.
LABELS = ("device", "button")


def label_of(row: BurstFeatures, label: str) -> str | None:
    return getattr(row, label)


def labelled(rows: list[BurstFeatures], label: str) -> list[BurstFeatures]:
    """Rows that have a value for this label (e.g. Flipper replays have no button)."""
    return [r for r in rows if label_of(r, label) is not None]


def split_by_session(
    rows: list[BurstFeatures], test_sessions: set[str]
) -> tuple[list[BurstFeatures], list[BurstFeatures]]:
    """Whole sessions go to test; never split one session's bursts across both sides."""
    sessions = {r.session for r in rows}
    if missing := test_sessions - sessions:
        raise ValueError(f"test sessions not in data: {sorted(missing)}")
    if not sessions - test_sessions:
        raise ValueError("no sessions left for training")
    train = [r for r in rows if r.session not in test_sessions]
    test = [r for r in rows if r.session in test_sessions]
    return train, test


def to_arrays(
    rows: list[BurstFeatures], classes: list[str], label: str
) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([r.vector() for r in rows], dtype=np.float32).reshape(len(rows), len(FEATURE_NAMES))
    y = np.array([classes.index(label_of(r, label)) for r in rows], dtype=np.int64)
    return x, y


class Standardiser:
    """Zero mean, unit variance, with statistics from the training set only.

    Fitting on train + test would let test-set information shape the model: a
    textbook leak.
    """

    def __init__(self, x_train: np.ndarray) -> None:
        self.mean = x_train.mean(axis=0)
        std = x_train.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)  # a constant feature stays 0, not NaN

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


def class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights, so 17 fob bursts don't drown out 2 Flipper bursts."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    weights = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    return torch.tensor(weights, dtype=torch.float32)


def train_model(
    x: np.ndarray, y: np.ndarray, n_classes: int, epochs: int, lr: float, weight_decay: float,
    seed: int = 0,
) -> tuple[nn.Linear, list[float]]:
    """Full-batch training: the whole training set is one batch."""
    torch.manual_seed(seed)
    model = nn.Linear(x.shape[1], n_classes)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(y, n_classes))
    # weight_decay (L2) keeps weights small: with separable data they'd otherwise grow forever.
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    losses = []
    for _ in range(epochs):
        optimiser.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return model, losses


def predict(model: nn.Linear, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.from_numpy(x)).argmax(dim=1).numpy()


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred)) if y_true.size else float("nan")


def confusion_figure(cm: np.ndarray, classes: list[str], title: str) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=classes,
            y=classes,
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="predicted",
        yaxis_title="true",
        yaxis={"autorange": "reversed"},  # first class at the top, like a printed matrix
    )
    return fig


def split_warnings(
    train: list[BurstFeatures], test: list[BurstFeatures], label: str
) -> list[str]:
    """Ways this split can't measure what we want. Logged with the run, not hidden."""
    train_classes = {label_of(r, label) for r in train}
    test_classes = {label_of(r, label) for r in test}
    warnings = []
    if unseen := test_classes - train_classes:
        warnings.append(f"test classes never seen in training: {sorted(unseen)}")
    if absent := train_classes - test_classes:
        warnings.append(f"classes with no test bursts (accuracy says nothing about them): {sorted(absent)}")
    if len(test_classes) < 2:
        warnings.append("test set has fewer than 2 classes: predicting one class scores 100%")
    for cls, n in Counter(label_of(r, label) for r in train).items():
        if n < 10:
            warnings.append(f"only {n} training bursts for {cls}")
    return warnings


def weights_table(model: nn.Linear, classes: list[str]) -> dict[str, dict[str, float]]:
    """Weight per class per standardised feature: big magnitude = the model leans on it."""
    w = model.weight.detach().numpy()
    return {c: dict(zip(FEATURE_NAMES, map(float, w[i]))) for i, c in enumerate(classes)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a burst classifier with a session split.")
    p.add_argument("--features", type=Path, default=FEATURES_PATH)
    p.add_argument("--test-sessions", nargs="+", required=True, help="sessions held out for test")
    p.add_argument("--label", choices=LABELS, default="device", help="what to classify")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    all_rows = load_features(args.features)
    rows = labelled(all_rows, args.label)
    if not rows:
        raise SystemExit(f"no bursts have a {args.label!r} label yet")
    train, test = split_by_session(rows, set(args.test_sessions))
    # Classes come from training only: the model can't predict a class it never saw.
    classes = sorted({label_of(r, args.label) for r in train})
    test = [r for r in test if label_of(r, args.label) in classes]
    warnings = split_warnings(train, test, args.label)
    if dropped := len(all_rows) - len(rows):
        warnings.append(f"{dropped} bursts have no {args.label} label and were left out")

    x_train, y_train = to_arrays(train, classes, args.label)
    x_test, y_test = to_arrays(test, classes, args.label)
    scale = Standardiser(x_train)
    model, losses = train_model(
        scale(x_train), y_train, len(classes), args.epochs, args.lr, args.weight_decay, args.seed
    )
    train_pred, test_pred = predict(model, scale(x_train)), predict(model, scale(x_test))
    cm = confusion_matrix(y_test, test_pred, len(classes))

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params(
            {
                "model": "logistic_regression",
                "label": args.label,
                "features": ",".join(FEATURE_NAMES),
                "train_sessions": ",".join(sorted({r.session for r in train})),
                "test_sessions": ",".join(sorted(args.test_sessions)),
                "classes": ",".join(classes),
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "seed": args.seed,
                "n_train": len(train),
                "n_test": len(test),
            }
        )
        mlflow.log_metrics(
            {
                "train_accuracy": accuracy(y_train, train_pred),
                "test_accuracy": accuracy(y_test, test_pred),
                "final_loss": losses[-1],
            }
        )
        mlflow.set_tag("split_warnings", " | ".join(warnings) or "none")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            title = f"{args.label}, test sessions {', '.join(args.test_sessions)}"
            confusion_figure(cm, classes, title).write_html(
                out / "confusion_matrix.html"
            )
            (out / "weights.json").write_text(json.dumps(weights_table(model, classes), indent=2))
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "features": FEATURE_NAMES,
                    "mean": scale.mean,
                    "std": scale.std,
                },
                out / "model.pt",
            )
            mlflow.log_artifacts(str(out))
        run_id = mlflow.active_run().info.run_id

    print(f"label: {args.label}")
    print(f"train {len(train)} bursts {dict(Counter(label_of(r, args.label) for r in train))}")
    print(f"test  {len(test)} bursts {dict(Counter(label_of(r, args.label) for r in test))}")
    print(f"train accuracy {accuracy(y_train, train_pred):.2f}, test accuracy {accuracy(y_test, test_pred):.2f}")
    print("confusion (rows true, cols predicted):", classes)
    print(cm)
    print("standardised weights:")
    for c, w in weights_table(model, classes).items():
        print(f"  {c}: " + ", ".join(f"{k} {v:+.2f}" for k, v in w.items()))
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"MLflow run {run_id} in experiment '{EXPERIMENT}' (uv run mlflow ui)")


if __name__ == "__main__":
    main()
