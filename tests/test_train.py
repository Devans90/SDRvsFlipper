import numpy as np
import pytest

from rf_emitter.features import FEATURE_NAMES, BurstFeatures, write_features
from rf_emitter.train import (
    Standardiser,
    accuracy,
    class_weights,
    confusion_matrix,
    labelled,
    main,
    predict,
    split_by_session,
    split_warnings,
    train_model,
)


def row(
    device: str, session: str, value: float = 0.0, i: int = 0, button: str | None = None
) -> BurstFeatures:
    return BurstFeatures(
        capture=f"data/raw/{session}/{device}.cu8",
        session=session,
        device=device,
        button=button,
        burst_index=i,
        channel_hz=433.92e6,
        **{name: value for name in FEATURE_NAMES},
    )


def separable_rows(sessions: list[str], per_class: int = 6) -> list[BurstFeatures]:
    """Two devices that differ by a lot on every feature, in every session."""
    rng = np.random.default_rng(0)
    return [
        row(device, session, centre + rng.normal(scale=0.1), i)
        for session in sessions
        for device, centre in [("garage_a", -1.0), ("garage_b", 1.0)]
        for i in range(per_class)
    ]


def test_split_keeps_sessions_whole() -> None:
    rows = separable_rows(["s01", "s02", "s03"])
    train, test = split_by_session(rows, {"s03"})
    assert {r.session for r in train} == {"s01", "s02"}
    assert {r.session for r in test} == {"s03"}
    assert len(train) + len(test) == len(rows)


@pytest.mark.parametrize("test_sessions", [{"s09"}, {"s01", "s02"}])
def test_split_rejects_unknown_or_all_sessions(test_sessions) -> None:
    with pytest.raises(ValueError):
        split_by_session(separable_rows(["s01", "s02"]), test_sessions)


def test_standardiser_uses_training_statistics_only() -> None:
    # Column 0: train mean 1, std 1. Column 1: constant in train, so std falls back to 1.
    scale = Standardiser(np.array([[0.0, 5.0], [2.0, 5.0]]))
    np.testing.assert_allclose(scale(np.array([[1.0, 5.0], [3.0, 7.0]])), [[0, 0], [2, 2]])


def test_class_weights_balance_classes() -> None:
    w = class_weights(np.array([0, 0, 0, 1]), 2)
    np.testing.assert_allclose(w.numpy(), [4 / 6, 4 / 2])


def test_logistic_regression_learns_separable_data() -> None:
    x = np.r_[np.full((10, 2), -1.0), np.full((10, 2), 1.0)].astype(np.float32)
    y = np.r_[np.zeros(10), np.ones(10)].astype(np.int64)
    model, losses = train_model(x, y, 2, epochs=200, lr=0.05, weight_decay=0.0)
    assert accuracy(y, predict(model, x)) == 1.0
    assert losses[-1] < losses[0]


def test_confusion_matrix_rows_are_true_class() -> None:
    cm = confusion_matrix(np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 1, 0]), 2)
    np.testing.assert_array_equal(cm, [[1, 1], [1, 2]])


def test_split_warnings_flag_single_class_test_set() -> None:
    train = [row("garage_a", "s01"), row("garage_b", "s01")]
    test = [row("garage_a", "s02")]
    warnings = " ".join(split_warnings(train, test, "device"))
    assert "garage_b" in warnings  # no test bursts
    assert "fewer than 2 classes" in warnings


def test_labelled_drops_rows_without_that_label() -> None:
    rows = [row("fob", "s01", button="lock"), row("flipper", "s01")]
    assert [r.device for r in labelled(rows, "button")] == ["fob"]
    assert len(labelled(rows, "device")) == 2


def test_main_can_classify_buttons(tmp_path, monkeypatch, capsys) -> None:
    import mlflow

    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    # One device, two buttons that differ on every feature, plus an unlabelled replay.
    rng = np.random.default_rng(0)
    rows = [
        row("fob", session, centre + rng.normal(scale=0.1), i, button)
        for session in ["s01", "s02"]
        for button, centre in [("lock", -1.0), ("unlock", 1.0)]
        for i in range(6)
    ] + [row("flipper", "s01")]
    path = tmp_path / "features.jsonl"
    write_features(rows, path)

    main(["--features", str(path), "--test-sessions", "s02", "--label", "button", "--epochs", "200"])

    out = capsys.readouterr().out
    assert "test accuracy 1.00" in out
    assert "1 bursts have no button label" in out
    [run] = mlflow.search_runs(experiment_names=["burst-classifier"], output_format="list")
    assert run.data.params["label"] == "button"
    assert run.data.params["classes"] == "lock,unlock"


def test_main_logs_a_run_to_mlflow(tmp_path, monkeypatch, capsys) -> None:
    import mlflow

    monkeypatch.chdir(tmp_path)  # MLflow writes artifacts relative to the working directory
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    path = tmp_path / "features.jsonl"
    write_features(separable_rows(["s01", "s02"]), path)

    main(["--features", str(path), "--test-sessions", "s02", "--epochs", "200"])

    out = capsys.readouterr().out
    assert "test accuracy 1.00" in out
    [run] = mlflow.search_runs(experiment_names=["burst-classifier"], output_format="list")
    assert run.data.metrics["test_accuracy"] == 1.0
    assert run.data.params["test_sessions"] == "s02"
    artifacts = {a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id)}
    assert {"confusion_matrix.html", "weights.json", "model.pt"} <= artifacts
