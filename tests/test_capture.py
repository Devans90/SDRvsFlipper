from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from rf_emitter.capture import (
    CaptureMetadata,
    capture_paths,
    center_freq_hz,
    load_metadata,
    n_samples_for,
    parse_args,
    rtl_sdr_command,
    save_metadata,
)

WHEN = datetime(2026, 12, 28, 20, 0, 0, tzinfo=UTC)


def make_meta(**overrides) -> CaptureMetadata:
    fields = dict(
        device="garage_a",
        session="s01",
        distance_m=1.0,
        gain_db=20.0,
        sample_rate_hz=2.048e6,
        center_freq_hz=433.62e6,
        target_freq_hz=433.92e6,
        duration_s=5.0,
        n_samples=10_240_000,
        captured_at=WHEN,
    )
    return CaptureMetadata(**(fields | overrides))


def test_offset_tunes_below_target() -> None:
    assert center_freq_hz(433.92e6, 300e3) == pytest.approx(433.62e6)


def test_n_samples_for() -> None:
    assert n_samples_for(5, 2.048e6) == 10_240_000


def test_rtl_sdr_command() -> None:
    cmd = rtl_sdr_command(Path("out.cu8"), 433.62e6, 2.048e6, 20.7, 1000)
    assert cmd == [
        "rtl_sdr", "-f", "433620000", "-s", "2048000", "-g", "20.7", "-n", "1000", "out.cu8",
    ]


def test_capture_paths_group_by_session() -> None:
    cu8, js = capture_paths(Path("data/raw"), "s01", "garage_a", WHEN)
    assert cu8 == Path("data/raw/s01/garage_a_20261228T200000Z.cu8")
    assert js == cu8.with_suffix(".json")


def test_metadata_round_trip(tmp_path) -> None:
    meta = make_meta(notes="first test")
    path = tmp_path / "m.json"
    save_metadata(meta, path)
    assert load_metadata(path) == meta


@pytest.mark.parametrize(
    "overrides",
    [
        {"gain_db": 0},  # AGC: not allowed
        {"device": "../escape"},  # unsafe in a path
        {"distance_m": -1},
        {"unexpected": 1},
    ],
)
def test_metadata_rejects_bad_values(overrides) -> None:
    with pytest.raises(ValidationError):
        make_meta(**overrides)


def test_button_is_optional_and_round_trips(tmp_path) -> None:
    assert make_meta().button is None  # older captures have no button field
    meta = make_meta(button="unlock")
    path = tmp_path / "m.json"
    save_metadata(meta, path)
    assert load_metadata(path).button == "unlock"
    with pytest.raises(ValidationError):
        make_meta(button="../lock")


def test_button_argument() -> None:
    base = ["--device", "yaris_fob", "--session", "s02", "--distance", "1", "--gain", "10.7"]
    assert parse_args(base).button is None
    assert parse_args([*base, "--button", "lock"]).button == "lock"
