import json
from pathlib import Path

import pytest

import plotly.graph_objects as go

from rf_emitter.process import (
    BURST_COLOR,
    CUT_BURST_COLOR,
    PROCESSOR_VERSION,
    add_burst_boxes,
    find_unprocessed,
    main,
    plot_path,
    summary_path,
)
from synthetic import add_fsk, add_ook, channels_and_bursts, noise, samples, tone, write_capture


def mark_done(
    capture: Path, raw: Path, interim: Path, plot: bool = True, version: int = PROCESSOR_VERSION
) -> None:
    out = summary_path(capture, raw, interim)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"processor_version": version}))
    if plot:
        plot_path(capture, raw, interim).write_text("<html></html>")


def test_output_paths_mirror_raw_layout() -> None:
    capture, raw, interim = Path("data/raw/s00/x.cu8"), Path("data/raw"), Path("data/interim")
    assert summary_path(capture, raw, interim) == Path("data/interim/s00/x.summary.json")
    assert plot_path(capture, raw, interim) == Path("data/interim/s00/x.html")


def test_find_unprocessed_skips_done_and_metadata_less(tmp_path) -> None:
    raw, interim = tmp_path / "raw", tmp_path / "interim"
    done = write_capture(raw, "s01", "a", tone(300e3, 2048))
    new = write_capture(raw, "s01", "b", tone(300e3, 2048))
    orphan = raw / "s01" / "c.cu8"  # no .json: capture was interrupted
    orphan.write_bytes(b"\x80\x80")
    mark_done(done, raw, interim)

    assert find_unprocessed(raw, interim) == [new]
    assert find_unprocessed(raw, interim, force=True) == [done, new]


@pytest.mark.parametrize(
    "plot, version",
    [
        (False, PROCESSOR_VERSION),  # summary without a plot
        (True, PROCESSOR_VERSION - 1),  # written by an older version
    ],
)
def test_incomplete_or_stale_outputs_are_redone(tmp_path, plot, version) -> None:
    raw, interim = tmp_path / "raw", tmp_path / "interim"
    capture = write_capture(raw, "s01", "a", tone(300e3, 2048))
    mark_done(capture, raw, interim, plot=plot, version=version)
    assert find_unprocessed(raw, interim) == [capture]


def test_burst_boxes_outline_each_burst_and_mark_cut_ones() -> None:
    n = samples(0.6)
    iq = noise(n)
    add_fsk(iq, 306e3, samples(0.1), samples(0.3))
    add_fsk(iq, 306e3, samples(0.45), n)  # runs off the end
    channels, bursts = channels_and_bursts(iq)
    fig = go.Figure()

    add_burst_boxes(fig, bursts, channels)

    complete, cut = fig.layout.shapes
    assert (complete.x0, complete.x1) == (bursts[0].start_s, bursts[0].end_s)
    assert complete.y0 < bursts[0].channel_hz / 1e6 < complete.y1
    assert complete.line.color == BURST_COLOR
    assert (cut.line.color, cut.line.dash) == (CUT_BURST_COLOR, "dash")
    assert [s.label.text for s in fig.layout.shapes] == ["1", "2"]


def test_main_processes_once(tmp_path, capsys) -> None:
    raw, interim = tmp_path / "raw", tmp_path / "interim"
    iq = noise(samples(0.4))
    add_ook(iq, 306e3, start=samples(0.1), n_bits=60)
    cu8 = write_capture(raw, "s01", "garage_a_x", iq)
    args = ["--raw-root", str(raw), "--interim-root", str(interim)]

    main(args)
    summary = json.loads(summary_path(cu8, raw, interim).read_text())
    assert summary["metadata"]["device"] == "garage_a"
    assert len(summary["channels"]) == 1
    assert len(summary["bursts"]) == 1
    assert "<html" in plot_path(cu8, raw, interim).read_text(encoding="utf-8")

    main(args)  # second run: nothing new
    assert "0 capture(s) to process" in capsys.readouterr().out
