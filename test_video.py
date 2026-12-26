"""Test the video panel with synthetic frames without starting MuJoCo."""

import hashlib

import numpy as np
import pytest
from imageio_ffmpeg import read_frames

import video
from video import FILENAMES, SIZE, Video


def _frames(path):
    reader = read_frames(str(path), input_params=["-threads", "1"])
    meta = next(reader)
    assert meta["size"] == SIZE
    assert meta["codec"] == "h264"
    assert meta["fps"] == 25
    return [hashlib.sha256(frame).digest() for frame in reader]


def test_clips_match_sequence(tmp_path):
    main = np.full((720, 960, 3), 80, np.uint8)
    detail = np.full((480, 640, 3), 60, np.uint8)
    with Video(tmp_path) as video:
        for stage in range(1, 6):
            for k in range(4):
                main[20:60, 10:50] = (50 * stage, 60 * k, 30)
                video.add(
                    main,
                    detail,
                    {
                        "stage": stage,
                        "time": (4 * stage + k) / 25,
                        "passed": k == 3,
                        "action": "Release the handle and move the hand clear of the work area",
                        "metric": "Distance to center  12.5 mm",
                        "policy": "Panel test",
                    },
                )
    sequence = _frames(tmp_path / FILENAMES[0])
    assert len(sequence) == 20
    for i, name in enumerate(FILENAMES[1:]):
        assert _frames(tmp_path / name) == sequence[4 * i : 4 * (i + 1)]


def test_invalid_frame_never_published(tmp_path):
    with pytest.raises(ValueError, match="4:3"), Video(tmp_path) as video:
        camera = np.zeros((480, 480, 3), np.uint8)
        video.add(camera, camera, {"stage": 1, "passed": False, "policy": "Test"})
    assert not list(tmp_path.iterdir())


def test_human_kettle_labels(monkeypatch, tmp_path):
    labels = []
    draw_label = video._label

    def capture(draw, xy, value, *args, **kwargs):
        labels.append(value)
        draw_label(draw, xy, value, *args, **kwargs)

    monkeypatch.setattr(video, "_label", capture)
    frame = np.zeros((480, 640, 3), np.uint8)
    info = dict(human_kettle=True, time=1, passed=False, action="", metric="", policy="Local")
    with Video(tmp_path) as recorder:
        for stage in (2, 3, 4):
            labels.clear()
            recorder.add(frame, frame, dict(info, stage=stage))
            assert "Human" in labels and "Switch" not in labels
            if stage == 3:
                assert "Human turns on the kettle" in labels
                assert "Simulated human assistance" in labels and "Local" not in labels
            else:
                assert "Local" in labels
    assert len(_frames(tmp_path / FILENAMES[3])) == 1
    labels.clear()
    video._template(3, False, {1, 2}, "Local")
    assert "Switch" in labels and "Human" not in labels
