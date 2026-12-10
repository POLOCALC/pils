"""Shared test helpers."""

from pathlib import Path

import pytest


class _FakeCapture:
    """cv2.VideoCapture over a file the tests write (not a real video): opened, 30 fps."""

    def __init__(self, path):
        self.path = path

    def isOpened(self):  # noqa: N802 (cv2's name)
        return True

    def get(self, prop):
        return 30.0

    def read(self):
        return False, None

    def release(self):
        pass


@pytest.fixture
def fake_video(monkeypatch):
    """The camera opens the tests' fake .mp4 files as videos (cv2 can't decode them)."""
    import pils.sensors.camera as camera

    monkeypatch.setattr(camera.cv2, "VideoCapture", _FakeCapture)


def alvium_flight(tmp_path: Path, n_images: int = 4) -> Path:
    """An Alvium camera folder in a flight's layout: ``aux/camera`` and ``proc/images``.

    The camera reads its log in ``aux/camera`` and its frames (the raw ones converted
    to png) in ``proc/images``. Returns the camera folder.
    """
    camera_dir = tmp_path / "aux" / "camera"
    camera_dir.mkdir(parents=True)
    images = tmp_path / "proc" / "images"
    images.mkdir(parents=True)
    for i in range(n_images):
        (images / f"frame_{i:06d}.png").write_bytes(b"png")
    return camera_dir
