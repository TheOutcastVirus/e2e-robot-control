import shutil

import cv2
import pytest

torch = pytest.importorskip("torch")

from e2e_control.student import Student
from e2e_control.teacher import Teacher
from e2e_control.watch import film


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("player", [Teacher, Student])
def test_a_match_can_be_filmed(tmp_path, player):
    results = film(player(), tmp_path / "match.mp4", Teacher(), matches=2, seconds=1)
    assert [r["seconds"] for r in results] == [1, 1]
    video = cv2.VideoCapture(str(tmp_path / "match.mp4"))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 60 and video.get(cv2.CAP_PROP_FPS) == 30
    assert video.read()[1].std() > 10


def test_a_camera_model_cannot_be_the_opponent(tmp_path):
    with pytest.raises(ValueError):
        film(Teacher(), tmp_path / "match.mp4", Student())
