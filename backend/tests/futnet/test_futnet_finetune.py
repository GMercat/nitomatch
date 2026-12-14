"""What the ball network is trained on (no video, no model)."""

import numpy as np
import pytest

from nitomatch.sports.futnet.annotate import Labels
from nitomatch.sports.futnet.finetune import NET_H, NET_W, loss, read_labels, target, windows


def test_the_labelling_page_is_read_back(tmp_path):
    labels = Labels(tmp_path / "clip_ball.csv", 10, 1280, 720)
    labels.set(2, 1, 640, 360)
    labels.set(3, 0)
    assert read_labels(tmp_path / "clip_ball.csv") == {2: (1, 640, 360), 3: (0, 0, 0)}


def test_only_runs_of_labelled_frames_are_used():
    labels = {f: (0, 0, 0) for f in (0, 1, 2, 3, 5, 6, 7)}
    assert windows(labels, 10, 3) == [0, 1, 5]


def test_the_target_is_a_disc_where_the_ball_is_in_that_part():
    part = (512, 60, 768, 432)
    disc = target((1, 896, 276), part)  # the middle of the part
    rows, cols = np.nonzero(disc)
    assert (cols.mean(), rows.mean()) == pytest.approx((NET_W / 2, NET_H / 2))
    assert 15 <= disc.sum() <= 25
    assert not target((1, 100, 276), part).any()  # in the other part
    assert not target((0, 0, 0), part).any()


def test_the_loss_is_lowest_on_the_right_answer():
    torch = pytest.importorskip("torch")
    wanted = torch.from_numpy(target((1, 300, 200), (0, 0, 768, 432)))
    assert loss(wanted, wanted) < loss(torch.full_like(wanted, 0.5), wanted) < loss(1 - wanted, wanted)
