"""
Outpaint Planner: the resized image plus the pads always make up the canvas, the canvas is
aligned and within the megapixel budget, and the pads put the image where the direction says.
"""
import itertools

import comfy.utils
import pytest

from image_saver_under_test.nodes_outpaint import DIRECTIONS, OutpaintPlanner


class FakeImage:
    """Only what the planner touches: shape (B, H, W, C) and movedim."""

    def __init__(self, h, w):
        self.shape = (1, h, w, 3)

    def movedim(self, *_):
        return self


@pytest.fixture(autouse=True)
def fake_upscale(monkeypatch):
    calls = []

    def common_upscale(samples, width, height, method, crop):
        calls.append((width, height, method))
        return FakeImage(height, width)

    monkeypatch.setattr(comfy.utils, "common_upscale", common_upscale, raising=False)
    return calls


def plan(w, h, direction="extend_right", pixels=512, aspect="off", mp=1.05, alignment=16):
    image, cw, ch, l, t, r, b, d = OutpaintPlanner().plan(FakeImage(h, w), direction, pixels, aspect, mp, alignment)
    return image.shape[2], image.shape[1], cw, ch, (l, t, r, b), d


@pytest.mark.parametrize(
    "size,direction,aspect,mp,alignment,pixels",
    list(itertools.product(
        [(2912, 2184), (777, 1000), (8000, 6000), (512, 512), (1999, 333), (4096, 2), (2, 4096)],
        DIRECTIONS, ["off", "16:9", "1:1", "9:16", "21:9"], [0, 0.05, 1.05, 1.65], [8, 16, 64, 128],
        [512, 8000],
    )),
)
def test_invariants(size, direction, aspect, mp, alignment, pixels):
    try:
        iw, ih, cw, ch, (l, t, r, b), d = plan(*size, direction, pixels, aspect, mp, alignment)
    except ValueError:
        return  # ratio not reachable along this axis; covered by test_unreachable_aspect
    horizontal = direction in ("extend_right", "extend_left", "extend_width_both")
    kept = ch if horizontal else cw
    assert d == direction
    assert iw >= 1 and ih >= 1
    assert iw + l + r == cw and ih + t + b == ch
    assert cw % alignment == 0 and ch % alignment == 0
    assert min(l, t, r, b) >= 0 and l + t + r + b >= alignment
    if mp:
        # Within budget, unless already at the smallest aligned canvas.
        assert cw * ch <= mp * 1e6 or kept == alignment
    else:
        # No budget: the image is never shrunk.
        assert iw >= size[0] and ih >= size[1]
    if horizontal:
        assert ih == ch and t == b == 0
    else:
        assert iw == cw and l == r == 0


def test_pad_placement():
    assert plan(1024, 1024, "extend_right", mp=0)[4] == (0, 0, 512, 0)
    assert plan(1024, 1024, "extend_left", mp=0)[4] == (512, 0, 0, 0)
    assert plan(1024, 1024, "extend_down", mp=0)[4] == (0, 0, 0, 512)
    assert plan(1024, 1024, "extend_up", mp=0)[4] == (0, 512, 0, 0)
    assert plan(1024, 1024, "extend_width_both", mp=0)[4] == (512, 0, 512, 0)
    assert plan(1024, 1024, "extend_height_both", mp=0)[4] == (0, 512, 0, 512)


def test_no_resize_when_it_fits(fake_upscale):
    iw, ih, cw, ch, pads, _ = plan(1024, 1024, "extend_right", pixels=512, mp=0)
    assert (iw, ih, cw, ch) == (1024, 1024, 1536, 1024)
    assert fake_upscale == []


def test_unaligned_source_is_not_shrunk_without_budget(fake_upscale):
    iw, ih, cw, ch, _, _ = plan(1000, 1000, "extend_right", pixels=8, mp=0, alignment=16)
    assert (iw, ih) == (1008, 1008)
    assert (cw, ch) == (1024, 1008)


def test_tiny_budget_falls_back_to_smallest_canvas():
    iw, ih, cw, ch, _, _ = plan(1000, 1000, "extend_right", pixels=8000, mp=0.05, alignment=128)
    assert ch == 128 and (iw, ih) == (128, 128)
    assert cw == 1152  # keeps the requested 9:1 extension instead of failing


def test_extreme_aspect_keeps_image_non_empty(fake_upscale):
    iw, ih, cw, ch, _, _ = plan(4096, 2, "extend_down", mp=0.05, alignment=16)
    assert ih >= 1 and iw == cw
    assert fake_upscale[-1][1] >= 1


def test_megapixel_cap_scales_image_and_added_area(fake_upscale):
    iw, ih, cw, ch, (l, t, r, b), _ = plan(2912, 2184, "extend_width_both", aspect="16:9", mp=1.65)
    assert (iw, ih, cw, ch) == (1280, 960, 1712, 960)
    assert (l, r) == (216, 216)
    assert fake_upscale == [(1280, 960, "lanczos")]


def test_target_aspect():
    *_, cw, ch, _, _ = plan(2912, 2184, "extend_height_both", aspect="1:1", mp=1.65)
    assert cw == ch


@pytest.mark.parametrize("direction,aspect", [("extend_right", "4:3"), ("extend_right", "1:1"), ("extend_down", "16:9")])
def test_unreachable_aspect(direction, aspect):
    with pytest.raises(ValueError, match="can't reach it"):
        plan(2912, 2184, direction, aspect=aspect)
