import json
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ascii_portrait.app import Tile, View, arrange, capture, grid_shape, load_photo, load_settings
from ascii_portrait.app import settings_from_clicks, settings_path
from ascii_portrait.portrait import DEFAULT_SETTINGS, GLYPH_ID, Portrait, blink_amount

EYES = [{"x": 0.42, "y": 0.4, "w": 0.09, "h": 0.05}, {"x": 0.58, "y": 0.4, "w": 0.09, "h": 0.05}]


def drawing(size=(300, 400), background="white"):
    """A simple drawn head: dark hair, light face, dark pupils."""
    img = Image.new("RGBA", size, background)
    d, (w, h) = ImageDraw.Draw(img), size
    d.ellipse((w * .2, h * .1, w * .8, h * .85), fill=(45, 28, 20))
    d.ellipse((w * .32, h * .2, w * .68, h * .72), fill=(228, 175, 145))
    for x in (.42, .58):
        d.ellipse((w * (x - .02), h * .385, w * (x + .02), h * .415), fill=(30, 30, 30))
    return img


def make(settings=None, img=None, size=(800, 600), theme="dark"):
    return Portrait(img or drawing(), {**DEFAULT_SETTINGS, **(settings or {})}, *size, theme)


def animate(p, t, gaze=(0, 0), presence=0.0, ripples=()):
    return p.animate(t, 1.0, gaze, (400, 300), presence, 120, ripples)


def test_background_is_removed_and_head_is_kept():
    p = make()
    assert p.grid[0, 0] == -1 and p.grid[p.rows // 2, p.cols // 2] >= 0
    assert (p.hair > 0).any()


def test_transparent_background_is_removed():
    p = make(img=drawing(background=(0, 0, 0, 0)))
    assert p.grid[0, 0] == -1 and p.grid[p.rows // 2, p.cols // 2] >= 0


@pytest.mark.parametrize("theme", ["dark", "paper"])
@pytest.mark.parametrize("t", [0, 1.5, 8, 60])
def test_frames_are_finite(theme, t):
    p = make({"eyes": EYES}, theme=theme)
    for values in animate(p, t, presence=1.0, ripples=[(400, 300, 0.4)]) + p.backdrop(t, 1.0):
        assert np.isfinite(values).all()


def test_reveal_starts_empty_and_fills_in():
    p = make()
    assert len(animate(p, 0)[0]) == 0
    assert len(animate(p, 8)[0]) > len(p.c) * 0.5


@pytest.mark.parametrize("img", [Image.new("RGBA", (50, 50), "white"), Image.new("RGBA", (1, 1), "black"),
                                 Image.new("RGBA", (900, 60), "black")])
def test_unusual_photos_do_not_crash(img):
    p = make({"eyes": EYES}, img=img)
    animate(p, 8)
    p.backdrop(8, 1.0)


def test_blink_closes_the_eyes():
    p = make({"eyes": EYES})
    t = next(t for t in np.arange(8, 30, 0.01) if blink_amount(t) > 0.95)
    before = p.ch.copy()
    ch, color = p.ch.copy(), p.color.copy()
    p._animate_eyes(t, (0, 0), np.ones(len(ch), dtype=bool), ch, color)
    assert (ch[p.eye_i] != before[p.eye_i]).any()
    assert GLYPH_ID["-"] in ch[p.eye_i]
    others = ~p.is_eye
    assert (ch[others] == before[others]).all()


def test_fingers_are_found_inside_the_hand():
    hand = [[.35, .5], [.65, .5], [.65, .7], [.35, .7]]
    p = make({"hand": hand, "fingers": [[[.42, .68], [.42, .52]], [[.5, .68], [.5, .52]]]})
    assert set(p.finger) == {-1, 0, 1}
    assert p.core.any()
    assert all(np.isfinite(v).all() for v in animate(p, 8))


def test_camera_round_trip():
    p, view = make({"eyes": EYES}), View()
    view.update(p, 2.0, 1 / 60, 1.0)
    assert view.zoom > 1
    assert view.to_portrait(*view.to_screen(123, 45)) == pytest.approx((123, 45))


def test_settings_from_clicks():
    found = settings_from_clicks([(0.4, 0.4), (0.6, 0.4), (0.5, 0.7)], 0.75)
    assert [e["x"] for e in found["eyes"]] == [0.4, 0.6]
    assert found["face"]["y"] == pytest.approx(0.475)
    assert settings_from_clicks([(0.5, 0.5)] * 3, 0.75) is None


def test_photo_and_settings_files(tmp_path):
    photo = tmp_path / "me.png"
    drawing().save(photo)
    assert load_photo(photo).mode == "RGBA"
    assert load_settings(photo) == DEFAULT_SETTINGS
    settings_path(photo).write_text(json.dumps({"eyes": EYES}))
    assert load_settings(photo)["eyes"] == EYES


@pytest.mark.parametrize("text", ["{oops", "[1, 2]", '{"face": {"x": 1}}', '{"fingers": [[]]}',
                                  '{"eyes": [{"x": 0.4, "y": 0.4, "w": 0, "h": 0.1}]}',
                                  '{"wind": null}', '{"body": [[1, 2]]}'])
def test_bad_settings_give_a_readable_error(tmp_path, text):
    photo = tmp_path / "me.png"
    settings_path(photo).write_text(text)
    with pytest.raises(ValueError, match="me.portrait.json"):
        load_settings(photo)


def test_not_a_picture(tmp_path):
    path = tmp_path / "notes.jpg"
    path.write_text("hello")
    with pytest.raises(ValueError, match="not a supported picture"):
        load_photo(path)


@pytest.mark.parametrize("theme", ["dark", "paper"])
@pytest.mark.parametrize("size", [(640, 400), (300, 600)])
def test_rendering(theme, size):
    """Needs OpenGL 3.3, which many CI machines don't have."""
    moderngl = pytest.importorskip("moderngl")
    from ascii_portrait.renderer import Renderer
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception as err:
        pytest.skip(f"no OpenGL here: {err}")
    renderer, p, view = Renderer(ctx), make({"eyes": EYES}, size=size, theme=theme), View()
    renderer.resize(*size, *size)
    renderer.set_portrait(p)
    view.update(p, 8, 1 / 60, 1.0)
    frame = np.asarray(renderer.capture(p, 8, view, debug=False), dtype=float)
    assert frame.shape == (size[1], size[0], 3)
    assert frame.std() > 3   # something was drawn
    assert (frame.mean() > 128) == (theme == "paper")
    assert math.isfinite(frame.mean()) and ctx.error == "GL_NO_ERROR"


@pytest.mark.parametrize("count, size, shape", [
    (1, (800, 600), (1, 1)), (2, (800, 600), (2, 1)), (3, (800, 600), (3, 1)),
    (3, (400, 900), (1, 3)), (4, (800, 600), (2, 2)), (4, (400, 900), (2, 2))])
def test_grid_shape(count, size, shape):
    assert grid_shape(count, *size) == shape


class FakeRenderer:
    def resize(self, width, height, fb_width, fb_height):
        self.screen = width, height

    def set_portrait(self, portrait):
        pass

    def capture(self, portrait, t, view, debug):
        return Image.new("RGB", (round(self.screen[0] * 2), round(self.screen[1] * 2)), "white")


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_tiles_cover_the_window_exactly(tmp_path, count):
    drawing().save(tmp_path / "me.png")
    tiles = [Tile(tmp_path / "me.png") for _ in range(count)]
    for tile in tiles:
        tile.renderer = FakeRenderer()
    arrange(tiles, 1001, 701, 2, "dark", None)   # odd sizes must leave no gaps
    assert sum((r - l) * (b - t) for l, t, r, b in (tile.box for tile in tiles)) == 1001 * 701
    assert np.asarray(capture(tiles, 1001, 701, [8] * count)).min() == 255
    for tile in tiles:
        inside = [other for other in tiles if other.contains(tile.x + 5, tile.y + 5)]
        assert inside == [tile]
