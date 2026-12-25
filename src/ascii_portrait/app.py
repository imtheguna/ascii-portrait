"""Animated ASCII Portrait: turn a photo into a living portrait made of glowing characters.

    ascii-portrait my-photo.jpg
    ascii-portrait one.jpg two.jpg three.jpg four.jpg     # up to 4 side by side

"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import moderngl
from PIL import Image, ImageOps, UnidentifiedImageError

from .portrait import CHAR_SIZE, DEFAULT_SETTINGS, Portrait
from .renderer import Renderer, camera

WELCOME = ("Animated ASCII Portrait\n\nClick to choose up to 4 photos, or drop them here.\n"
           "Your photos stay on your computer.")
CALIB_STEPS = ["the centre of the LEFT eye, as you see it",
               "the centre of the RIGHT eye, as you see it",
               "the BOTTOM OF THE CHIN"]


MAX_PHOTOS = 4
MAX_PHOTO_SIDE = 2400   # plenty for one pixel per character, and quick to rebuild on resize


def settings_path(photo):
    return photo.with_name(photo.stem + ".portrait.json")


def load_photo(path):
    """Raises ValueError with a readable reason if the photo can't be used."""
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGBA")
    except UnidentifiedImageError:
        raise ValueError("not a supported picture (use JPEG, PNG or WebP)") from None
    except (OSError, Image.DecompressionBombError) as err:
        raise ValueError(str(err)) from err
    img.thumbnail((MAX_PHOTO_SIDE, MAX_PHOTO_SIDE))
    return img


def load_settings(photo):
    """The defaults plus whatever is saved next to the photo; ValueError if that is malformed."""
    path = settings_path(photo)
    if not path.exists():
        return dict(DEFAULT_SETTINGS)
    try:
        settings = {**DEFAULT_SETTINGS, **json.loads(path.read_text(encoding="utf-8"))}
        check_settings(settings)
    except (OSError, ValueError, TypeError, KeyError) as err:
        raise ValueError(f"problem in {path.name}: {err!r}") from err
    return settings


def check_settings(settings):
    for shape in [settings["face"], *settings["eyes"]]:
        if not all(math.isfinite(shape[k]) for k in "xywh") or min(shape["w"], shape["h"]) <= 0:
            raise ValueError("eyes and face need numbers for x, y, w, h, with w and h above 0")
    if not all(math.isfinite(settings["wind"][k]) for k in "xy"):
        raise ValueError("wind needs numbers for x and y")
    for line in [*settings["body"], settings["hand"], *settings["fingers"]]:
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in line):
            raise ValueError("body, hand and fingers need [x, y] points")
    if any(len(line) < 2 for line in [*settings["body"], *settings["fingers"]]):
        raise ValueError("each body shape and finger needs at least 2 points")


def settings_from_clicks(points, aspect):
    """Eye and face shapes from three clicks (left eye, right eye, chin), or None if implausible."""
    (lx, ly), (rx, ry), (_, chin_y) = points
    dx, eye_y = abs(rx - lx), (ly + ry) / 2
    if dx < 0.02 or chin_y - eye_y < 0.02:
        return None
    w, h = round(dx * 0.45, 3), round(dx * 0.45 * aspect * 0.42, 3)
    return {
        "eyes": [{"x": round(x, 3), "y": round(y, 3), "w": w, "h": h} for x, y in points[:2]],
        "face": {"x": round((lx + rx) / 2, 3), "y": round(eye_y + (chin_y - eye_y) * 0.25, 3),
                 "w": round(dx, 3), "h": round((chin_y - eye_y) * 0.83, 3)},
    }


class View:
    """Camera, smoothed pointer, gaze and click ripples."""

    def __init__(self):
        self.pointer, self.active = (0.0, 0.0), False   # raw position, in the window or not
        self.eased = [0.0, 0.0]                         # glides after the pointer
        self.presence = 0.0                             # fades in and out so effects never pop
        self.gaze = [0.0, 0.0]
        self.clicks = []                                # (x, y, time)

    def point(self, x, y):
        if not self.active and self.presence < 0.05:
            self.eased = [x, y]                         # no swoop in from far away
        self.pointer, self.active = (x, y), True

    def to_screen(self, x, y):
        return ((x - self.fx) * self.zoom + self.fx + self.drift_x,
                (y - self.fy) * self.zoom + self.fy + self.drift_y)

    def to_portrait(self, x, y):
        return ((x - self.fx - self.drift_x) / self.zoom + self.fx,
                (y - self.fy - self.drift_y) / self.zoom + self.fy)

    def update(self, portrait, t, dt, motion):
        def ease(rate):   # same feel at any frame rate; rates are per 1/60 s
            return 1 - (1 - rate) ** (dt * 60)
        self.motion = motion
        for i in (0, 1):
            self.eased[i] += (self.pointer[i] - self.eased[i]) * ease(0.14)
        self.presence += (self.active - self.presence) * ease(0.06)
        self.fx, self.fy, self.drift_x, self.drift_y, self.zoom = camera(portrait, t, motion)
        self.mouse = self.to_portrait(*self.eased)
        self.radius = max(100, portrait.height * 0.16) / self.zoom

        # Eyes follow the cursor, or wander when idle.
        target = [math.sin(t * 0.4) * 0.4, math.sin(t * 0.3) * 0.2]
        if portrait.eyes:
            mid = (portrait.x0 + sum(e[0] for e in portrait.eyes) / len(portrait.eyes) * portrait.cell_w,
                   portrait.y0 + portrait.eyes[0][1] * portrait.cell_h)
            for i in (0, 1):
                look = min(max((self.mouse[i] - mid[i]) / 300, -1), 1)
                target[i] += (look - target[i]) * self.presence
        for i in (0, 1):
            self.gaze[i] += (target[i] - self.gaze[i]) * ease(0.08)

        self.clicks = [c for c in self.clicks if 0 <= t - c[2] <= 2.5]
        self.ripples = [(*self.to_portrait(x, y), t - when) for x, y, when in self.clicks]


def grid_shape(count, width, height):
    """(columns, rows): one photo fills the window, 2-3 share the long side, 4 make a 2x2 grid."""
    if count == 4:
        return 2, 2
    return (count, 1) if width >= height else (1, count)


class Tile:
    """One photo in its own part of the window, with its own settings, camera and clock."""

    def __init__(self, path):
        """Raises ValueError if the photo or its settings can't be used."""
        self.path, self.image, self.settings = path, load_photo(path), load_settings(path)
        self.view, self.start = View(), time.perf_counter()
        self.renderer = self.portrait = None

    @property
    def t(self):
        return time.perf_counter() - self.start

    def place(self, box, dpr, theme, char_size):
        """box: (left, top, right, bottom) in real pixels."""
        left, top, right, bottom = self.box = box
        self.x, self.y = left / dpr, top / dpr
        size = right - left, bottom - top
        self.renderer.resize(size[0] / dpr, size[1] / dpr, *size)
        self.build(theme, char_size)

    def build(self, theme, char_size):
        self.portrait = Portrait(self.image, self.settings, *self.renderer.screen, theme, char_size)
        self.renderer.set_portrait(self.portrait)
        self.view.update(self.portrait, self.t, 0, 1.0)   # input may arrive before the next frame

    def contains(self, x, y):
        w, h = self.renderer.screen
        return 0 <= x - self.x < w and 0 <= y - self.y < h


def arrange(tiles, fb_width, fb_height, dpr, theme, char_size):
    """Lay the tiles out over the whole window."""
    cols, rows = grid_shape(len(tiles), fb_width, fb_height)
    # Smaller tiles get smaller characters, so faces keep their detail.
    char_size = char_size or CHAR_SIZE * (1 if len(tiles) == 1 else 0.7)
    for i, tile in enumerate(tiles):
        c, r = i % cols, i // cols
        tile.place((fb_width * c // cols, fb_height * r // rows,
                    fb_width * (c + 1) // cols, fb_height * (r + 1) // rows), dpr, theme, char_size)


def capture(tiles, fb_width, fb_height, times, debug=False):
    """All tiles as one picture."""
    out = Image.new("RGB", (fb_width, fb_height))
    for tile, t in zip(tiles, times):
        out.paste(tile.renderer.capture(tile.portrait, t, tile.view, debug), tile.box[:2])
    return out


class App:
    def __init__(self, args):
        import glfw
        self.glfw = glfw
        if not glfw.init():
            sys.exit("Could not open a window (GLFW failed to start).")
        for hint, value in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3),
                            (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE),
                            (glfw.OPENGL_FORWARD_COMPAT, True)):
            glfw.window_hint(hint, value)
        self.window = glfw.create_window(*args.size, "Animated ASCII Portrait", None, None)
        if not self.window:
            glfw.terminate()
            sys.exit("Could not create an OpenGL 3.3 window.")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        self.ctx = moderngl.create_context()
        self.ui = Renderer(self.ctx)        # draws messages over the whole window
        self.renderers = []                 # one per tile, reused when photos change
        self.args, self.theme, self.tiles = args, args.theme, []
        self.picker = self.calib = None     # calib: (tile, clicked points) during set-up
        self.debug = False
        self.toast, self.toast_until = "", 0.0
        self.rebuild_at = None
        self.resize()

        glfw.set_cursor_pos_callback(self.window, lambda _, x, y: self.point(x, y))
        glfw.set_cursor_enter_callback(self.window, self.on_enter)
        glfw.set_mouse_button_callback(self.window, self.on_click)
        glfw.set_key_callback(self.window, self.on_key)
        glfw.set_drop_callback(self.window, lambda _, paths: self.open(paths))
        glfw.set_framebuffer_size_callback(self.window, self.on_resize)
        if args.photos:
            self.open(args.photos)

    def show(self, text, seconds=math.inf):
        self.toast, self.toast_until = text, time.perf_counter() + seconds

    # ---------- Photos ----------
    def open(self, paths):
        """Show these photos (up to 4) in place of the current ones."""
        tiles, failed = [], []
        for path in paths[:MAX_PHOTOS]:
            path = Path(path).expanduser().resolve()
            try:
                tiles.append(Tile(path))
            except ValueError as err:
                print(f"Could not open {path}: {err}", file=sys.stderr)
                failed.append(path.name)
        notes = []
        if failed:
            notes.append(f"Could not open {', '.join(failed)}\n(details are in the terminal)")
        if len(paths) > MAX_PHOTOS:
            notes.append(f"Showing the first {MAX_PHOTOS} photos.")
        if tiles:
            while len(self.renderers) < len(tiles):
                self.renderers.append(Renderer(self.ctx))
            for tile, renderer in zip(tiles, self.renderers):
                tile.renderer = renderer
            self.tiles, self.calib = tiles, None
            self.arrange()
            for tile in tiles:   # start together, once everything is loaded
                tile.start = time.perf_counter()
            if not all(tile.settings["eyes"] for tile in tiles):
                where = "Point at a portrait and press C" if len(tiles) > 1 else "Press C"
                notes.append(f"{where}, then click the eyes and chin\nto switch on blinking and eye-tracking.")
        self.show("\n".join(notes), 8)

    def choose_photo(self):
        """Open the system's file dialog in a separate process, so the window keeps running."""
        if self.picker:
            return
        if sys.platform == "darwin":
            cmd = ["osascript", "-e", 'set found to ""',
                   "-e", 'repeat with f in (choose file of type {"public.image"} with multiple selections allowed)',
                   "-e", "set found to found & POSIX path of f & linefeed", "-e", "end repeat",
                   "-e", "return found"]
        else:
            cmd = [sys.executable, "-c", "import tkinter as t; from tkinter import filedialog as f; "
                                         "t.Tk().withdraw(); print(*f.askopenfilenames(), sep=chr(10))"]
        self.picker = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def poll_picker(self):
        if self.picker and self.picker.poll() is not None:
            paths = [line for line in self.picker.communicate()[0].splitlines() if line.strip()]
            failed = self.picker.returncode != 0 and sys.platform != "darwin"   # non-zero = cancel on macOS
            self.picker = None
            if failed:
                self.show("No file dialog available here (it needs tkinter).\nDrop a photo on the window instead.", 8)
            if paths:
                self.open(paths)

    # ---------- Layout ----------
    def resize(self):
        w, h = self.glfw.get_window_size(self.window)
        fw, fh = self.glfw.get_framebuffer_size(self.window)
        if min(w, h, fw, fh) > 0:   # zero while minimised
            self.fb_size, self.dpr = (fw, fh), fw / w
            self.ui.resize(w, h, fw, fh)
            self.arrange()

    def arrange(self):
        if self.tiles:
            arrange(self.tiles, *self.fb_size, self.dpr, self.theme, self.args.char_size)

    def tile_at(self, x, y):
        return next((tile for tile in self.tiles if tile.contains(x, y)), None)

    # ---------- Set-up mode: click left eye, right eye, chin ----------
    def start_calib(self):
        """Set up the portrait under the cursor (or the only one)."""
        x, y = self.glfw.get_cursor_pos(self.window)
        tile = self.tiles[0] if len(self.tiles) == 1 else self.tile_at(x, y)
        if not tile:
            self.show("Point at the portrait you want to set up, then press C.", 5)
            return
        self.calib = tile, []
        tile.start = time.perf_counter() - 60   # skip the intro so the camera stands still
        self.show(f"Set-up 1/3: click {CALIB_STEPS[0]}.  (Esc to cancel)")

    def calib_click(self, x, y):
        tile, points = self.calib
        if not tile.contains(x, y):
            return
        p = tile.portrait
        points.append(((x - tile.x - p.x0) / (p.cols * p.cell_w), (y - tile.y - p.y0) / (p.rows * p.cell_h)))
        n = len(points)
        if n < 3:
            self.show(f"Set-up {n + 1}/3: click {CALIB_STEPS[n]}.  (Esc to cancel)")
            return
        found = settings_from_clicks(points, tile.image.width / tile.image.height)
        self.calib = None
        if not found:
            self.show("Those points don't look like two eyes and a chin.\nPress C to try again.", 8)
            return
        for same in self.tiles:   # the same photo may be open twice
            if same.path == tile.path:
                same.settings = {**same.settings, **found}
        self.arrange()
        path = settings_path(tile.path)
        try:
            path.write_text(json.dumps(tile.settings, indent=2) + "\n", encoding="utf-8")
            self.show(f"Done! Blinking and eye-tracking are on.\nSaved to {path.name}", 6)
        except OSError as err:
            print(f"Could not save {path}: {err}", file=sys.stderr)
            self.show("Blinking and eye-tracking are on,\nbut the settings could not be saved.", 8)

    # ---------- Input ----------
    def point(self, x, y):
        for tile in self.tiles:   # every portrait follows the same cursor
            tile.view.point(x - tile.x, y - tile.y)

    def on_enter(self, _, entered):
        if not entered:
            for tile in self.tiles:
                tile.view.active = False

    def on_resize(self, *_):
        self.rebuild_at = time.perf_counter() + 0.15

    def on_click(self, window, button, action, _):
        if action != self.glfw.PRESS or button != self.glfw.MOUSE_BUTTON_LEFT:
            return
        x, y = self.glfw.get_cursor_pos(window)
        if not self.tiles:
            self.choose_photo()
        elif self.calib is not None:
            self.calib_click(x, y)
        else:
            self.point(x, y)
            for tile in self.tiles:   # the ripple crosses from one portrait to the next
                tile.view.clicks.append((x - tile.x, y - tile.y, tile.t))

    def on_key(self, window, key, _scancode, action, mods):
        g = self.glfw
        if action != g.PRESS or mods & (g.MOD_SUPER | g.MOD_CONTROL | g.MOD_ALT):
            return
        if key == g.KEY_Q:
            g.set_window_should_close(window, True)
        elif key == g.KEY_O:
            self.choose_photo()
        elif not self.tiles:
            return
        elif key == g.KEY_ESCAPE and self.calib is not None:
            self.calib = None
            self.show("")
        elif key == g.KEY_C:
            self.start_calib()
        elif key == g.KEY_D:
            self.debug = not self.debug
        elif key == g.KEY_R:
            for tile in self.tiles:
                tile.start, tile.view.clicks = time.perf_counter(), []
        elif key == g.KEY_T:
            self.theme = "paper" if self.theme == "dark" else "dark"
            for tile in self.tiles:
                tile.portrait.set_theme(self.theme)
        elif key == g.KEY_S:
            out = Path.cwd() / time.strftime("ascii-portrait-%Y%m%d-%H%M%S.png")
            try:
                capture(self.tiles, *self.fb_size, [tile.t for tile in self.tiles], self.debug).save(out)
                self.show(f"Saved {out.name}", 3)
            except OSError as err:
                print(f"Could not save {out}: {err}", file=sys.stderr)
                self.show("Could not save the picture here.", 5)

    # ---------- Main loop ----------
    def run(self):
        glfw, last = self.glfw, time.perf_counter()
        while not glfw.window_should_close(self.window):
            now = time.perf_counter()
            dt, last = min(now - last, 0.1), now
            for tile in self.tiles:
                motion = 0.2 if self.args.reduce_motion else 1.0
                if self.calib and self.calib[0] is tile:
                    motion = 0.0   # hold still during set-up
                tile.view.update(tile.portrait, tile.t, dt, motion)
            glfw.poll_events()
            self.poll_picker()
            if self.rebuild_at and now >= self.rebuild_at:
                self.rebuild_at = None
                self.resize()
            self.draw()
            glfw.swap_buffers(self.window)
        if self.picker:
            self.picker.terminate()
        glfw.terminate()

    def draw(self):
        screen = self.ctx.screen
        fb = self.glfw.get_framebuffer_size(self.window)
        screen.viewport = (0, 0, *fb)
        screen.use()
        screen.clear(5 / 255, 5 / 255, 6 / 255)
        for tile in self.tiles:
            left, top, right, bottom = tile.box
            screen.viewport = (left, fb[1] - bottom, right - left, bottom - top)   # OpenGL counts from the bottom
            tile.renderer.draw(screen, tile.portrait, tile.t, tile.view, self.debug)
        screen.viewport = (0, 0, *fb)
        if not self.tiles:
            self.ui.message(screen, WELCOME, center=True)
        if self.toast and time.perf_counter() < self.toast_until:
            self.ui.message(screen, self.toast)


def snapshot(args):
    """Render a single frame to a file, without opening a window."""
    tiles = []
    for path in args.photos:
        try:
            tiles.append(Tile(path))
        except ValueError as err:
            sys.exit(f"Could not open {path}: {err}")
    ctx = moderngl.create_standalone_context(require=330)
    for tile in tiles:
        tile.renderer = Renderer(ctx)
    fb = args.size[0] * 2, args.size[1] * 2
    arrange(tiles, *fb, 2, args.theme, args.char_size)
    for tile in tiles:
        tile.view.update(tile.portrait, args.at, 1, 0.2 if args.reduce_motion else 1.0)
    capture(tiles, *fb, [args.at] * len(tiles)).save(args.snapshot)
    print(f"Saved {args.snapshot}")


def main():
    def size(text):
        w, h = (int(v) for v in text.lower().split("x"))
        if min(w, h) < 100:
            raise ValueError
        return w, h

    ap = argparse.ArgumentParser(prog="ascii-portrait", description="Turn a photo into a living ASCII portrait.")
    ap.add_argument("photos", nargs="*", type=Path, metavar="photo",
                    help=f"up to {MAX_PHOTOS} photos to show together (or drop them on the window)")
    ap.add_argument("--theme", choices=("dark", "paper"), default="dark")
    ap.add_argument("--size", type=size, default=(1280, 800), metavar="WxH", help="window size")
    ap.add_argument("--char-size", type=float,
                    help=f"character height in px, lower = more detail (default {CHAR_SIZE}, smaller for several photos)")
    ap.add_argument("--reduce-motion", action="store_true", help="much gentler movement")
    ap.add_argument("--snapshot", type=Path, metavar="OUT.png", help="save one frame and exit")
    ap.add_argument("--at", type=float, default=8, metavar="SECONDS", help="moment for --snapshot")
    args = ap.parse_args()
    if args.char_size is not None and not args.char_size > 0:
        ap.error("--char-size must be above 0")
    if len(args.photos) > MAX_PHOTOS:
        ap.error(f"at most {MAX_PHOTOS} photos at a time")
    for path in args.photos:
        if not path.is_file():
            ap.error(f"no such photo: {path}")
    if args.snapshot:
        if not args.photos:
            ap.error("--snapshot needs a photo")
        snapshot(args)
    else:
        App(args).run()

