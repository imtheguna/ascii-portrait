"""Photo -> ASCII cells, and how every cell moves over time. Pure numpy, no drawing.

Python port of animated-ascii.js from https://github.com/aiwithaarzoo/animated-ASCII-portrait (MIT).
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

# ---------- Settings you can tweak ----------
RAMP = "  .:-~=+*?!7%8@0"           # light -> dense; a space leaves the spot empty
BG_RAMP = " .,:;~-"                  # characters for the drifting backdrop
SCRAMBLE = "!<>-_\\/[]{}=+*^?#%@$&01"
CHAR_ASPECT = 0.6                    # glyph width / height
CHAR_SIZE = 9.5                      # character height in px: smaller = more detail
REVEAL_SECONDS = 3.4

# Positions are fractions of the photo: x 0 = left, 1 = right; y 0 = top, 1 = bottom.
DEFAULT_SETTINGS = {
    "eyes": [],                                          # [{x, y, w, h}, ...], set by pressing C
    "face": {"x": 0.48, "y": 0.45, "w": 0.16, "h": 0.28},  # oval; dark areas outside it are hair
    "wind": {"x": 1, "y": -0.2},                         # direction the hair blows
    "body": [],                                          # polygons of dark clothing (not hair)
    "hand": [],                                          # polygon around a visible hand
    "fingers": [],                                       # each finger: points, knuckle -> tip
}

GLYPHS = "".join(sorted(set(RAMP + BG_RAMP + SCRAMBLE + "-/|\\~:@")))
GLYPH_ID = {ch: i for i, ch in enumerate(GLYPHS)}
SPACE = GLYPH_ID[" "]


def glyph_ids(text):
    return np.array([GLYPH_ID[ch] for ch in text], dtype=np.int32)


RAMP_IDS, BG_IDS, SCRAMBLE_IDS = glyph_ids(RAMP), glyph_ids(BG_RAMP), glyph_ids(SCRAMBLE)


# ---------- Helpers (work on numbers and arrays) ----------
def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def hash01(a, b, c=0):
    s = np.sin(a * 127.1 + b * 311.7 + c * 74.7) * 43758.5453
    return s - np.floor(s)


def in_polygon(x, y, poly):
    inside = np.zeros(np.shape(x), dtype=bool)
    for i, (xi, yi) in enumerate(poly):
        xj, yj = poly[i - 1]
        if yi != yj:
            inside ^= ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
    return inside


def luminance(rgb):
    return (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114) / 255


def distance_to_line(c, r, pts):
    """Distance (in character heights) from each cell to a polyline, and position along it."""
    lengths = [math.dist(p, q) for p, q in zip(pts, pts[1:])]
    total = sum(lengths) or 1
    best, along, run = np.full(c.shape, 1e9), np.zeros(c.shape), 0.0
    for (ax, ay), (bx, by), length in zip(pts, pts[1:], lengths):
        dx, dy = bx - ax, by - ay
        k = np.clip(((c - ax) * dx + (r - ay) * dy) / (length ** 2 or 1), 0, 1)
        d = np.hypot((ax + dx * k - c) * CHAR_ASPECT, ay + dy * k - r)
        along = np.where(d < best, (run + k * length) / total, along)
        best = np.minimum(best, d)
        run += length
    return best, along


def blink_amount(t):
    """0 = open, 1 = closed. Blinks every few seconds, sometimes twice."""
    period = 4.2
    n = math.floor(t / period)
    local = t - n * period - hash01(n, 3) * 1.5

    def one(x):
        return math.sin(x / 0.22 * math.pi) if 0 < x < 0.22 else 0.0
    return max(one(local), one(local - 0.3) if hash01(n, 9) > 0.7 else 0.0)


class Portrait:
    """The character grid for one photo at one window size.

    Per-cell values are parallel arrays: self.c[i], self.r[i], self.lum[i], ...
    """

    def __init__(self, image, settings, width, height, theme="dark", char_size=CHAR_SIZE):
        self.image, self.settings = image, settings
        self.width, self.height = width, height
        aspect = image.width / image.height
        landscape = width >= height
        # Fill the frame height and run off the bottom edge, like a film close-up.
        if landscape:
            portrait_h = height * (1.0 if aspect > 1 else 1.1)
        else:
            portrait_h = min(height * 0.9, width * 0.96 / aspect)
        self.rows = int(np.clip(round(portrait_h / char_size), 40, 130))
        self.cols = max(1, round(self.rows * aspect / CHAR_ASPECT))
        self.cell_h = portrait_h / self.rows
        self.cell_w = self.cell_h * CHAR_ASPECT
        self.x0 = (width - self.cols * self.cell_w) / 2
        self.y0 = height * 0.04 if landscape else (height - self.rows * self.cell_h) / 2

        self._build_cells()
        self._add_flyaways()
        self._build_backdrop()
        self._build_eyes()
        self.set_theme(theme)

    # ---------- Photo -> cells ----------
    def _background(self, px, lum):
        """Transparent or near-white pixels connected to the photo's border (flood fill)."""
        rows, cols = self.rows, self.cols
        rgb = px[..., :3]
        backdrop = (px[..., 3] < 200) | ((lum > 0.8) & (rgb.max(2) - rgb.min(2) < 30))
        mask = np.zeros((rows, cols), dtype=bool)
        stack = [(r, c) for c in range(cols) for r in (0, rows - 1)]
        stack += [(r, c) for r in range(rows) for c in (0, cols - 1)]
        while stack:
            r, c = stack.pop()
            if 0 <= r < rows and 0 <= c < cols and backdrop[r, c] and not mask[r, c]:
                mask[r, c] = True
                stack += [(r, c + 1), (r, c - 1), (r + 1, c), (r - 1, c)]
        return mask

    def _build_cells(self):
        rows, cols, st = self.rows, self.cols, self.settings
        px = np.asarray(self.image.resize((cols, rows), Image.LANCZOS), dtype=np.float64)
        base = luminance(px)
        bg = self._background(px, base)

        # Boost local contrast so hair strands and features pop.
        padded = np.pad(base, ((2, 2), (4, 4)), mode="edge")
        mean = np.lib.stride_tricks.sliding_window_view(padded, (5, 9)).mean(axis=(2, 3))
        lum = np.clip(base + (base - mean) * 1.6, 0, 1)

        # Trim one cell off the background's edge to remove halos (the bottom edge is kept).
        around = np.pad(bg, 1, constant_values=True)
        around[-1, :] = False
        keep = ~(bg | around[:-2, 1:-1] | around[2:, 1:-1] | around[1:-1, :-2] | around[1:-1, 2:])
        r, c = np.nonzero(keep)
        self.grid = np.full((rows, cols), -1, dtype=np.int32)
        self.grid[r, c] = np.arange(len(r))
        self.r, self.c = r.astype(float), c.astype(float)
        self.rgb = px[r, c, :3]
        lum = lum[r, c]
        n = len(r)

        # Hair = darker cells outside the face oval.
        face = st["face"]
        fcx, fcy, fh = face["x"] * cols, face["y"] * rows, face["h"] * rows
        fd = np.hypot((c - fcx) / (face["w"] * cols), (r - fcy) / fh)
        on_body = np.zeros(n, dtype=bool)
        for poly in st["body"]:
            on_body |= in_polygon(c / cols, r / rows, poly)
        self.hair = np.where((fd > 1) & (lum < 0.33) & ~on_body,
                             np.clip((fd - 1) * 1.4, 0, 1) * smooth(fcy - fh, rows * 0.7, r), 0)
        # Reveal from the face outwards, with a little randomness.
        self.delay = 0.4 + np.clip(fd / 3.2, 0, 1) * (REVEAL_SECONDS - 1.2) + hash01(c, r) * 0.6
        self._build_fingers(c, r)

        # Stretch the tones so the darkest and brightest 3% use the full ramp.
        if n:
            ordered = np.sort(lum)
            lo, hi = ordered[int(n * 0.03)], ordered[int(n * 0.97)]
            lum = np.clip((lum - lo) / ((hi - lo) or 1), 0, 1)
        self.lum = lum

        # Feather: characters within ~60px of the background or the photo's border fade out.
        feather = max(1, round(60 / self.cell_h))
        rr, cc = np.mgrid[0:rows, 0:cols]
        dist = np.minimum.reduce([cc + 1, cols - cc, rr + 1, rows - rr, np.full_like(rr, feather)])
        dist[bg] = 0
        for _ in range(feather):
            p = np.pad(dist, 1, constant_values=feather)
            dist = np.minimum.reduce(
                [dist, p[:-2, 1:-1] + 1, p[2:, 1:-1] + 1, p[1:-1, :-2] + 1, p[1:-1, 2:] + 1])
        self.fade = smooth(0, feather, dist[r, c])

        # Hair is split into thin strands with their own speed and timing. Only some catch the
        # wind (about 1 in 4, plus loose ones at the edge); the rest stay almost still.
        strand, wind_side = self._strands(self.c, self.r)
        active = (hash01(strand, 4) > 0.75) | ((self.fade < 0.9) & (hash01(strand, 5) > 0.4))
        self.sway = np.where(active, (0.6 + hash01(strand, 3) * 0.9) * (0.3 + 0.7 * wind_side), 0.08)
        self.wisp = np.full(n, -1, dtype=np.int32)

    def _strands(self, c, r):
        fx = self.settings["face"]["x"]
        strand = np.floor((c + np.sin(r * 0.08) * 2.5) / 1.5)
        return strand, smooth(fx - 0.05, fx + 0.3, c / self.cols)   # 0 = sheltered side

    def _build_fingers(self, c, r):
        n, cols, rows = len(c), self.cols, self.rows
        self.finger = np.full(n, -1)
        self.along = np.zeros(n)
        self.crease = np.zeros(n, dtype=bool)   # the gap between two fingers
        self.core = np.zeros(n, dtype=bool)     # the middle of a finger
        hand, fingers = self.settings["hand"], self.settings["fingers"]
        if len(hand) < 3 or not fingers or not n:
            return
        found = [distance_to_line(c, r, [(x * cols, y * rows) for x, y in f]) for f in fingers]
        d = np.array([f[0] for f in found])
        nearest = d.argmin(0)
        ordered = np.sort(np.vstack([d, np.full(n, 1e9)]), axis=0)
        hit = in_polygon(c / cols, r / rows, hand) & (ordered[0] < 2.2)
        self.finger[hit] = nearest[hit]
        self.along = np.array([f[1] for f in found])[nearest, np.arange(n)]
        self.crease = hit & (ordered[1] - ordered[0] < 0.6)
        self.core = hit & (ordered[0] < 0.7)

    def _add_flyaways(self):
        """Thin hairs over the background, drawn as faint - / | \\ ~ strokes.

        They are a pixel or two wide, so look at 4x4 samples per character: how much of the
        spot is covered by dark hair, and which way does the strand run?
        """
        sub, rows, cols = 4, self.rows, self.cols
        px = np.asarray(self.image.resize((cols * sub, rows * sub), Image.BILINEAR), dtype=np.float64)
        dark = (px[..., 3] >= 128) & (luminance(px) < 0.8)
        count = dark.reshape(rows, sub, cols, sub).sum(axis=(1, 3))
        cover = count / sub ** 2
        # Skip spots touching solid hair, or its edge would be traced as an outline.
        solid = np.pad(self.grid >= 0, 1)
        touching = np.lib.stride_tricks.sliding_window_view(solid, (3, 3)).any(axis=(2, 3))
        r, c = np.nonzero(~touching & (cover >= 0.06) & (cover <= 0.55))
        if not len(r):
            return

        colour = (px[..., :3] * dark[..., None]).reshape(rows, sub, cols, sub, 3).sum(axis=(1, 3))
        chars = []
        for ri, ci in zip(r, c):
            # Direction = spread of the dark samples in a 3x3-character window.
            top, left = max(0, (ri - 1) * sub), max(0, (ci - 1) * sub)
            y, x = np.nonzero(dark[top:(ri + 2) * sub, left:(ci + 2) * sub])
            x = x * CHAR_ASPECT   # undo the narrow character shape
            cxx, cyy = x.var(), y.var()
            cxy = (x * y).mean() - x.mean() * y.mean()
            spread = math.hypot(cxx - cyy, 2 * cxy) / (cxx + cyy + 1e-6)
            angle = (0.5 * math.atan2(2 * cxy, cxx - cyy)) % math.pi
            chars.append("~" if spread <= 0.35 else "-\\|/-"[int(angle / math.pi * 4 + 0.5)])

        n, cf, rf = len(r), c.astype(float), r.astype(float)
        strand, wind_side = self._strands(cf, rf)
        extra = {
            "c": cf, "r": rf, "rgb": colour[r, c] / count[r, c][:, None],
            "lum": np.full(n, 0.3), "wisp": glyph_ids(chars), "hair": np.ones(n),
            "fade": np.clip(cover[r, c] * 2.2, 0.25, 0.85),
            "sway": (0.7 + hash01(strand, 3) * 0.8) * (0.4 + 0.6 * wind_side),
            "delay": 0.4 + (REVEAL_SECONDS - 1.2) + hash01(cf, rf) * 0.6,
            "finger": np.full(n, -1), "along": np.zeros(n),
            "crease": np.zeros(n, dtype=bool), "core": np.zeros(n, dtype=bool),
        }
        for name, values in extra.items():
            setattr(self, name, np.concatenate([getattr(self, name), values]))

    def _build_backdrop(self):
        """Bigger, faint characters everywhere the portrait doesn't cover."""
        self.bg_h = self.cell_h * 2
        self.bg_w = self.bg_h * CHAR_ASPECT
        self.bg_cols = math.ceil(self.width / self.bg_w)
        self.bg_rows = math.ceil(self.height / self.bg_h)
        r, c = np.mgrid[0:self.bg_rows, 0:self.bg_cols].reshape(2, -1)
        gc = np.floor(((c + 0.5) * self.bg_w - self.x0) / self.cell_w).astype(int)
        gr = np.floor(((r + 0.5) * self.bg_h - self.y0) / self.cell_h).astype(int)
        inside = (gc >= 0) & (gc < self.cols) & (gr >= 0) & (gr < self.rows)
        hidden = np.zeros(len(r), dtype=bool)
        hidden[inside] = self.grid[gr[inside], gc[inside]] >= 0
        self.bg_r, self.bg_c = r[~hidden], c[~hidden]

        # Values that never change between frames.
        self.seed = hash01(self.r, self.c, 7)
        self.lower = smooth(0.45, 1, self.r / self.rows)
        self.hair_i = np.nonzero(self.hair > 0)[0]
        strand, _ = self._strands(self.c[self.hair_i], self.r[self.hair_i])
        self.phase = hash01(strand, 1) * 6.283
        self.speed = 0.6 + hash01(strand, 2) * 0.8

    def _build_eyes(self):
        self.eyes = []
        self.is_eye = np.zeros(len(self.c), dtype=bool)
        cells, us, vs, lids = [], [], [], []
        for e in self.settings["eyes"]:
            cx, cy = e["x"] * self.cols, e["y"] * self.rows
            rx, ry = max(e["w"] * self.cols / 2, 0.5), max(e["h"] * self.rows / 2, 1.5)
            self.eyes.append((cx, cy, rx, ry))
            u, v = (self.c - cx) / rx, (self.r - cy) / ry
            idx = np.nonzero((u * u + v * v <= 1) & (self.wisp < 0) & ~self.is_eye)[0]
            if not len(idx):
                continue
            # Eyelid colour = skin just above the eye.
            lid = self.cell_at(np.array([round(cy - ry - 1.5)]), np.array([round(cx)]))[0]
            self.is_eye[idx] = True
            cells.append(idx)
            us.append(u[idx])
            vs.append(v[idx])
            lids.append(np.full(len(idx), lid if lid >= 0 else idx[0]))
        self.eye_i = np.concatenate(cells) if cells else np.zeros(0, dtype=int)
        if cells:
            self.eye_u, self.eye_v = np.concatenate(us), np.concatenate(vs)
            self.eye_lid = np.concatenate(lids)

    def cell_at(self, r, c):
        """Index of the cell at each grid position, or -1."""
        ok = (r >= 0) & (r < self.rows) & (c >= 0) & (c < self.cols)
        out = np.full(len(r), -1)
        out[ok] = self.grid[r[ok], c[ok]]
        return out

    def set_theme(self, theme):
        self.dark = theme == "dark"
        n = np.clip(((self.lum if self.dark else 1 - self.lum) - 0.04) / 0.92, 0, 1)
        # Dark hair still gets light strokes; edge characters get lighter so the outline dissolves.
        ink = (0.2 + 0.8 * n ** 0.85) * (0.45 + 0.55 * self.fade)
        step = np.clip(np.floor(ink * (len(RAMP) - 1) + 0.5).astype(int), 0, len(RAMP) - 1)
        self.ch = np.where(self.wisp >= 0, self.wisp, RAMP_IDS[step])
        # The photo's own colour, a little more saturated, at the brightness of the tone.
        grey = self.rgb.mean(1, keepdims=True)
        col = grey + (self.rgb - grey) * 1.35
        value = 120 + ink * 135 if self.dark else 110 - ink * 100
        self.color = np.clip(col / np.maximum(col.max(1, keepdims=True), 1) * value[:, None], 0, 255) / 255

    # ---------- One frame ----------
    def animate(self, t, motion, gaze, mouse, presence, radius, ripples):
        """Characters at time t: (x, y, glyph, rgb, alpha, glow), for visible cells only.

        mouse and ripples [(x, y, age)] are in portrait space.
        """
        p = (t - self.delay) / 0.7          # reveal: < 0 hidden, 0..1 scrambling, > 1 settled
        settled = p >= 1
        ch, color, alpha = self.ch.copy(), self.color, self.fade * np.clip(p, 0, 1)
        scramble = SCRAMBLE_IDS[np.floor(t * 30 + self.seed * 100).astype(int) % len(SCRAMBLE_IDS)]
        ch = np.where(settled, ch, scramble)
        x = self.x0 + self.c * self.cell_w
        y = self.y0 + self.r * self.cell_h
        glow = np.zeros(len(x))

        # Breathing: the chest rises and widens slightly, the shoulders sway a touch.
        breathe = math.sin(t * 1.25) * motion   # ~12 breaths a minute
        chest_x = self.x0 + self.cols * self.cell_w * 0.5
        y -= breathe * 3.2 * self.lower
        x += ((x - chest_x) * 0.006 * breathe + math.sin(t * 0.55) * 1.6 * motion) * self.lower

        # Hair: gusts push the strands along the wind, then they settle back.
        i, wind = self.hair_i, self.settings["wind"]
        if len(i):
            w = self.hair[i] * self.sway[i] * motion
            gust = (0.5 + 0.5 * np.sin(t * self.speed + self.phase - self.r[i] * 0.09)) ** 2
            flutter = np.sin(t * self.speed * 3.1 + self.r[i] * 0.35 + self.phase * 2) * 0.25
            x[i] += (wind["x"] * gust * 2.4 + flutter) * w * self.cell_w
            y[i] += wind["y"] * gust * 2.4 * w * self.cell_h * 0.6

        # Fingers: a dark gap, a brighter core, and a glint running from knuckle to tip.
        on = (self.finger >= 0) & settled
        if on.any():
            gap, rest = on & self.crease, on & ~self.crease
            ch[gap] = GLYPH_ID[":"]
            alpha[gap] *= 0.5
            ch[rest & self.core] = GLYPH_ID["@"]
            wave = (t * 0.7 - self.finger[rest] * 0.18) % 2.5
            glint = 1 - np.abs(wave * 1.6 - self.along[rest]) * 4
            glow[rest] = np.maximum(np.where(self.core[rest], 0.25, 0.1), glint * 0.9)

        if len(self.eye_i):
            color = color.copy()
            self._animate_eyes(t, gaze, settled, ch, color)

        # Cursor: soft water-like ripples rolling outward from the pointer.
        if presence > 0.01:
            dx, dy = x - mouse[0], y - mouse[1]
            d = np.hypot(dx, dy)
            f = np.clip(1 - (d / radius) ** 2, 0, 1) ** 2 * presence
            wave = np.sin(d * 0.09 - t * 6)
            push = wave * f * 4.5 * motion / np.maximum(d, 1)
            x += dx * push
            y += dy * push
            glow = np.maximum(glow, np.maximum(wave, 0) * f * 0.6)

        # Clicks: an expanding ring that lifts and lights the characters.
        for rx, ry, age in ripples:
            dx, dy = x - rx, y - ry
            d = np.hypot(dx, dy)
            k = np.clip(1 - np.abs(d - age * 420) / 50, 0, 1) ** 2 * max(0, 1 - age / 2.5)
            x += dx / np.maximum(d, 1) * k * 10
            y += dy / np.maximum(d, 1) * k * 10
            glow = np.maximum(glow, k)

        # Shimmer: a few random characters twinkle each moment.
        twinkle = settled & (hash01(self.c, self.r, math.floor(t * 4)) > 0.996)
        glow[twinkle] = np.maximum(glow[twinkle], 0.6)

        show = (p > 0) & (ch != SPACE)
        return x[show], y[show], ch[show], color[show], alpha[show], (glow * self.fade)[show]

    def _animate_eyes(self, t, gaze, settled, ch, color):
        """Move the pupils toward the gaze; close the lids when blinking (edits ch and color)."""
        i, v, blink = self.eye_i, self.eye_v, blink_amount(t)
        ready = settled[i]
        src = self.cell_at((self.r[i] - round(gaze[1])).astype(int),
                           (self.c[i] - round(gaze[0] * 2)).astype(int))
        move = ready & (src >= 0) & self.is_eye[src] & (np.abs(self.eye_u) < 0.85)
        ch[i[move]], color[i[move]] = self.ch[src[move]], self.color[src[move]]
        lid_line = -1 + 2.2 * blink      # moves from the top (-1) to the bottom
        shut = ready & (v < lid_line - 0.35)
        ch[i[shut]], color[i[shut]] = self.ch[self.eye_lid[shut]], self.color[self.eye_lid[shut]]
        if blink > 0.05:
            lash = ready & ~shut & (v < lid_line + 0.35)
            ch[i[lash]], color[i[lash]] = GLYPH_ID["-"], (42 if self.dark else 17) / 255

    def backdrop(self, t, motion):
        """Drifting ASCII fog, brighter inside a diagonal beam of light: (x, y, glyph, alpha)."""
        c, r, tm = self.bg_c, self.bg_r, t * motion
        n = (np.sin(c * 0.09 + tm * 0.35) + np.sin(r * 0.15 - tm * 0.25 + c * 0.03)
             + np.sin((c + r) * 0.05 + tm * 0.2))
        u, w = c / self.bg_cols, r / self.bg_rows
        beam = np.exp(-((u - 0.15 - w * 0.55) * 4.2) ** 2) * (1 - w * 0.5)
        level = (n + 3) / 6 * (0.35 + beam * 0.9)
        on = level >= 0.26
        level = level[on]
        ids = BG_IDS[np.clip((level * len(BG_RAMP)).astype(int), 1, len(BG_RAMP) - 1)]
        alpha = smooth(0, 1.5, t) * np.clip((level - 0.26) * (0.9 if self.dark else 0.6), 0, 0.45)
        return c[on] * self.bg_w, r[on] * self.bg_h, ids, alpha
