"""Draws the scene with OpenGL: characters, glow, vignette, film grain and messages."""
from __future__ import annotations

import math

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .portrait import GLYPHS, REVEAL_SECONDS, smooth

FONTS = {
    True: ["/System/Library/Fonts/Supplemental/Courier New Bold.ttf", "courbd.ttf",
           "LiberationMono-Bold.ttf", "DejaVuSansMono-Bold.ttf"],
    False: ["/System/Library/Fonts/Supplemental/Courier New.ttf", "cour.ttf",
            "LiberationMono-Regular.ttf", "DejaVuSansMono.ttf"],
}


def load_font(size, bold=False):
    for name in FONTS[bold]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


GLYPH_VS = """
#version 330
uniform vec2 screen; uniform vec2 grid;
in vec2 corner; in vec2 pos; in vec2 size; in float glyph; in vec4 color;
out vec2 uv; out vec4 tint;
void main() {
    vec2 p = (pos + corner * size) / screen;
    gl_Position = vec4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
    uv = (vec2(mod(glyph, grid.x), floor(glyph / grid.x)) + corner) / grid;
    tint = color;
}"""
GLYPH_FS = """
#version 330
uniform sampler2D atlas;
in vec2 uv; in vec4 tint; out vec4 frag;
void main() { frag = vec4(tint.rgb, tint.a * texture(atlas, uv).r); }"""

# A rectangle in screen pixels, used by every other pass.
RECT_VS = """
#version 330
uniform vec2 screen; uniform vec4 rect;
in vec2 corner; out vec2 uv;
void main() {
    vec2 p = (rect.xy + corner * rect.zw) / screen;
    gl_Position = vec4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
    uv = corner;
}"""
IMAGE_FS = """
#version 330
uniform sampler2D tex; in vec2 uv; out vec4 frag;
void main() { frag = texture(tex, uv); }"""
SPOT_FS = """
#version 330
uniform float strength; in vec2 uv; out vec4 frag;
void main() {
    float k = clamp(1.0 - length(uv * 2.0 - 1.0), 0.0, 1.0);
    frag = vec4(vec3(k), strength * k);
}"""
# Framebuffer textures are bottom-up, hence the flipped y below.
BLUR_FS = """
#version 330
uniform sampler2D tex; uniform vec2 dir; in vec2 uv; out vec4 frag;
void main() {
    vec2 p = vec2(uv.x, 1.0 - uv.y);
    vec3 sum = vec3(0.0); float total = 0.0;
    for (int i = -5; i <= 5; i++) {
        float w = exp(-float(i * i) / 5.56);   // sigma 1.67 texels = 5px on screen
        sum += texture(tex, p + dir * float(i)).rgb * w; total += w;
    }
    frag = vec4(sum / total, 1.0);
}"""
LENS_FS = """
#version 330
uniform sampler2D scene; uniform sampler2D bloom; uniform sampler2D grain;
uniform vec2 screen; uniform vec2 jitter;
uniform float glow; uniform float vignette; uniform float grain_amount; uniform float fade;
in vec2 uv; out vec4 frag;
void main() {
    vec2 p = vec2(uv.x, 1.0 - uv.y);
    vec3 c = min(texture(scene, p).rgb + texture(bloom, p).rgb * glow, 1.0);
    float inner = screen.y * 0.45, outer = max(screen.x * 0.66, screen.y * 0.75);
    float d = length((uv - 0.5) * screen);
    c *= 1.0 - vignette * clamp((d - inner) / (outer - inner), 0.0, 1.0);
    float g = texture(grain, uv * screen / 160.0 + jitter).r;
    vec3 overlay = mix(2.0 * c * g, 1.0 - 2.0 * (1.0 - c) * (1.0 - g), step(0.5, c));
    frag = vec4(mix(c, overlay, grain_amount) * fade, 1.0);
}"""


class Atlas:
    """Every character drawn once into a texture, plus a solid tile used for dust."""
    COLUMNS = 8

    def __init__(self, ctx, font_px, scale, bold):
        """font_px: size on screen; scale: texture pixels per screen pixel."""
        px = font_px * scale
        font, pad = load_font(px, bold), 4
        ascent, descent = font.getmetrics()
        tw = math.ceil(max(font.getlength(ch) for ch in GLYPHS)) + 2 * pad
        th = ascent + descent + 2 * pad
        self.solid = len(GLYPHS)
        tile_rows = math.ceil((len(GLYPHS) + 1) / self.COLUMNS)
        sheet = Image.new("L", (tw * self.COLUMNS, th * tile_rows))
        draw = ImageDraw.Draw(sheet)
        for i, ch in enumerate(GLYPHS):
            x, y = i % self.COLUMNS * tw, i // self.COLUMNS * th
            draw.text((x + pad, y + pad), ch, font=font, fill=255, anchor="la")
        x, y = self.solid % self.COLUMNS * tw, self.solid // self.COLUMNS * th
        draw.rectangle((x, y, x + tw - 1, y + th - 1), fill=255)

        self.grid = (self.COLUMNS, tile_rows)
        self.size, self.pad = (tw / scale, th / scale), pad / scale
        self.texture = ctx.texture(sheet.size, 1, sheet.tobytes(), alignment=1)
        self.texture.build_mipmaps(max_level=2)   # tiles would bleed into each other beyond this
        self.texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)


class Renderer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.quad = ctx.buffer(np.array([0, 0, 1, 0, 0, 1, 1, 1], dtype="f4").tobytes())
        self.instances = ctx.buffer(reserve=36 * 1024, dynamic=True)
        self.glyphs = ctx.program(vertex_shader=GLYPH_VS, fragment_shader=GLYPH_FS)
        self.glyph_vao = ctx.vertex_array(self.glyphs, [
            (self.quad, "2f", "corner"),
            (self.instances, "2f 2f 1f 4f/i", "pos", "size", "glyph", "color")])
        self.passes = {}
        for name, fs in dict(image=IMAGE_FS, spot=SPOT_FS, blur=BLUR_FS, lens=LENS_FS).items():
            prog = ctx.program(vertex_shader=RECT_VS, fragment_shader=fs)
            self.passes[name] = prog, ctx.vertex_array(prog, [(self.quad, "2f", "corner")])
        self.rng = np.random.default_rng()
        self.grain = ctx.texture((160, 160), 1, self.rng.integers(0, 256, 25600, dtype="u1").tobytes(),
                                 alignment=1)
        self.dust = self.rng.random((4, 90))   # x, y, size, phase
        self.targets = []
        self.atlas = self.bg_atlas = self.overlay = None
        self.messages = {}

    def resize(self, width, height, fb_width, fb_height):
        """width/height in window points, fb_* in real pixels (twice as many on Retina)."""
        self.screen, self.fb_size, self.dpr = (width, height), (fb_width, fb_height), fb_width / width
        old = self.targets
        small = (math.ceil(width / 3), math.ceil(height / 3))
        self.scene_tex = self.ctx.texture((fb_width, fb_height), 4)
        self.scene_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.blur_tex = [self.ctx.texture(small, 4) for _ in range(2)]
        for tex in [self.scene_tex, *self.blur_tex]:
            tex.repeat_x = tex.repeat_y = False
        self.scene = self.ctx.framebuffer([self.scene_tex])
        self.blur = [self.ctx.framebuffer([tex]) for tex in self.blur_tex]
        self.targets = [self.scene, *self.blur, self.scene_tex, *self.blur_tex]
        self.scene.use()   # never leave a released framebuffer bound
        for obj in old:
            obj.release()
        self._drop_messages()

    def set_portrait(self, portrait):
        """Prepare the fonts for this portrait's character size."""
        for atlas in (self.atlas, self.bg_atlas):
            if atlas:
                atlas.texture.release()
        if self.overlay:
            self.overlay.release()
        self.overlay = None
        # Drawn at twice the size so characters stay crisp in the opening close-up.
        self.atlas = Atlas(self.ctx, portrait.cell_h * 1.1, self.dpr * 2, bold=True)
        self.bg_atlas = Atlas(self.ctx, portrait.bg_h * 0.95, self.dpr * 2, bold=False)

    # ---------- Drawing primitives ----------
    def _characters(self, atlas, x, y, glyph, rgb, alpha, size=None, zoom=1.0):
        n = len(x)
        if not n:
            return
        data = np.empty((n, 9), dtype="f4")
        pad = 0 if size is not None else atlas.pad * zoom
        data[:, 0], data[:, 1] = x - pad, y - pad
        data[:, 2:4] = size if size is not None else np.multiply(atlas.size, zoom)
        data[:, 4], data[:, 5:8], data[:, 8] = glyph, rgb, alpha
        self.instances.orphan(max(data.nbytes, self.instances.size))
        self.instances.write(data.tobytes())
        self.glyphs["screen"], self.glyphs["grid"] = self.screen, atlas.grid
        atlas.texture.use(0)
        self.glyph_vao.render(moderngl.TRIANGLE_STRIP, instances=n)

    def _rect(self, name, rect=None, **uniforms):
        prog, vao = self.passes[name]
        for key, value in dict(uniforms, screen=self.screen, rect=rect or (0, 0, *self.screen)).items():
            prog[key] = value
        vao.render(moderngl.TRIANGLE_STRIP)

    # ---------- One frame ----------
    def draw(self, target, portrait, t, view, debug=False):
        """view: the camera and pointer for this frame (see app.View)."""
        ctx, dark = self.ctx, portrait.dark
        self.scene.use()
        self.scene.clear(*[5 / 255 if dark else 242 / 255] * 3, 1)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        x, y, glyph, alpha = portrait.backdrop(t, view.motion)
        self._characters(self.bg_atlas, x, y, glyph, (200 if dark else 90) / 255, alpha)
        self._dust(t, dark)

        # The rest is seen through the camera.
        if view.presence > 0.01:
            r = view.radius * 1.3 * view.zoom
            mx, my = view.to_screen(*view.mouse)
            self._rect("spot", (mx - r, my - r, 2 * r, 2 * r),
                       strength=(0.12 if dark else 0.5) * view.presence)
        x, y, glyph, rgb, alpha, glow = portrait.animate(
            t, view.motion, view.gaze, view.mouse, view.presence, view.radius, view.ripples)
        x, y = view.to_screen(x, y)
        self._characters(self.atlas, x, y, glyph, rgb, alpha, zoom=view.zoom)
        lit = glow > 0.03   # light overlay on glowing characters
        self._characters(self.atlas, x[lit], y[lit], glyph[lit], 1.0 if dark else 0.0,
                         np.minimum(1, glow[lit] * 0.8), zoom=view.zoom)
        if debug:
            self._debug(portrait, view)

        ctx.disable(moderngl.BLEND)
        self.scene_tex.build_mipmaps()   # its filter needs them in both themes
        if dark:
            self._bloom()
        target.use()
        self.scene_tex.use(0)
        self.blur_tex[1].use(1)
        self.grain.use(2)
        self._rect("lens", scene=0, bloom=1, grain=2, jitter=tuple(self.rng.random(2)),
                   glow=0.6 if dark else 0.0, vignette=0.6 if dark else 0.25,
                   grain_amount=0.05 if dark else 0.06, fade=float(smooth(0, 1.2, t)))

    def _dust(self, t, dark):
        dx, dy, s, phase = self.dust
        s = 0.2 + s * 0.8
        x = (dx + t * 0.004 * s) % 1 * self.screen[0]
        y = (dy - t * 0.006 * s) % 1 * self.screen[1] + np.sin(t * 0.5 + phase * 6.28) * 8
        self._characters(self.bg_atlas, x, y, self.bg_atlas.solid, 1.0 if dark else 0.0,
                         0.35 if dark else 0.2, size=np.stack([s, s], axis=1) * 1.8)

    def _bloom(self):
        """A blurred low-resolution copy, added on top by the lens pass."""
        w, h = self.blur_tex[0].size
        for source, target, step in ((self.scene_tex, self.blur[0], (1 / w, 0)),
                                     (self.blur_tex[0], self.blur[1], (0, 1 / h))):
            target.use()
            source.use(0)
            self._rect("blur", tex=0, dir=step)

    def _debug(self, p, view):
        """The photo and every setting as green shapes."""
        if self.overlay is None:
            w, h = round(p.cols * p.cell_w * self.dpr), round(p.rows * p.cell_h * self.dpr)
            img = p.image.resize((w, h))
            img.putalpha(img.getchannel("A").point(lambda a: a * 2 // 5))
            draw, st, lime = ImageDraw.Draw(img), p.settings, (0, 255, 0, 255)
            line = max(1, round(self.dpr))
            f = st["face"]
            ovals = [(f["x"], f["y"], f["w"], f["h"])]
            ovals += [(cx / p.cols, cy / p.rows, rx / p.cols, ry / p.rows) for cx, cy, rx, ry in p.eyes]
            for x, y, rx, ry in ovals:
                draw.ellipse(((x - rx) * w, (y - ry) * h, (x + rx) * w, (y + ry) * h),
                             outline=lime, width=line)
            closed = [*st["body"], *([st["hand"]] if st["hand"] else [])]
            for pts in [[*poly, poly[0]] for poly in closed] + st["fingers"]:
                draw.line([(x * w, y * h) for x, y in pts], fill=lime, width=line)
            self.overlay = self.ctx.texture(img.size, 4, img.tobytes())
        self.overlay.use(0)
        x, y = view.to_screen(p.x0, p.y0)
        self._rect("image", (x, y, p.cols * p.cell_w * view.zoom, p.rows * p.cell_h * view.zoom), tex=0)

    # ---------- Messages ----------
    def _drop_messages(self):
        for tex in self.messages.values():
            tex.release()
        self.messages = {}

    def message(self, target, text, center=False):
        """A text box at the bottom of the window, or plain text in the middle."""
        if text not in self.messages:
            self._drop_messages()
            k = self.dpr
            font, pad = load_font((17 if center else 14) * k, bold=center), 14 * k
            probe = ImageDraw.Draw(Image.new("L", (1, 1)))
            box = probe.multiline_textbbox((0, 0), text, font=font, spacing=6 * k)
            size = math.ceil(box[2] + 2 * pad), math.ceil(box[3] + 2 * pad)
            img = Image.new("RGBA", size, (238, 238, 238, 0))
            draw = ImageDraw.Draw(img)
            if not center:
                draw.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), 10 * k, fill=(20, 20, 20, 225))
            draw.multiline_text((pad, pad), text, font=font, fill=(238, 238, 238, 255),
                                spacing=6 * k, align="center" if center else "left")
            self.messages[text] = self.ctx.texture(size, 4, img.tobytes())
        tex = self.messages[text]
        w, h = tex.width / self.dpr, tex.height / self.dpr
        shrink = min(1, self.screen[0] * 0.95 / w)
        w, h = w * shrink, h * shrink
        x = (self.screen[0] - w) / 2
        y = (self.screen[1] - h) / 2 if center else self.screen[1] - h - 24
        target.use()
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        tex.use(0)
        self._rect("image", (x, y, w, h), tex=0)

    def capture(self, portrait, t, view, debug=False):
        """Render one frame off screen and return it as an image."""
        tex = self.ctx.texture(self.fb_size, 3)
        fbo = self.ctx.framebuffer([tex])
        self.draw(fbo, portrait, t, view, debug)
        data = fbo.read(components=3, alignment=1)
        self.scene.use()
        fbo.release()
        tex.release()
        return Image.frombytes("RGB", self.fb_size, data).transpose(Image.FLIP_TOP_BOTTOM)


def camera(portrait, t, motion):
    """Starts close on the eyes, pulls back during the reveal, then drifts slowly.

    Returns (fx, fy, drift_x, drift_y, zoom).
    """
    p, face = portrait, portrait.settings["face"]
    eye_y = p.eyes[0][1] / p.rows if p.eyes else face["y"]
    intro = 1 - (1 - min(max(t / (REVEAL_SECONDS + 1.6), 0), 1)) ** 3
    fx = p.x0 + face["x"] * p.cols * p.cell_w
    fy = p.y0 + (eye_y + (face["y"] - eye_y) * intro) * p.rows * p.cell_h
    push = 0.05 * smooth(REVEAL_SECONDS, REVEAL_SECONDS + 5, t) * (0.5 - 0.5 * math.cos(t * 0.14))
    zoom = (1 + (1 - intro) * 0.9 * motion) * (1 + motion * push)
    return fx, fy, math.sin(t * 0.21) * 8 * motion, math.cos(t * 0.17) * 5 * motion, float(zoom)
