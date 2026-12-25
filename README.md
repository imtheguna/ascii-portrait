# ASCII Portrait

Turn any photo into a living portrait made of glowing characters. It breathes, blinks, follows
your cursor with its eyes, and its hair moves in the wind.

![A drawn face rendered as glowing ASCII characters](docs/demo.png)

Your photo stays on your computer: the app never uses the network.

## Install

You need Python 3.9 or newer and a computer with OpenGL 3.3 (almost any from the last ten years).

```bash
git clone https://github.com/YOUR-USERNAME/ascii-portrait.git
cd ascii-portrait
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install .
```

## Use

```bash
ascii-portrait my-photo.jpg
```

Or run `ascii-portrait` on its own and drop a photo onto the window.

Show up to 4 photos together, all following the same cursor:

```bash
ascii-portrait one.jpg two.jpg three.jpg four.jpg
```

Two or three share the window side by side; four make a 2x2 grid. You can also select or drop
several files at once.

**Then press `C`** and click the left eye, the right eye and the bottom of the chin. This switches on
blinking and eye-tracking. It is saved next to the photo as `my-photo.portrait.json`, so you only do
it once per photo. With several photos open, point at the one you want to set up before pressing `C`.

| Control | Action |
|---|---|
| Move / click the mouse | Spotlight and ripples; the eyes follow |
| `C` | Set-up: click eyes and chin (`Esc` cancels) |
| `T` | Switch between dark and paper themes |
| `R` | Replay the opening |
| `S` | Save a PNG in the current folder |
| `D` | Show the photo and all settings as green shapes |
| `O`, or drop files | Open other photos (up to 4) |
| `Q` | Quit |

### Options

| Option | Meaning |
|---|---|
| `--theme dark\|paper` | Starting theme |
| `--size 1280x800` | Window size |
| `--char-size 9.5` | Character height in px; lower = more detail (smaller by default for several photos) |
| `--reduce-motion` | Much gentler movement |
| `--snapshot out.png --at 8` | Save the frame at 8 seconds, without opening a window |

### Best photos

- A plain white background, or a PNG with a transparent one. It is removed automatically.
- Head and shoulders, evenly lit, 700-1200 px wide.
- JPEG, PNG or WebP. Convert iPhone HEIC photos to JPEG first.

## Fine-tune

Edit `my-photo.portrait.json` and reopen the photo. Positions are fractions of the photo:
`x` 0 = left, 1 = right; `y` 0 = top, 1 = bottom. Press `D` to check them.

| Setting | What it does | Example |
|---|---|---|
| `eyes` | Eye centres and sizes | set by pressing `C` |
| `face` | Face oval; dark areas outside it count as hair | set by pressing `C` |
| `wind` | Direction the hair blows | `{"x": 1, "y": -0.2}` |
| `body` | Dark clothing, so it doesn't blow like hair | `[[[0.05, 0.88], [0.2, 0.87], [0.25, 1], [0.05, 1]]]` |
| `hand` | Outline of a visible hand | `[[0.23, 0.55], [0.28, 0.45], [0.35, 0.6]]` |
| `fingers` | Each finger, from knuckle to tip | `[[[0.23, 0.55], [0.26, 0.49], [0.29, 0.46]]]` |

## Develop

```bash
python -m pip install -e ".[test]"
python -m pytest
```

In `src/ascii_portrait/`, `portrait.py` turns the photo into characters and moves them (numpy),
`renderer.py` draws them (OpenGL), and `app.py` is the window, input and command line.
Photos and `*.portrait.json` are git-ignored so nobody commits a face by accident.

## Credits

A Python port of [animated-ASCII-portrait](https://github.com/aiwithaarzoo/animated-ASCII-portrait)
by [@aiwithaarzoo](https://github.com/aiwithaarzoo). [MIT license](LICENSE), like the original.
