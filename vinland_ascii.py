"""Turns a video into colour ASCII and scrolls its own source code over it.

    python vinland_ascii.py                          play video.mp4 in a window
    python vinland_ascii.py clip.mp4                 play another video
    python vinland_ascii.py clip.mp4 -o ascii.mp4    save it, with sound
"""
import argparse
import io
import keyword
import subprocess
import sys
import time
import tokenize
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CW, CH = 7, 12
COLS, ROWS = 366, 120
W, H = COLS * CW, ROWS * CH
CHARS = " .'`^,:;-_~+=!?/\\|()[]{}<>*%&$#@"
LUMA = np.array([.114, .587, .299], np.float32)   # BGR
HERE = Path(__file__).resolve().parent
FONT = str(HERE / "fonts" / "JetBrainsMono-Bold.ttf")


def font(size):
    return ImageFont.truetype(FONT, size)


def glyph(c, f):
    im = Image.new("L", (CW, CH))
    middle = CW / 2, CH / 2 + .5
    ImageDraw.Draw(im).text(middle, c, 255, f, anchor="mm")
    return np.array(im)


def build_atlas():
    """Draw every symbol and measure its ink in a 2 x 3 grid."""
    f = font(12)
    atlas = np.stack([glyph(c, f) for c in CHARS])
    shape = [cv2.resize(g, (2, 3), interpolation=cv2.INTER_AREA)
             for g in atlas]
    shape = np.stack(shape).reshape(-1, 6) / np.float32(255)
    ink = shape.mean(1)
    # mix rank and real ink: every tone gets several symbols
    rank = ink.argsort().argsort() / (len(CHARS) - 1)
    weight = .6 * rank + .4 * ink / ink.max()
    shape = 1.6 * (shape - ink[:, None])
    atlas = atlas / np.float32(255)
    return atlas, weight.astype(np.float32), shape


ATLAS, WEIGHT, SHAPE = build_atlas()
# every cell has its own taste, so flat areas mix symbols
RNG = np.random.default_rng(7)
TASTE = RNG.random((ROWS, COLS, len(CHARS)), np.float32) * .4
TASTE += .3 * (SHAPE ** 2).sum(1)


def shrink(img, kx=1, ky=1):
    size = COLS * kx, ROWS * ky
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def grow(cells):
    nearest = cv2.INTER_NEAREST
    return cv2.resize(cells, (W, H), interpolation=nearest)


def tones(frame):
    """Sharpened brightness of the 2 x 3 parts of every cell."""
    luma = shrink(frame, 2, 3).astype(np.float32) @ LUMA / 255
    luma += 1.3 * (luma - cv2.GaussianBlur(luma, (0, 0), 3))
    luma = np.clip(luma, 0, 1) ** .75
    luma = luma.reshape(ROWS, 3, COLS, 2).swapaxes(1, 2)
    return luma.reshape(ROWS, COLS, 6)


def ascii_frame(frame, prev):
    # brightness of the 2x3 parts of each cell
    tone = tones(frame)
    light = tone.mean(2, keepdims=True)
    # how badly does each symbol fit each cell?
    cost = 20 * (light - WEIGHT) ** 2 + TASTE
    cost -= 2 * (tone - light) @ SHAPE.T
    # keep the old symbol while it still fits
    if prev is not None:
        old = np.take_along_axis(cost, prev, 2)
        np.put_along_axis(cost, prev, old - .15, 2)
    # the best fit wins: & / ( ) = ? + ^ '
    char = cost.argmin(2)
    return paint(frame, ATLAS[char]), char[..., None]


def paint(frame, glyphs):
    ink = glyphs.swapaxes(1, 2).reshape(H, W)
    cell = shrink(frame).astype(np.float32) / 255
    top = cell.max(2, keepdims=True)
    hue = cell / np.maximum(top, 1e-3)
    grey = hue.mean(2, keepdims=True)
    hue = np.clip(grey + (hue - grey) * 1.15, 0, 1)
    fg = hue * np.clip(top ** .6 * 1.25, 0, 1) * 255
    back = shrink(frame, 2, 2) * .42
    fg, back = grow(fg.astype(np.uint8)), grow(back.astype(np.uint8))
    return cv2.blendLinear(fg, back, ink, 1 - ink)


class CodePanel:
    """The source of this file, scrolling while it runs."""
    X, Y, WIDTH, LINES, STEP, SIZE = 24, 22, 784, 15, 23, 18
    RADIUS, GLASS = 28, .5   # corner size, brightness behind the code
    SPEED = 3   # pixels per frame

    def __init__(self):
        src = Path(__file__).read_text(encoding="utf-8")
        first = src[:src.index("COLS, ROWS")].count("\n")
        rows = src.split("\n")
        colour = [[(222, 226, 232)] * len(r) for r in rows]
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            c = self.colour_of(t)
            for n in range(t.start[0], t.end[0] + 1) if c else ():
                lo = t.start[1] if n == t.start[0] else 0
                hi = t.end[1] if n == t.end[0] else len(rows[n - 1])
                colour[n - 1][lo:hi] = [c] * (hi - lo)
        f = font(self.SIZE)
        adv = f.getlength("M")
        im = Image.new("RGB", (self.WIDTH, (len(rows) - first) * self.STEP))
        d = ImageDraw.Draw(im)
        for y, n in enumerate(range(first, len(rows))):
            d.text((16, y * self.STEP), f"{n + 1:>3}", font=f, fill=(110, 118, 128))
            for k, ch in enumerate(rows[n]):
                d.text((16 + (k + 5) * adv, y * self.STEP), ch, font=f, fill=colour[n][k])
        self.strip = np.array(im)[..., ::-1].astype(np.float32)
        self.clear = 1 - self.strip.max(2, keepdims=True) / 255
        self.h = self.LINES * self.STEP
        edge = np.minimum(np.arange(self.h), np.arange(self.h)[::-1]) / 30
        self.fade = np.clip(edge, 0, 1).astype(np.float32)[:, None, None]
        # rounded rectangle, drawn 4 times larger for smooth corners
        big = Image.new("L", (self.WIDTH * 4, self.h * 4))
        ImageDraw.Draw(big).rounded_rectangle(
            (0, 0, self.WIDTH * 4 - 1, self.h * 4 - 1), self.RADIUS * 4, fill=255)
        mask = big.resize((self.WIDTH, self.h), Image.LANCZOS)
        self.mask = np.array(mask) / np.float32(255)

    @staticmethod
    def colour_of(t):
        if t.type == tokenize.COMMENT:
            return 128, 150, 140
        if t.type == tokenize.STRING:
            return 165, 210, 130
        if t.type == tokenize.NUMBER:
            return 245, 180, 110
        if t.type == tokenize.NAME and keyword.iskeyword(t.string):
            return 240, 120, 130
        if t.type == tokenize.NAME and callable(globals().get(t.string)):
            return 120, 200, 250

    def draw(self, art, n):
        rows = np.arange(n * self.SPEED, n * self.SPEED + self.h) % len(self.strip)
        box = art[self.Y:self.Y + self.h, self.X:self.X + self.WIDTH]
        # frosted glass: blur a small copy, then enlarge it
        glass = cv2.resize(
            box, (self.WIDTH // CW // 2, self.h // CH), interpolation=cv2.INTER_AREA)
        glass = cv2.GaussianBlur(glass, (0, 0), .8).astype(np.float32) * self.GLASS
        glass = cv2.resize(glass, (self.WIDTH, self.h), interpolation=cv2.INTER_CUBIC)
        glass *= 1 - self.fade * (1 - self.clear[rows])
        glass += self.strip[rows] * self.fade
        glass = np.clip(glass, 0, 255).astype(np.uint8)
        box[:] = cv2.blendLinear(glass, box.copy(), self.mask, 1 - self.mask)


def fit(frame):
    """Add black bars when the video is not 16:9."""
    h, w = frame.shape[:2]
    x, y = max(0, round(h * W / H) - w) // 2, max(0, round(w * H / W) - h) // 2
    if x < 8 and y < 8:
        return frame
    return cv2.copyMakeBorder(frame, y, y, x, x, cv2.BORDER_CONSTANT)


class Renderer:
    def __init__(self):
        self.panel = CodePanel()
        self.prev = self.thumb = None

    def __call__(self, frame, n):
        frame = fit(frame)
        thumb = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.thumb is not None and abs(thumb - self.thumb).mean() > 20:
            self.prev = None   # scene cut
        self.thumb = thumb
        art, self.prev = ascii_frame(frame, self.prev)
        self.panel.draw(art, n)
        return art


def play(video, fps):
    """Real time playback: frames are skipped when the computer is too slow."""
    title = "ASCII  (Esc: quit)"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(title, 1280, 720)
    render = Renderer()
    while True:
        video.set(cv2.CAP_PROP_POS_FRAMES, 0)
        start, n = time.perf_counter(), 0
        while video.grab():
            late = time.perf_counter() - start - n / fps
            if late <= 1 / fps or n == 0:
                art = render(video.retrieve()[1], n)
                cv2.imshow(title, art)
                wait = start + (n + 1) / fps - time.perf_counter()
                key = cv2.waitKey(max(1, int(wait * 1000))) & 255
                closed = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                if key in (27, ord("q")) or closed:
                    return
            n += 1
        if n == 0:
            return


def save(video, fps, src, dst):
    import imageio_ffmpeg
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    bt709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    out = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
         "-i", src, "-map", "0:v", "-map", "1:a?",
         "-vf", "scale=out_color_matrix=bt709:out_range=tv",
         "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p", *bt709,
         "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", dst],
        stdin=subprocess.PIPE)
    render, n = Renderer(), 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        out.stdin.write(render(frame, n).tobytes())
        n += 1
        print(f"\r{n}/{total} frames", end="", flush=True)
    out.stdin.close()
    print()
    if out.wait():
        sys.exit("ffmpeg could not write the video")
    print("saved:", dst)


def main():
    p = argparse.ArgumentParser(description="Colour ASCII video with its own code scrolling on top.")
    p.add_argument("video", nargs="?", default=str(HERE / "video.mp4"))
    p.add_argument("-o", "--output", help="save to this .mp4 instead of opening a window")
    a = p.parse_args()
    if not Path(a.video).is_file():
        sys.exit(f"Video not found: {a.video}")
    if a.output and Path(a.output).resolve() == Path(a.video).resolve():
        sys.exit("Output and input are the same file")
    video = cv2.VideoCapture(a.video)
    if not video.isOpened():
        sys.exit(f"Cannot open video: {a.video}")
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    if a.output:
        save(video, fps, a.video, a.output)
    else:
        play(video, fps)


if __name__ == "__main__":
    main()
