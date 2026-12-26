"""Tiny standard-library raster plotter used by run_demo.py.

Draws lines, markers and 5x7 bitmap text on an RGB canvas and writes a PNG
using only zlib and struct, so the demo has no third-party dependencies.
The output bytes are deterministic.
"""
import math
import struct
import zlib

BLACK = (0, 0, 0)
GRAY = (115, 115, 115)
LIGHT = (226, 226, 226)
WHITE = (255, 255, 255)

DASHES = {"-": None, "--": (10, 6), ":": (2, 5)}

# 5x7 bitmap font, one 5-bit row per entry (bit 4 = leftmost column).
_FONT = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "A": (0x0E, 0x11, 0x11, 0x11, 0x1F, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "a": (0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F),
    "b": (0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E),
    "c": (0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E),
    "d": (0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F),
    "e": (0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E),
    "f": (0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08),
    "g": (0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "h": (0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11),
    "i": (0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E),
    "j": (0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C),
    "k": (0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12),
    "l": (0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "m": (0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11),
    "n": (0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11),
    "o": (0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E),
    "p": (0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10),
    "q": (0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01),
    "r": (0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10),
    "s": (0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E),
    "t": (0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06),
    "u": (0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D),
    "v": (0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "w": (0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A),
    "x": (0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11),
    "y": (0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "z": (0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C),
    ",": (0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    "/": (0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00),
    ":": (0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00),
    "^": (0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
}


def _inside(kind, ix, iy, r):
    """Whether pixel offset (ix, iy) lies inside a marker of radius r."""
    if r <= 0:
        return False
    if kind == "o":
        return ix * ix + iy * iy <= r * r + 0.5 * r
    if kind == "s":
        return abs(ix) <= 0.85 * r and abs(iy) <= 0.85 * r
    if kind in ("^", "v"):
        if kind == "v":
            iy = -iy
        if iy < -r or iy > 0.7 * r:
            return False
        return abs(ix) <= (iy + r) / 1.7 * 1.15
    return False


class Canvas:
    """RGB raster canvas with simple drawing primitives."""

    def __init__(self, w, h, bg=WHITE):
        self.w, self.h = w, h
        self.buf = bytearray(bytes(bg) * (w * h))

    def rect(self, x0, y0, x1, y1, c):
        """Filled rectangle, inclusive pixel bounds."""
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(self.w - 1, int(x1)), min(self.h - 1, int(y1))
        if x1 < x0 or y1 < y0:
            return
        row = bytes(c) * (x1 - x0 + 1)
        n = len(row)
        for y in range(y0, y1 + 1):
            i = 3 * (y * self.w + x0)
            self.buf[i:i + n] = row

    def polyline(self, pts, c, width=2, dash=None):
        """Connected line segments with optional (on, off) dash pattern."""
        offset = 0.0
        half = (width - 1) / 2.0
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            dx, dy = xb - xa, yb - ya
            length = math.hypot(dx, dy)
            n = max(1, int(math.ceil(length * 2)))
            for i in range(n + 1):
                t = i / n
                if dash and (offset + t * length) % (dash[0] + dash[1]) >= dash[0]:
                    continue
                xi = int(round(xa + t * dx - half))
                yi = int(round(ya + t * dy - half))
                self.rect(xi, yi, xi + width - 1, yi + width - 1, c)
            offset += length

    def marker(self, cx, cy, kind, r, edge, face):
        """Marker of the given kind ('o', 's', '^', 'v') centered at (cx, cy)."""
        big = int(math.ceil(r * 1.3)) + 1
        for iy in range(-big, big + 1):
            for ix in range(-big, big + 1):
                if _inside(kind, ix, iy, r):
                    col = face if _inside(kind, ix, iy, r - 1.6) else edge
                    self.rect(cx + ix, cy + iy, cx + ix, cy + iy, col)

    def text(self, x, y, s, color=BLACK, scale=2, anchor="left", vertical=False):
        """5x7 bitmap text. (x, y) is the top-left corner for left anchoring.

        vertical=True draws the text rotated 90 degrees counter-clockwise,
        reading bottom to top, with x as its left edge and y as its anchor.
        """
        adv = 6 * scale
        width = len(s) * adv - scale
        shift = {"left": 0, "center": width // 2, "right": width}[anchor]
        for i, ch in enumerate(s):
            rows = _FONT.get(ch)
            if rows is None:
                continue
            for r, bits in enumerate(rows):
                for col in range(5):
                    if not bits & (16 >> col):
                        continue
                    along = i * adv + col * scale - shift
                    across = r * scale
                    if vertical:
                        self.rect(x + across, y - along - scale + 1,
                                  x + across + scale - 1, y - along, color)
                    else:
                        self.rect(x + along, y + across,
                                  x + along + scale - 1, y + across + scale - 1,
                                  color)

    def save_png(self, path):
        """Write the canvas as an 8-bit RGB PNG."""
        stride = 3 * self.w
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            raw += self.buf[y * stride:(y + 1) * stride]

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h,
                                            8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as fh:
            fh.write(png)


class Axes:
    """Plot area mapping data coordinates (optionally log10) to pixels."""

    def __init__(self, canvas, box, xlim, ylim, xlog=False, ylog=False):
        self.c = canvas
        self.x0, self.y0, self.x1, self.y1 = box
        self.xlog, self.ylog = xlog, ylog
        self.xl = tuple(self._f(v, xlog) for v in xlim)
        self.yl = tuple(self._f(v, ylog) for v in ylim)

    @staticmethod
    def _f(v, log):
        return math.log10(v) if log else v

    def tx(self, x):
        lo, hi = self.xl
        return self.x0 + (self._f(x, self.xlog) - lo) / (hi - lo) * (self.x1 - self.x0)

    def ty(self, y):
        lo, hi = self.yl
        return self.y1 - (self._f(y, self.ylog) - lo) / (hi - lo) * (self.y1 - self.y0)

    def grid_and_ticks(self, xticks, xlabels, yticks, ylabels, scale=2):
        c = self.c
        for v, lab in zip(xticks, xlabels):
            x = int(round(self.tx(v)))
            c.rect(x, self.y0, x, self.y1, LIGHT)
            c.rect(x, self.y1, x, self.y1 + 5, BLACK)
            c.text(x, self.y1 + 10, lab, BLACK, scale, "center")
        for v, lab in zip(yticks, ylabels):
            y = int(round(self.ty(v)))
            c.rect(self.x0, y, self.x1, y, LIGHT)
            c.rect(self.x0 - 5, y, self.x0, y, BLACK)
            c.text(self.x0 - 10, y - (7 * scale) // 2, lab, BLACK, scale, "right")

    def frame(self):
        c = self.c
        c.rect(self.x0, self.y0, self.x1, self.y0, BLACK)
        c.rect(self.x0, self.y1, self.x1, self.y1, BLACK)
        c.rect(self.x0, self.y0, self.x0, self.y1, BLACK)
        c.rect(self.x1, self.y0, self.x1, self.y1, BLACK)

    def labels(self, xlabel, ylabel, scale=2):
        self.c.text((self.x0 + self.x1) // 2, self.y1 + 40, xlabel, BLACK,
                    scale, "center")
        self.c.text(self.x0 - 112, (self.y0 + self.y1) // 2, ylabel, BLACK,
                    scale, "center", vertical=True)

    def plot(self, xs, ys, color, ls="-", marker=None, face=None, width=2,
             msize=5):
        pts = [(self.tx(x), self.ty(y)) for x, y in zip(xs, ys)]
        if ls and len(pts) > 1:
            self.c.polyline(pts, color, width, DASHES[ls])
        if marker:
            for px, py in pts:
                self.c.marker(int(round(px)), int(round(py)), marker, msize,
                              color, face or color)


def legend(canvas, x, y, entries, scale=2, row=26):
    """Entries are (label, color, linestyle, marker, face)."""
    for i, (label, color, ls, marker, face) in enumerate(entries):
        yy = y + i * row
        if ls:
            canvas.polyline([(x, yy), (x + 44, yy)], color, 2, DASHES[ls])
        if marker:
            canvas.marker(x + 22, yy, marker, 5, color, face or color)
        canvas.text(x + 56, yy - (7 * scale) // 2, label, BLACK, scale)


def log_ticks(lo, hi):
    """Ticks at 1, 2, 5 times powers of ten inside [lo, hi]."""
    out = []
    for d in range(int(math.floor(math.log10(lo))), int(math.ceil(math.log10(hi))) + 1):
        for m in (1, 2, 5):
            v = m * 10.0 ** d
            if lo <= v <= hi:
                out.append(v)
    return out, ["%g" % v for v in out]


def nice_ticks(lo, hi, n=5):
    """Evenly spaced round-number ticks inside [lo, hi]."""
    raw = (hi - lo) / n
    mag = 10.0 ** math.floor(math.log10(raw))
    step = 10 * mag
    for m in (1, 2, 5, 10):
        if m * mag >= raw:
            step = m * mag
            break
    k = int(math.ceil(lo / step - 1e-9))
    ticks = []
    while k * step <= hi + 1e-12:
        t = k * step
        ticks.append(0.0 if abs(t) < step * 1e-6 else t)
        k += 1
    dec = max(0, -int(math.floor(math.log10(step) + 1e-9)))
    return ticks, ["%.*f" % (dec, t) for t in ticks]
