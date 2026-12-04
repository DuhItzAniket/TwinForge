"""The TwinForge logo, drawn procedurally (PIL, supersampled).

The mark is a pointy-top hexagon (the robot body, and the platform's "cell")
in navy #232F3A with a gold #D4A64A rim.  Inside it sits a geometric **TF
ligature**: one shared stem, a top bar that is both the T's arms and the F's
top stroke, and the F's middle bar.  A faint inner hexagon echoes the outer
one (the *twin*), and a four-point spark at the lower right is the *forge*.

Small sizes (<= 48 px) use a simplified variant: no echo or spark, heavier
rim and strokes, so the mark stays crisp at 16 px in the taskbar.

    python -m hexapod_twin.app.logo            # writes the brand assets:
        hexapod_twin/app/assets/logo.png         1024 px mark (transparent)
        hexapod_twin/app/assets/icon.png         256 px window icon
        hexapod_twin/app/assets/TwinForge.ico    16-256 px multi-size icon
        packaging/TwinForge.ico                  same .ico, used by the packager

    python -m hexapod_twin.app.logo --preview OUT.png   # size preview sheet
"""
from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter

NAVY = (0x23, 0x2F, 0x3A)
NAVY_TOP = (0x2E, 0x3D, 0x4B)
NAVY_BOTTOM = (0x16, 0x1E, 0x27)
GOLD = (0xD4, 0xA6, 0x4A)
GOLD_HI = (0xF2, 0xCF, 0x82)
GOLD_DARK = (0xA8, 0x7A, 0x2C)
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)

Color = Tuple[int, int, int]


def _hex_pts(cx: float, cy: float, r: float, rot: float = 90.0):
    return [(cx + r * math.cos(math.radians(rot + 60 * i)), cy - r * math.sin(math.radians(rot + 60 * i)))
            for i in range(6)]


def _vgrad(size: int, top: Sequence[int], bottom: Sequence[int]) -> Image.Image:
    g = Image.new("RGBA", (1, 256))
    for y in range(256):
        t = y / 255
        g.putpixel((0, y), tuple(int(round(top[i] + (bottom[i] - top[i]) * t)) for i in range(3)) + (255,))
    return g.resize((size, size), Image.BILINEAR)


def _mask_poly(size: int, pts) -> Image.Image:
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return m


def _tf_glyph(N: int, u: float, small: bool):
    """Rectangles of the TF ligature in pixel coordinates (design grid 1000 x 1000)."""
    st = 104 if small else 92                      # stroke thickness
    top_y, bot_y = 292, 712
    stem_x = 452
    left_x, right_x = 286, 714
    mid_y = 478 if not small else 486
    mid_r = 664
    R = lambda x0, y0, x1, y1: (x0 * u, y0 * u, x1 * u, y1 * u)  # noqa: E731
    return [R(left_x, top_y, right_x, top_y + st),            # T arms + F top
            R(stem_x, top_y, stem_x + st, bot_y),              # shared stem
            R(stem_x, mid_y, mid_r, mid_y + st * 0.94)]        # F middle bar


def _spark(cx: float, cy: float, r: float):
    """Four-point spark (concave star)."""
    pts = []
    for i in range(8):
        a = math.radians(90 + 45 * i)
        rr = r if i % 2 == 0 else r * 0.26
        pts.append((cx + rr * math.cos(a), cy - rr * math.sin(a)))
    return pts


def render_mark(size: int, *, small: bool | None = None, gold: Color = GOLD, navy: Color | None = None,
                flat: bool = False, ss: int = 4) -> Image.Image:
    """The hexagon TF mark as an RGBA image of ``size`` x ``size`` (transparent outside the hexagon).

    ``flat=True`` draws a single-colour body (``navy``) and glyph/rim (``gold``) without
    gradients or glow: used for monochrome placements (e.g. the controller centre button).
    """
    if small is None:
        small = size <= 48
    detail = size > 64 and not small          # echo + spark only where they stay readable
    N = max(64, size * ss)
    u = N / 1000.0
    c = N / 2
    R_out = 492 * u
    rim = (64 if small else 40) * u
    out = Image.new("RGBA", (N, N), (0, 0, 0, 0))

    # rim (gold hexagon) and body (navy hexagon inset by the rim width)
    rim_pts = _hex_pts(c, c, R_out)
    body_pts = _hex_pts(c, c, R_out - rim / math.cos(math.radians(30)))
    if flat:
        ImageDraw.Draw(out).polygon(rim_pts, fill=tuple(gold) + (255,))
        ImageDraw.Draw(out).polygon(body_pts, fill=tuple(navy or NAVY) + (255,))
    else:
        rim_img = _vgrad(N, GOLD_HI, GOLD_DARK)
        out.paste(rim_img, (0, 0), _mask_poly(N, rim_pts))
        top = NAVY_TOP if navy is None else tuple(min(255, int(v * 1.25)) for v in navy)
        bot = NAVY_BOTTOM if navy is None else tuple(int(v * 0.65) for v in navy)
        body = _vgrad(N, top, bot)
        out.paste(body, (0, 0), _mask_poly(N, body_pts))
        # soft top-left sheen inside the body
        sheen = Image.new("L", (N, N), 0)
        sd = ImageDraw.Draw(sheen)
        sd.ellipse((c - 520 * u, c - 760 * u, c + 300 * u, c - 40 * u), fill=34)
        sheen = sheen.filter(ImageFilter.GaussianBlur(60 * u))
        body_mask = _mask_poly(N, body_pts)
        sheen = Image.composite(sheen, Image.new("L", (N, N), 0), body_mask)
        out.paste(Image.new("RGBA", (N, N), (255, 255, 255, 255)), (0, 0), sheen)
        # thin inner highlight on the rim's inner edge
        ImageDraw.Draw(out).line(body_pts + [body_pts[0]], fill=(255, 232, 170, 90), width=max(1, int(5 * u)))

    d = ImageDraw.Draw(out)
    if detail and not flat:
        # the twin: an inner echo hexagon
        echo = _hex_pts(c, c, 372 * u)
        d.line(echo + [echo[0]], fill=tuple(gold) + (54,), width=max(1, int(9 * u)), joint="curve")

    # TF ligature with a gold gradient and a soft drop shadow
    rects = _tf_glyph(N, u, small)
    gmask = Image.new("L", (N, N), 0)
    gd = ImageDraw.Draw(gmask)
    rad = int(10 * u)
    for r in rects:
        gd.rounded_rectangle(r, radius=rad, fill=255)
    if not flat:
        sh = gmask.filter(ImageFilter.GaussianBlur(18 * u))
        shadow = Image.new("RGBA", (N, N), (6, 10, 14, 255))
        sh_off = Image.new("L", (N, N), 0)
        sh_off.paste(sh, (int(6 * u), int(16 * u)))
        sh_off = sh_off.point(lambda v: int(v * 0.55))
        out.paste(shadow, (0, 0), Image.composite(sh_off, Image.new("L", (N, N), 0), _mask_poly(N, body_pts)))
        out.paste(_vgrad(N, GOLD_HI, GOLD_DARK), (0, 0), gmask)
    else:
        out.paste(Image.new("RGBA", (N, N), tuple(gold) + (255,)), (0, 0), gmask)

    # the forge spark
    if detail:
        sx, sy, sr = c + 196 * u, c + 236 * u, 92 * u
        if not flat:
            glow = Image.new("L", (N, N), 0)
            ImageDraw.Draw(glow).ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=120)
            glow = glow.filter(ImageFilter.GaussianBlur(34 * u))
            out.paste(Image.new("RGBA", (N, N), GOLD_HI + (255,)), (0, 0), glow)
        d = ImageDraw.Draw(out)
        d.polygon(_spark(sx, sy, sr), fill=(255, 240, 200, 255) if not flat else tuple(gold) + (255,))
        d.polygon(_spark(sx + 70 * u, sy - 112 * u, sr * 0.42), fill=tuple(GOLD_HI if not flat else gold) + (230,))

    img = out.resize((size, size), Image.LANCZOS)
    if small and size <= 32:
        img = img.filter(ImageFilter.UnsharpMask(radius=0.6, percent=60, threshold=0))
    return img


@lru_cache(maxsize=48)
def mark_rgba_bytes(size: int, gold: Color = GOLD, navy: Color | None = None, flat: bool = False):
    """Cached raw RGBA bytes of :func:`render_mark` (for ``pygame.image.frombuffer``)."""
    im = render_mark(int(size), gold=tuple(gold), navy=tuple(navy) if navy else None, flat=flat)
    return im.size, im.tobytes()


def write_ico(path: Path, sizes=ICO_SIZES) -> Path:
    frames = [render_mark(s) for s in sizes]
    big = frames[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    # Pillow picks each requested size from the largest image; append_images gives it the
    # hand-tuned small variants instead of plain downscales.
    big.save(path, format="ICO", sizes=[(s, s) for s in sizes], append_images=frames[:-1])
    return path


def preview_sheet(path: Path) -> Path:
    sizes = (256, 128, 64, 48, 32, 24, 16)
    W = sum(sizes) + 40 * (len(sizes) + 1)
    H = 256 + 120
    sheet = Image.new("RGBA", (W, H), (236, 239, 242, 255))
    dark = Image.new("RGBA", (W, H // 2), (24, 30, 38, 255))
    sheet.paste(dark, (0, H // 2))
    x = 40
    for s in sizes:
        im = render_mark(s)
        sheet.alpha_composite(im, (x, (H // 2 - s) // 2 if s < 160 else 10))
        if s <= 64:
            sheet.alpha_composite(im, (x, H // 2 + (H // 2 - s) // 2))
        x += s + 40
    sheet.convert("RGB").save(path)
    return path


def build_assets(root: Path | None = None) -> list:
    root = root or Path(__file__).resolve().parents[2]
    assets = root / "hexapod_twin" / "app" / "assets"
    out = []
    render_mark(1024).save(assets / "logo.png")
    out.append(assets / "logo.png")
    render_mark(256).save(assets / "icon.png")
    out.append(assets / "icon.png")
    out.append(write_ico(assets / "TwinForge.ico"))
    pk = root / "packaging"
    if pk.is_dir():
        out.append(write_ico(pk / "TwinForge.ico"))
    return out


if __name__ == "__main__":
    if "--preview" in sys.argv:
        print(preview_sheet(Path(sys.argv[sys.argv.index("--preview") + 1])))
    else:
        for p in build_assets():
            print(p)
