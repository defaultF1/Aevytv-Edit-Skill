"""Shared drawing toolkit for /effects.

Every effect is a function  fx(c, e)  called once per frame while the effect is active.
  c  = the frame (Ctx): c.img float32 RGB 0..1 (H, W, 3) that the effect draws into, c.m person mask 0..1 (H, W),
       c.fx / c.fy face centre in pixels, c.fw face width in pixels, c.t video time, c.lt seconds since the effect
       started, c.W, c.H, c.fps, c.stills (list of PIL images sampled from the clip).
  e  = the effect instance: e.start, e.end, e.d (duration), e.o (options), e.cache (dict kept between frames),
       plus helpers e.s(key, default) for text, e.f(key, default) for numbers, e.list(key, default) for 'a|b|c'.

Layers: draw with mode='front' (over everything), 'back' (hidden wherever the person is, so it sits behind them)
or 'guard' (over the person except their face).
"""
import difflib
import glob
import math
import os
import sys
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FONT_DIR = os.path.join(ROOT, 'fonts')
FONTS = {
    'anton': ('Anton-Regular.ttf', None),
    'black': ('ArchivoBlack-Regular.ttf', None),
    'inter': ('Inter-Variable.ttf', 'Regular'),
    'inter-medium': ('Inter-Variable.ttf', 'Medium'),
    'inter-semi': ('Inter-Variable.ttf', 'SemiBold'),
    'inter-bold': ('Inter-Variable.ttf', 'Bold'),
    'inter-black': ('Inter-Variable.ttf', 'Black'),
    'serif': ('InstrumentSerif-Regular.ttf', None),
    'serif-italic': ('InstrumentSerif-Italic.ttf', None),
    'playfair': ('PlayfairDisplay-Variable.ttf', 'Bold'),
    'playfair-black': ('PlayfairDisplay-Variable.ttf', 'Black'),
    'marker': ('PermanentMarker-Regular.ttf', None),
    'mono': ('SpaceMono-Regular.ttf', None),
    'mono-bold': ('SpaceMono-Bold.ttf', None),
    'dot': ('DotGothic16-Regular.ttf', None),
}

EFFECTS = {}
ALIASES = {}


def effect(name, desc, options=None, aliases=()):
    """Register an effect. options: {name: 'what it does (default)'} for the docs."""
    def deco(fn):
        EFFECTS[name] = {'fn': fn, 'desc': desc, 'options': options or {}}
        for a in aliases:
            ALIASES[a] = name
        return fn
    return deco


def resolve(name):
    """Effect code for whatever the user typed: '/Glass Widgets', 'glass_widgets' and aliases all work."""
    raw = '' if name is None else str(name)
    name = raw.strip().lower().lstrip('/').strip()
    for cand in (name, '-'.join(name.replace('_', ' ').replace('-', ' ').split())):
        if cand in EFFECTS:
            return cand
        if cand in ALIASES:
            return ALIASES[cand]
    squash = lambda x: ''.join(ch for ch in x if ch.isalnum())  # noqa: E731
    known = sorted(set(EFFECTS) | set(ALIASES))
    for k in known:
        if name and squash(k) == squash(name):
            return k if k in EFFECTS else ALIASES[k]
    near = [k if k in EFFECTS else ALIASES[k] for k in difflib.get_close_matches(name, known, n=4, cutoff=0.55)]
    near = list(dict.fromkeys(near))[:3]
    hint = f' Did you mean: {", ".join(near)}?' if near else ''
    raise SystemExit(f'Unknown effect "{raw.strip()}".{hint} Run  effects.py --list  to see all of them.')


def _num(v, default):
    """v as a finite float, else default (so 'abc', None, nan and inf never reach an effect)."""
    try:
        x = float(v.strip() if isinstance(v, str) else v)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


class Fx:
    def __init__(self, d):
        self.name = resolve(d.get('fx'))
        self.start = _num(d.get('start', 0), 0.0)
        self.end = _num(d.get('end', 1e9), 1e9)
        self.d = max(0.05, self.end - self.start)
        self.o = {k: v for k, v in d.items() if k not in ('fx', 'start', 'end')}
        self.cache = {}

    def s(self, key, default=''):
        v = self.o.get(key, default)
        if v is None:
            return default
        if isinstance(v, (list, tuple)):
            return '|'.join(str(x) for x in v if x is not None)
        if isinstance(v, float) and v.is_integer():
            return str(int(v))          # "text": 2025.0 should read 2025
        return _clean_text(str(v))

    def f(self, key, default=0.0):
        v = self.o.get(key, default)
        if isinstance(v, bool):
            return 1.0 if v else 0.0
        if isinstance(v, str) and v.strip().lower() in ('true', 'yes', 'on'):
            return 1.0
        return _num(v, _num(default, 0.0))

    def list(self, key, default=''):
        v = self.o.get(key, default)
        if isinstance(v, (list, tuple)):
            return [_clean_text(str(x)).strip() for x in v if x is not None and str(x).strip()]
        if v is None or v == '' or v is False:
            return []
        return [x.strip() for x in _clean_text(str(v)).split('|') if x.strip()]

    def has(self, key):
        return key in self.o and self.o[key] not in (None, '')


class Ctx:
    pass


def _clean_text(s):
    """Text as it can be drawn on one line: no control characters, tabs or line breaks."""
    if s.isprintable():
        return s
    return ''.join(ch if ch.isprintable() else (' ' if ch in '\t\n\r\x0b\x0c' else '')
                   for ch in s.replace('\r\n', ' '))


# ---------- maths ----------
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_in(x):
    x = clamp(x)
    return x ** 3


def ease_in_out(x):
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_back(x, s=1.7):
    x = clamp(x)
    return 1 + (s + 1) * (x - 1) ** 3 + s * (x - 1) ** 2


def lerp(a, b, t):
    return a + (b - a) * t


_NAMED = {'red': 'e0312f', 'coral': 'ff7a5c', 'pink': 'ff5fa2', 'blue': '3d8bff', 'green': '34c759',
          'yellow': 'ffd60a', 'purple': 'a46bff', 'white': 'ffffff', 'black': '000000', 'orange': 'ff8a1f',
          'teal': '2ec4b6', 'gold': 'f5c542', 'grey': '8e8e93', 'gray': '8e8e93', 'cyan': '32ade6',
          'magenta': 'ff2d95', 'lime': 'a3e635', 'navy': '1e3a8a', 'brown': 'a2845e', 'cream': 'fcf9f0',
          'violet': 'a46bff', 'amber': 'ffa826', 'mint': '63e6be', 'sky': '5ac8fa', 'silver': 'c7c7cc'}


def rgb(value, default=(255, 255, 255)):
    """Colour option -> (r, g, b). Takes names, #rgb / #rrggbb, 'rgb(1, 2, 3)', '1,2,3' or a list; anything it cannot
    read gives the default."""
    default = tuple(int(x) for x in default)[:3]
    if value is None or value == '' or isinstance(value, (bool, int, float, dict)):
        return default
    if isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        s = str(value).strip().lower()
        s = _NAMED.get(s.replace(' ', '').replace('-', ''), s)
        if s.startswith('rgb'):
            s = s[s.find('(') + 1:].rstrip(') ')
        if ',' in s or (' ' in s and not s.startswith('#')):
            parts = [x for x in s.replace(',', ' ').split() if x]
        else:
            s = s.lstrip('#')
            if s.startswith('0x'):
                s = s[2:]
            if len(s) in (3, 4):
                s = ''.join(ch * 2 for ch in s)
            if len(s) not in (6, 8):
                return default
            try:
                return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))
            except ValueError:
                return default
    if len(parts) < 3:
        return default
    out = []
    for x in parts[:3]:
        v = _num(x, None)
        if v is None:
            return default
        out.append(v)
    if all(0 <= v <= 1 for v in out) and any(isinstance(x, float) and 0 < x < 1 for x in parts[:3]):
        out = [v * 255 for v in out]            # 0..1 floats
    return tuple(int(min(255, max(0, round(v)))) for v in out)


# ---------- fonts and text ----------
@lru_cache(maxsize=256)
def font(name, size):
    file, var = FONTS.get(name, FONTS['inter'])
    path = os.path.join(FONT_DIR, file)
    size = max(6, int(size))
    try:
        f = ImageFont.truetype(path, size)
        if var:
            try:
                f.set_variation_by_name(var)
            except Exception:
                pass
        return f
    except OSError:
        return ImageFont.load_default(size)


# The bundled fonts cover Latin text (Inter also Greek and Cyrillic). Anything else (emoji, Japanese, Hindi, Arabic...)
# is drawn with a font from the user's system so it never shows as empty boxes.
_SYSTEM_FONTS = {
    'win32': ['seguiemj.ttf', 'YuGothB.ttc', 'meiryob.ttc', 'msyhbd.ttc', 'malgunbd.ttf', 'NirmalaB.ttf',
              'Nirmala.ttc', 'segoeuib.ttf', 'seguisym.ttf', 'msgothic.ttc', 'msyh.ttc', 'malgun.ttf',
              'simsun.ttc', 'arialbd.ttf', 'tahomabd.ttf', 'arial.ttf'],
    'darwin': ['Apple Color Emoji.ttc', 'Hiragino Sans GB.ttc', '\u30d2\u30e9\u30ae\u30ce\u89d2\u30b4\u30b7\u30c3\u30af W6.ttc', 'PingFang.ttc',
               'AppleSDGothicNeo.ttc', 'Kohinoor.ttc', 'KohinoorDevanagari.ttc', 'Arial Unicode.ttf',
               'Supplemental/Arial Unicode.ttf', 'Supplemental/Arial Bold.ttf', 'Apple Symbols.ttf'],
    'linux': ['NotoColorEmoji.ttf', 'NotoSansCJK-Bold.ttc', 'NotoSansCJK-Regular.ttc', 'NotoSansCJKjp-Bold.otf',
              'NotoSansDevanagari-Bold.ttf', 'NotoSans-Bold.ttf', 'DejaVuSans-Bold.ttf', 'FreeSansBold.ttf',
              'DejaVuSans.ttf', 'unifont.ttf'],
}
_EMOJI_FILES = ('seguiemj.ttf', 'apple color emoji.ttc', 'notocoloremoji.ttf')
_BITMAP_SIZES = (160, 137, 136, 128, 109, 96, 64, 48, 40, 32, 20)        # strike sizes of bitmap emoji fonts
_SKIP = '\u200d\ufe0f\ufe0e\u200b\u200c\u2060\ufeff'                 # joiners / selectors: nothing to draw


@lru_cache(maxsize=1)
def _system_font_paths():
    plat = 'win32' if sys.platform.startswith('win') else 'darwin' if sys.platform == 'darwin' else 'linux'
    if plat == 'win32':
        dirs = [os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts'),
                os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft', 'Windows', 'Fonts')]
    elif plat == 'darwin':
        dirs = ['/System/Library/Fonts', '/Library/Fonts', os.path.expanduser('~/Library/Fonts')]
    else:
        dirs = ['/usr/share/fonts', '/usr/local/share/fonts', os.path.expanduser('~/.fonts'),
                os.path.expanduser('~/.local/share/fonts')]
    out = [os.path.join(FONT_DIR, 'Inter-Variable.ttf')]
    for name in _SYSTEM_FONTS[plat]:
        for d in dirs:
            hit = os.path.join(d, name)
            if not os.path.exists(hit) and plat == 'linux' and os.path.isdir(d):
                found = glob.glob(os.path.join(d, '**', name), recursive=True)
                hit = found[0] if found else hit
            if os.path.exists(hit):
                out.append(hit)
                break
    return tuple(out)


@lru_cache(maxsize=128)
def _fallback_font(path, size, bold=True):
    """A system font at (about) this size, or None if it cannot be loaded."""
    sizes = [size]
    if os.path.basename(path).lower() in _EMOJI_FILES[1:]:
        sizes = sorted(_BITMAP_SIZES, key=lambda b: abs(b - size))       # bitmap emoji only load at fixed sizes
    for sz in sizes:
        try:
            f = ImageFont.truetype(path, max(6, int(sz)))
        except Exception:
            continue
        if path.endswith('Inter-Variable.ttf'):
            try:
                f.set_variation_by_name('Bold' if bold else 'Regular')
            except Exception:
                pass
        return f
    return None


@lru_cache(maxsize=4096)
def _covers(path, var, ch):
    """True if the font file has a glyph for ch (a missing one draws the same 'not defined' box as any other)."""
    try:
        f = ImageFont.truetype(path, 20) if os.path.basename(path).lower() not in _EMOJI_FILES[1:] \
            else _fallback_font(path, 20)
        if f is None:
            return False
        a, b = f.getmask(ch), f.getmask('\U0010fffd')
        if a.size != b.size or bytes(a) != bytes(b):
            return True
        c = f.getmask('\U000e0fff')         # two different missing characters look alike; a real glyph does not
        return a.size != c.size or bytes(a) != bytes(c) or f.getlength(ch) != f.getlength('\U0010fffd')
    except Exception:
        return False


def _runs(text, fname, size):
    """Split text into (string, font, is_emoji) runs so every character is drawn with a font that has it.
    Returns None when the chosen font covers everything (the normal case)."""
    if text.isascii():
        return None
    file, var = FONTS.get(fname, FONTS['inter'])
    main = os.path.join(FONT_DIR, file)
    picks, plain = [], True
    for ch in text:
        if ch in _SKIP:
            plain = False
            continue
        if ch.isspace() or _covers(main, var, ch):
            picks.append((ch, None))
            continue
        plain = False
        hit = next((p for p in _system_font_paths() if _covers(p, None, ch)), None)
        picks.append((ch, hit))
    if plain:
        return None
    f0 = font(fname, size)
    bold = fname not in ('inter', 'serif', 'serif-italic', 'mono', 'dot')
    runs = []
    for ch, path in picks:
        fo = f0 if path is None else (_fallback_font(path, size, bold) or f0)
        emoji = path is not None and os.path.basename(path).lower() in _EMOJI_FILES
        if runs and runs[-1][1] is fo:
            runs[-1][0] += ch
        else:
            runs.append([ch, fo, emoji, path])
    out = []
    for txt, fo, emoji, path in runs:
        scale = 1.0
        if emoji and abs(fo.size - size) > 2:           # a bitmap emoji font at a fixed size: scale when drawing
            scale = size / fo.size
        out.append((txt, fo, emoji, scale))
    return out


def text_width(text, fname, size, tracking=0.0):
    """Width of one line of text in pixels (the measure text_image and fit_text use)."""
    text = str(text)
    runs = _runs(text, fname, size)
    if runs is None:
        f = font(fname, size)
        if tracking:
            return sum(f.getlength(ch) for ch in text) + tracking * size * max(0, len(text) - 1)
        return f.getlength(text)
    n = sum(len(r[0]) for r in runs)
    return sum((sum(fo.getlength(ch) for ch in txt) if tracking else fo.getlength(txt)) * sc
               for txt, fo, _, sc in runs) + tracking * size * max(0, n - 1)


def _mixed_text_image(runs, fname, size, fill, alpha, stroke, stroke_fill, shadow, shadow_alpha, tracking):
    """text_image for text that needs more than one font (emoji, non-Latin scripts)."""
    f = font(fname, size)
    pad = int(stroke + shadow * 2 + size * 0.08) + 2
    asc, desc = f.getmetrics()
    extra = int(size * 0.25)                        # other scripts can stand taller or hang lower than Latin
    pieces, x = [], 0.0
    for txt, fo, emoji, sc in runs:
        for part in (txt if tracking else [txt]):
            w = fo.getlength(part) * sc
            pieces.append((part, fo, emoji, sc, x, w))
            x += w + (tracking * size if tracking else 0)
    total = x - (tracking * size if tracking and pieces else 0)
    w, h = int(total + pad * 2 + 2), int(asc + desc + pad * 2 + extra * 2)
    base = pad + extra + asc

    def draw(colour, a, sw, colour_emoji):
        layer = Image.new('RGBA', (max(1, w), max(1, h)), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for part, fo, emoji, sc, px, pw in pieces:
            if emoji and (colour_emoji or sc != 1.0):
                fa, fd = fo.getmetrics()
                tile = Image.new('RGBA', (max(1, int(fo.getlength(part) + 4)), max(1, fa + fd + 4)), (0, 0, 0, 0))
                try:
                    ImageDraw.Draw(tile).text((2, 2 + fa), part, font=fo, anchor='ls', embedded_color=True,
                                              fill=(255, 255, 255, 255))
                except Exception:
                    ImageDraw.Draw(tile).text((2, 2 + fa), part, font=fo, anchor='ls', fill=(255, 255, 255, 255))
                if sc != 1.0:
                    tile = tile.resize((max(1, int(tile.width * sc)), max(1, int(tile.height * sc))), Image.LANCZOS)
                    fa = fa * sc
                if not colour_emoji:                # shadow / stroke pass: the emoji's shape in one colour
                    flat = Image.new('RGBA', tile.size, tuple(colour) + (0,))
                    flat.putalpha(tile.split()[3].point(lambda v: v * a // 255))
                    tile = flat
                elif a < 255:
                    tile.putalpha(tile.split()[3].point(lambda v: v * a // 255))
                layer.alpha_composite(tile, (int(pad + px - 2 * sc), int(base - fa - 2 * sc)))
            else:
                d.text((pad + px, base), part, font=fo, anchor='ls', fill=tuple(colour) + (a,), stroke_width=sw,
                       stroke_fill=tuple(stroke_fill) + (a,))
        return layer

    im = Image.new('RGBA', (max(1, w), max(1, h)), (0, 0, 0, 0))
    if shadow:
        sh = draw((0, 0, 0), shadow_alpha, stroke, False)
        sh = sh.transform(sh.size, Image.AFFINE, (1, 0, 0, 0, 1, -shadow * 0.6))
        im = Image.alpha_composite(im, sh.filter(ImageFilter.GaussianBlur(shadow)))
    im = Image.alpha_composite(im, draw(tuple(fill), alpha, stroke, True))
    bbox = im.getbbox()
    return im.crop(bbox) if bbox else im


def draw_text(im, xy, text, fname, size, fill=(255, 255, 255, 255), anchor='la'):
    """ImageDraw.text((x, y), ...) on an RGBA image, but characters the font lacks (emoji, other scripts) are drawn
    with a system font instead of empty boxes. anchor: 'la' (left, top of line), 'lm' or 'mm'."""
    text = str(text)
    size = max(6, int(size))
    f = font(fname, size)
    runs = _runs(text, fname, size)
    if runs is None:
        ImageDraw.Draw(im).text(xy, text, font=f, fill=tuple(fill), anchor=anchor)
        return
    asc, desc = f.getmetrics()
    x, y = xy
    if anchor[0] == 'm':
        x -= sum(fo.getlength(txt) * sc for txt, fo, _, sc in runs) / 2
    base = y + (asc if anchor[1] == 'a' else (asc - desc) / 2)
    fill = tuple(fill) if len(fill) == 4 else tuple(fill) + (255,)
    d = ImageDraw.Draw(im)
    for txt, fo, emoji, sc in runs:
        w = fo.getlength(txt) * sc
        if emoji:
            fa, fd = fo.getmetrics()
            tile = Image.new('RGBA', (max(1, int(fo.getlength(txt) + 4)), max(1, fa + fd + 4)), (0, 0, 0, 0))
            try:
                ImageDraw.Draw(tile).text((2, 2 + fa), txt, font=fo, anchor='ls', embedded_color=True,
                                          fill=(255, 255, 255, 255))
            except Exception:
                ImageDraw.Draw(tile).text((2, 2 + fa), txt, font=fo, anchor='ls', fill=fill[:3] + (255,))
            if sc != 1.0:
                tile = tile.resize((max(1, int(tile.width * sc)), max(1, int(tile.height * sc))), Image.LANCZOS)
            if fill[3] < 255:
                tile.putalpha(tile.split()[3].point(lambda v: v * fill[3] // 255))
            tx, ty = int(round(x - 2 * sc)), int(round(base - (fa + 2) * sc))
            box = (max(0, -tx), max(0, -ty), min(tile.width, im.width - tx), min(tile.height, im.height - ty))
            if box[2] > box[0] and box[3] > box[1]:
                im.alpha_composite(tile.crop(box), (tx + box[0], ty + box[1]))
        else:
            d.text((x, base), txt, font=fo, anchor='ls', fill=fill)
        x += w


def text_image(text, fname, size, fill=(255, 255, 255), alpha=255, stroke=0, stroke_fill=(0, 0, 0),
               shadow=0, shadow_alpha=150, tracking=0.0):
    """Render text tightly into an RGBA image. tracking = extra letter spacing as a fraction of size."""
    text = str(text)
    fill, stroke_fill = tuple(fill)[:3], tuple(stroke_fill)[:3]
    alpha = int(min(255, max(0, alpha)))
    runs = _runs(text, fname, max(6, int(size)))
    if runs is not None:
        return _mixed_text_image(runs, fname, max(6, int(size)), fill, alpha, int(stroke), stroke_fill, shadow,
                                 int(min(255, max(0, shadow_alpha))), tracking)
    f = font(fname, size)
    pad = int(stroke + shadow * 2 + size * 0.08) + 2
    if tracking:
        widths = [f.getlength(ch) for ch in text]
        total = sum(widths) + tracking * size * max(0, len(text) - 1)
    else:
        total = f.getlength(text)
    asc, desc = f.getmetrics()
    w, h = int(total + pad * 2 + 2), int(asc + desc + pad * 2)
    im = Image.new('RGBA', (max(1, w), max(1, h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    def draw(dr, ox, oy, colour, a, sw=0):
        if tracking:
            x = pad + ox
            for ch, wch in zip(text, widths):
                dr.text((x, pad + oy), ch, font=f, fill=colour + (a,), stroke_width=sw, stroke_fill=stroke_fill + (a,))
                x += wch + tracking * size
        else:
            dr.text((pad + ox, pad + oy), text, font=f, fill=colour + (a,), stroke_width=sw,
                    stroke_fill=stroke_fill + (a,))
    if shadow:
        sh = Image.new('RGBA', im.size, (0, 0, 0, 0))
        draw(ImageDraw.Draw(sh), 0, shadow * 0.6, (0, 0, 0), shadow_alpha, stroke)
        im = Image.alpha_composite(im, sh.filter(ImageFilter.GaussianBlur(shadow)))
        d = ImageDraw.Draw(im)
    draw(d, 0, 0, tuple(fill), alpha, stroke)
    bbox = im.getbbox()
    return im.crop(bbox) if bbox else im


def fit_text(text, max_w, fname, max_size, min_size=10, **kw):
    text = str(text)
    size = int(max_size)
    track = kw.get('tracking', 0)
    while size > min_size:
        if text_width(text, fname, size) * (1 + track * 0.9) <= max_w:
            break
        size = int(size * 0.94)
    return text_image(text, fname, size, **kw)


def wrap(text, fname, size, max_w):
    words, lines, cur = str(text).split(), [], ''
    for w in words:
        test = (cur + ' ' + w).strip()
        if text_width(test, fname, size) <= max_w or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


# ---------- shapes ----------
def rounded(w, h, r, fill=(255, 255, 255, 255), outline=None, width=0):
    im = Image.new('RGBA', (max(1, int(w)), max(1, int(h))), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([0, 0, im.width - 1, im.height - 1], max(0, int(r)), fill=fill,
                                         outline=outline, width=int(width))
    return im


def shadowed(im, blur=18, dy=10, opacity=110):
    blur, dy = max(0, int(blur)), int(dy)
    pad = blur * 2 + abs(dy)
    out = Image.new('RGBA', (im.width + pad * 2, im.height + pad * 2), (0, 0, 0, 0))
    a = im.split()[3].point(lambda v: v * opacity // 255)
    sh = Image.new('RGBA', im.size, (0, 0, 0, 255))
    sh.putalpha(a)
    out.alpha_composite(sh, (pad, pad + dy))
    out = out.filter(ImageFilter.GaussianBlur(blur))
    out.alpha_composite(im, (pad, pad))
    return out


def to_np(im):
    return np.asarray(im, np.float32) / 255.0


def to_pil(arr):
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))


# ---------- compositing ----------
def comp(c, layer, x, y, alpha=1.0, mode='front'):
    """Alpha-composite an RGBA layer (PIL or float array) with its top-left corner at (x, y)."""
    if layer is None or not alpha > 0:          # also false for nan
        return
    L = to_np(layer) if isinstance(layer, Image.Image) else layer
    if L.ndim != 3 or L.shape[2] != 4 or not (math.isfinite(x) and math.isfinite(y)):
        return
    h, w = L.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(c.W, x + w), min(c.H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    L = L[y0 - y:y1 - y, x0 - x:x1 - x]
    a = L[..., 3:4] * alpha
    if mode == 'back':
        a = a * (1 - c.m[y0:y1, x0:x1, None])
    elif mode == 'guard':
        yy, xx = np.ogrid[y0:y1, x0:x1]
        fw = max(1.0, c.fw)
        e = ((xx - c.fx) / (fw * 0.62)) ** 2 + ((yy - c.fy) / (fw * 0.85)) ** 2
        face = np.clip((1.15 - e) / 0.3, 0, 1)[..., None]
        a = a * (1 - face * c.m[y0:y1, x0:x1, None])
    dst = c.img[y0:y1, x0:x1]
    dst[:] = dst * (1 - a) + L[..., :3] * a


def place(c, im, cx, cy, scale=1.0, rot=0.0, alpha=1.0, mode='front'):
    """Draw a PIL image centred on (cx, cy), scaled and rotated (degrees, counter-clockwise)."""
    if im is None or not scale > 0.01 or not alpha > 0 or not (math.isfinite(cx) and math.isfinite(cy)):
        return
    if abs(scale - 1) > 0.004:
        # never build a layer many times bigger than the frame (a runaway scale would eat all the memory)
        scale = min(scale, 4.0 * max(c.W, c.H) / max(1, im.width, im.height))
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BILINEAR)
    if abs(rot) > 0.05 and math.isfinite(rot):
        im = im.rotate(rot, Image.BICUBIC, expand=True)
    comp(c, im, cx - im.width / 2, cy - im.height / 2, alpha, mode)


def fill_back(c, rgb_img, alpha=1.0):
    """Replace the background (everything except the person) with rgb_img (float H x W x 3), keeping the person."""
    a = (1 - c.m[..., None]) * alpha
    c.img[:] = c.img * (1 - a) + rgb_img * a


# ---------- looks ----------
def grade(img, kind):
    """Return a colour-graded copy of a float RGB image."""
    g = img.copy()
    lum = (g[..., 0] * 0.299 + g[..., 1] * 0.587 + g[..., 2] * 0.114)[..., None]
    if kind in ('mono', 'bw'):
        g = np.repeat(lum, 3, 2)
    elif kind == 'noir':
        g = np.repeat(np.clip((lum - 0.5) * 1.5 + 0.48, 0, 1), 3, 2)
    elif kind == 'warm':
        g = np.clip(g * np.array([1.08, 1.0, 0.86]) + 0.02, 0, 1)
    elif kind == 'cool':
        g = np.clip(g * np.array([0.9, 1.0, 1.1]), 0, 1)
    elif kind == 'moody':
        g = np.clip((g - 0.5) * 1.15 + 0.45, 0, 1)
        g = g * 0.6 + lum * 0.4
        g = np.clip(g * np.array([0.95, 1.0, 1.06]) - 0.03, 0, 1)
    elif kind == 'film':
        g = np.clip(g * 0.92 + 0.05, 0, 1) * np.array([1.04, 1.0, 0.92])
    elif kind == 'red':
        g = np.clip(lum * np.array([1.25, 0.42, 0.38]) * 0.95 + np.array([0.05, 0.0, 0.0]), 0, 1)
    elif kind in ('vivid', 'pop'):
        g = np.clip(lum + (g - lum) * 1.45, 0, 1)
        g = np.clip((g - 0.5) * 1.1 + 0.5, 0, 1)
    return g.astype(np.float32)


def vignette(c, strength=0.5):
    key = ('vig', c.W, c.H)
    v = c.shared.get(key)
    if v is None:
        yy, xx = np.ogrid[0:c.H, 0:c.W]
        r = np.sqrt(((xx - c.W / 2) / (c.W * 0.62)) ** 2 + ((yy - c.H / 2) / (c.H * 0.62)) ** 2)
        v = np.clip(r - 0.35, 0, 1).astype(np.float32)[..., None]
        c.shared[key] = v
    c.img *= (1 - v * strength)


def camera(c, zoom, cx=None, cy=None):
    """Zoom the whole frame (and the mask and face) towards (cx, cy). Capped at 2x so it stays sharp."""
    zoom = min(float(zoom), 2.0)
    if not zoom > 1.002:                        # also false for nan
        return
    cx = c.fx if cx is None else cx
    cy = c.fy if cy is None else cy
    cw, ch = c.W / zoom, c.H / zoom
    x0 = clamp(cx - cw / 2, 0, c.W - cw)
    y0 = clamp(cy - ch / 2, 0, c.H - ch)
    M = np.float32([[zoom, 0, -x0 * zoom], [0, zoom, -y0 * zoom]])
    c.img = cv2.warpAffine(c.img, M, (c.W, c.H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    c.m = cv2.warpAffine(c.m, M, (c.W, c.H), flags=cv2.INTER_LINEAR)
    c.fx, c.fy, c.fw = (c.fx - x0) * zoom, (c.fy - y0) * zoom, c.fw * zoom


def shake(c, amount):
    if amount <= 0.2:
        return
    rng = np.random.default_rng(int(c.t * 1000) % 100000)
    M = np.float32([[1, 0, rng.uniform(-amount, amount)], [0, 1, rng.uniform(-amount, amount)]])
    c.img = cv2.warpAffine(c.img, M, (c.W, c.H), borderMode=cv2.BORDER_REFLECT)


# ---------- glass ----------
def glass(c, w, h, r, cx, cy, tint=(255, 255, 255), tint_a=0.16, blur=None, dark=0.0, border=0.55):
    """Frosted glass panel built from the blurred video behind it. Returns a PIL RGBA image of size w x h."""
    w, h = max(2, int(w)), max(2, int(h))
    r = max(0, int(r))
    blur = int(blur or max(8, c.W * 0.022))
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    pad = blur * 2
    sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
    sx1, sy1 = min(c.W, x0 + w + pad), min(c.H, y0 + h + pad)
    if sx1 - sx0 < 4 or sy1 - sy0 < 4:
        base = np.zeros((h, w, 3), np.float32) + 0.4
    else:
        crop = c.img[sy0:sy1, sx0:sx1]
        k = blur | 1
        crop = cv2.GaussianBlur(crop, (0, 0), k * 0.6)
        base = np.zeros((h, w, 3), np.float32)
        bx0, by0 = max(0, sx0 - x0 + 0), max(0, sy0 - y0)
        # place blurred crop into panel coordinates
        px0, py0 = x0 - sx0, y0 - sy0
        src = crop[max(0, py0):max(0, py0) + h, max(0, px0):max(0, px0) + w]
        src = src[:max(0, h - max(0, -py0)), :max(0, w - max(0, -px0))]
        base[max(0, -py0):max(0, -py0) + src.shape[0], max(0, -px0):max(0, -px0) + src.shape[1]] = src
        del bx0, by0
    t = np.array(tint, np.float32) / 255
    base = base * (1 - tint_a) + t * tint_a
    if dark:
        base = base * (1 - dark)
    base = np.clip(base * 1.04 + 0.02, 0, 1)
    im = Image.fromarray((base * 255).astype(np.uint8)).convert('RGBA')
    mask = Image.new('L', (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], int(r), fill=235)
    im.putalpha(mask)
    if border:
        hl = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        dh = ImageDraw.Draw(hl)
        dh.rounded_rectangle([1, 1, w - 2, h - 2], int(r), outline=(255, 255, 255, int(255 * border * 0.5)),
                             width=max(2, int(w * 0.006)))
        # soft top sheen
        sheen = Image.new('L', (w, h), 0)
        ImageDraw.Draw(sheen).rounded_rectangle([0, 0, w - 1, int(h * 0.45)], int(r), fill=int(40 * border))
        sheen = sheen.filter(ImageFilter.GaussianBlur(max(2, h // 10)))
        white = Image.new('RGBA', (w, h), (255, 255, 255, 0))
        white.putalpha(sheen)
        im = Image.alpha_composite(im, white)
        im = Image.alpha_composite(im, hl)
        im.putalpha(Image.fromarray(np.minimum(np.asarray(im.split()[3]), np.asarray(mask))))
    return im


# ---------- layout helpers ----------
def head_top(c):
    return c.fy - c.fw * 0.95


def above_head(c, h, gap=0.08):
    """Centre y for something of height h sitting above the head (never off the top of the frame)."""
    return max(h / 2 + c.H * 0.04, head_top(c) - c.H * gap * 0.25 - h / 2)


def free_side(c):
    """Return +1 if there is more room to the right of the face, -1 if to the left."""
    return 1 if c.fx < c.W / 2 else -1


def envelope(c, e, fin=0.18, fout=0.22):
    return clamp(c.lt / fin) * clamp((e.d - c.lt) / fout)


def cached(e, key, build):
    if key not in e.cache:
        e.cache[key] = build()
    return e.cache[key]


_IMAGE_EXT = ('png', 'jpg', 'jpeg', 'jfif', 'webp', 'bmp', 'gif', 'tif', 'tiff', 'avif', 'heic', 'heif')
_VIDEO_EXT = ('mp4', 'mov', 'm4v', 'webm', 'mkv', 'avi')


def _load_user_images(folder, limit=60):
    """Images from a folder, a single file or a list of files. Unreadable files are skipped."""
    if isinstance(folder, (list, tuple)):
        paths = [str(p) for p in folder if p]
    else:
        folder = os.path.expanduser(str(folder).strip().strip('"'))
        if os.path.isdir(folder):
            paths = [os.path.join(folder, n_) for n_ in sorted(os.listdir(folder))]
        elif os.path.isfile(folder):
            paths = [folder]
        else:
            return [], f'images folder not found: {folder}'
    out, skipped = [], 0
    for p in paths:
        p = os.path.expanduser(str(p))
        ext = p.lower().rsplit('.', 1)[-1] if '.' in os.path.basename(p) else ''
        if os.path.basename(p).startswith('.') or not os.path.isfile(p):
            continue
        try:
            if ext in _IMAGE_EXT:
                with Image.open(p) as im:
                    im.draft('RGB', (2048, 2048))               # big phone photos: decode small
                    im = ImageOps.exif_transpose(im)            # phone photos are stored sideways
                    if im.mode in ('RGBA', 'LA', 'P'):          # transparent logos go on white, not black
                        im = im.convert('RGBA')
                        bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
                        im = Image.alpha_composite(bg, im)
                    im = im.convert('RGB')
                    im.thumbnail((1600, 1600), Image.LANCZOS)
                    out.append(im)
            elif ext in _VIDEO_EXT:
                cap = cv2.VideoCapture(p)
                cap.set(cv2.CAP_PROP_POS_MSEC, 800)
                ok, fr = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_MSEC, 0)
                    ok, fr = cap.read()
                cap.release()
                if ok:
                    out.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                else:
                    skipped += 1
        except Exception:
            skipped += 1
            continue
        if len(out) >= limit:
            break
    note = None
    if not out:
        note = f'no usable images in {folder if not isinstance(folder, (list, tuple)) else "the images list"}'
    elif skipped:
        note = f'{skipped} file(s) in the images folder could not be read and were skipped'
    return out, note


def still_images(c, e, n=8, folder_key='images'):
    """The user's images (folder or list) if given, otherwise frames from the clip."""
    folder = e.o.get(folder_key)
    n = max(1, int(n))
    out = []
    if folder:
        key = ('user-images', str(folder))
        shared = getattr(c, 'shared', None)
        hit = shared.get(key) if isinstance(shared, dict) else None
        if hit is None:
            hit, note = _load_user_images(folder)
            if note:
                print(f'note: {e.name}: {note}' + ('' if hit else '; using frames from the clip instead'), flush=True)
            if isinstance(shared, dict):
                shared[key] = hit
        out = list(hit)
    if not out:
        out = list(c.stills)
    if not out:
        out = [Image.new('RGB', (360, 640), (60, 60, 60))]
    while len(out) < n:
        out = out + out
    return out[:n]


def card(img, w, h, r, border=0, border_rgb=(255, 255, 255)):
    """Crop an image to fill w x h with rounded corners."""
    w, h = max(1, int(w)), max(1, int(h))
    r = max(0, int(r))
    iw, ih = img.size
    s = max(w / max(1, iw), h / max(1, ih))
    im = img.resize((max(1, int(iw * s)), max(1, int(ih * s))), Image.BILINEAR)
    l, t = (im.width - w) // 2, (im.height - h) // 2
    im = im.crop((l, t, l + w, t + h)).convert('RGBA')
    m = Image.new('L', (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], int(r), fill=255)
    im.putalpha(m)
    if border:
        ImageDraw.Draw(im).rounded_rectangle([0, 0, w - 1, h - 1], int(r), outline=border_rgb + (255,),
                                             width=int(border))
    return im


def phone_frame(img, w, r=None):
    """Put an image in a simple black phone frame w pixels wide (9:19.5)."""
    w = max(8, int(w))
    h = int(w * 2.05)
    r = int(r or w * 0.14)
    bezel = max(3, int(w * 0.035))
    out = rounded(w, h, r, fill=(12, 12, 14, 255))
    scr = card(img, w - bezel * 2, h - bezel * 2, r - bezel)
    out.alpha_composite(scr, (bezel, bezel))
    d = ImageDraw.Draw(out)
    iw = int(w * 0.28)
    d.rounded_rectangle([(w - iw) // 2, bezel + int(w * 0.03), (w + iw) // 2, bezel + int(w * 0.03) + int(w * 0.075)],
                        int(w * 0.04), fill=(5, 5, 6, 255))
    return out


def spinner(size, angle, rgb_=(217, 119, 87)):
    size = max(2, int(size))
    im = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    w = max(1, min(max(2, int(size * 0.14)), (size - 1) // 2))
    d.arc([w, w, max(w, size - w), max(w, size - w)], int(angle), int(angle) + 270, fill=rgb_ + (255,), width=w)
    return im


def check_circle(size, k=1.0, rgb_=(52, 199, 89)):
    """A filled circle with a tick; k (0..1) animates the tick drawing."""
    s = max(2, int(size))
    im = Image.new('RGBA', (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([0, 0, s - 1, s - 1], fill=rgb_ + (255,))
    p1, p2, p3 = (s * 0.27, s * 0.52), (s * 0.44, s * 0.68), (s * 0.74, s * 0.35)
    w = max(2, int(s * 0.11))
    if k > 0:
        a = min(1, k * 2)
        d.line([p1, (lerp(p1[0], p2[0], a), lerp(p1[1], p2[1], a))], fill=(255, 255, 255, 255), width=w)
    if k > 0.5:
        b = (k - 0.5) * 2
        d.line([p2, (lerp(p2[0], p3[0], b), lerp(p2[1], p3[1], b))], fill=(255, 255, 255, 255), width=w)
    return im


def glow(im, radius, strength=1.0):
    """Add a soft glow (blurred copy behind) to an RGBA image."""
    radius = max(0, int(radius))
    pad = radius * 2
    big = Image.new('RGBA', (im.width + pad * 2, im.height + pad * 2), (0, 0, 0, 0))
    big.alpha_composite(im, (pad, pad))
    g = big.filter(ImageFilter.GaussianBlur(radius))
    if strength != 1.0:
        a = g.split()[3].point(lambda v: min(255, int(v * strength)))
        g.putalpha(a)
    out = Image.alpha_composite(g, big)
    return Image.alpha_composite(g, out)


def poly_reveal(points, k):
    """Return the first fraction k (0..1) of a polyline's length."""
    if k <= 0 or len(points) < 2:
        return points[:1]
    segs = [math.dist(points[i], points[i + 1]) for i in range(len(points) - 1)]
    total = sum(segs) * k
    out = [points[0]]
    for i, s in enumerate(segs):
        if total >= s:
            out.append(points[i + 1])
            total -= s
        else:
            a = total / s if s else 0
            out.append((lerp(points[i][0], points[i + 1][0], a), lerp(points[i][1], points[i + 1][1], a)))
            break
    return out
