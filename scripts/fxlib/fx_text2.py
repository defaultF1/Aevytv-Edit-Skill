"""Text effects 2: led-sign, countdown-flip, red-collage, scribble, headline-wall."""
import math
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .core import (above_head, cached, camera, clamp, draw_text, ease_back, ease_in_out, ease_out, effect, envelope,
                   fit_text, font, free_side, head_top, lerp, poly_reveal, rgb, rounded, shadowed,
                   shake, text_image, wrap)


# ---------- shared helpers ----------
def _comp(c, layer, x, y, alpha=1.0, mode='front'):
    """Same result as core.comp, but blends with cv2 (much faster on big layers)."""
    if alpha <= 0:
        return
    if isinstance(layer, tuple):
        layer = (layer[0], layer[1][..., None])
        h, w = layer[1].shape[:2]
    elif isinstance(layer, Image.Image):
        layer = np.asarray(layer if layer.mode == 'RGBA' else layer.convert('RGBA'), np.float32) * (1 / 255)
    if not isinstance(layer, tuple):
        h, w = layer.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(c.W, x + w), min(c.H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    if isinstance(layer, tuple):
        Lrgb = layer[0][y0 - y:y1 - y, x0 - x:x1 - x]
        a = layer[1][y0 - y:y1 - y, x0 - x:x1 - x, 0] * alpha
    else:
        L = layer[y0 - y:y1 - y, x0 - x:x1 - x]
        Lrgb = L[..., :3]
        a = L[..., 3] * alpha
    if mode == 'back':
        a *= 1 - c.m[y0:y1, x0:x1]
    elif mode == 'guard':
        rx, ry = c.fw * 0.62 * 1.08, c.fw * 0.85 * 1.08
        gx0, gy0 = max(x0, int(c.fx - rx)), max(y0, int(c.fy - ry))
        gx1, gy1 = min(x1, int(c.fx + rx) + 1), min(y1, int(c.fy + ry) + 1)
        if gx1 > gx0 and gy1 > gy0:
            yy, xx = np.ogrid[gy0:gy1, gx0:gx1]
            ee = ((xx - c.fx) / (c.fw * 0.62)) ** 2 + ((yy - c.fy) / (c.fw * 0.85)) ** 2
            face = np.clip((1.15 - ee) / 0.3, 0, 1).astype(np.float32)
            a[gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0] *= 1 - face * c.m[gy0:gy1, gx0:gx1]
    a = np.ascontiguousarray(a, np.float32)
    dst = np.ascontiguousarray(c.img[y0:y1, x0:x1])
    c.img[y0:y1, x0:x1] = cv2.blendLinear(np.ascontiguousarray(Lrgb), dst, a, 1 - a)


def _place(c, im, cx, cy, scale=1.0, rot=0.0, alpha=1.0, mode='front'):
    """core.place, using the faster _comp."""
    if im is None or scale <= 0.01 or alpha <= 0:
        return
    if abs(scale - 1) > 0.004:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BILINEAR)
    if abs(rot) > 0.05:
        im = im.rotate(rot, Image.BICUBIC, expand=True)
    _comp(c, im, cx - im.width / 2, cy - im.height / 2, alpha, mode)


class _clean_mask:
    """Temporarily drop stray mask blobs above the head (inside 'with', c.m is the cleaned copy)."""
    def __init__(self, c, above=-0.03):
        self.c, self.above = c, above

    def __enter__(self):
        c = self.c
        self.orig = c.m
        cut = head_top(c) - c.fw * self.above
        y0, y1 = int(max(0, cut - c.fw * 0.1)), int(max(0, cut))
        if y1 > 0:
            m = c.m.copy()
            m[:y0] = 0
            if y1 > y0:
                m[y0:y1] *= np.linspace(0, 1, y1 - y0, dtype=np.float32)[:, None]
            c.m = m
        return c

    def __exit__(self, *a):
        self.c.m = self.orig


def _tint(c, g, x, y, col, amt, mode='front'):
    """Blend towards a flat colour with single-channel weights g (a cheap coloured glow)."""
    h, w = g.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(c.W, x + w), min(c.H, y + h)
    if x1 <= x0 or y1 <= y0 or amt <= 0:
        return
    a = g[y0 - y:y1 - y, x0 - x:x1 - x] * amt
    if mode == 'back':
        a *= 1 - c.m[y0:y1, x0:x1]
    a = np.ascontiguousarray(np.minimum(a, 0.9), np.float32)
    dst = np.ascontiguousarray(c.img[y0:y1, x0:x1])
    c.img[y0:y1, x0:x1] = cv2.blendLinear(np.full(dst.shape, col, np.float32), dst, a, 1 - a)


def _dim_back(c, amount):
    """Darken everything except the person."""
    if amount <= 0:
        return
    keep = cv2.addWeighted(c.m, amount, c.m, 0, 1 - amount)
    key = ('fx_text2_zeros', c.W, c.H)
    if key not in c.shared:
        c.shared[key] = np.zeros((c.H, c.W, 3), np.float32)
    c.img = cv2.blendLinear(np.ascontiguousarray(c.img, np.float32), c.shared[key], keep, 1 - keep)


# ---------- 1. LED sign ----------
_G = {
    'A': '.###. #...# #...# ##### #...# #...# #...#', 'B': '####. #...# #...# ####. #...# #...# ####.',
    'C': '.###. #...# #.... #.... #.... #...# .###.', 'D': '####. #...# #...# #...# #...# #...# ####.',
    'E': '##### #.... #.... ####. #.... #.... #####', 'F': '##### #.... #.... ####. #.... #.... #....',
    'G': '.###. #...# #.... #.### #...# #...# .####', 'H': '#...# #...# #...# ##### #...# #...# #...#',
    'I': '.###. ..#.. ..#.. ..#.. ..#.. ..#.. .###.', 'J': '..### ...#. ...#. ...#. ...#. #..#. .##..',
    'K': '#...# #..#. #.#.. ##... #.#.. #..#. #...#', 'L': '#.... #.... #.... #.... #.... #.... #####',
    'M': '#...# ##.## #.#.# #.#.# #...# #...# #...#', 'N': '#...# #...# ##..# #.#.# #..## #...# #...#',
    'O': '.###. #...# #...# #...# #...# #...# .###.', 'P': '####. #...# #...# ####. #.... #.... #....',
    'Q': '.###. #...# #...# #...# #.#.# #..#. .##.#', 'R': '####. #...# #...# ####. #.#.. #..#. #...#',
    'S': '.#### #.... #.... .###. ....# ....# ####.', 'T': '##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..',
    'U': '#...# #...# #...# #...# #...# #...# .###.', 'V': '#...# #...# #...# #...# #...# .#.#. ..#..',
    'W': '#...# #...# #...# #.#.# #.#.# #.#.# .#.#.', 'X': '#...# #...# .#.#. ..#.. .#.#. #...# #...#',
    'Y': '#...# #...# .#.#. ..#.. ..#.. ..#.. ..#..', 'Z': '##### ....# ...#. ..#.. .#... #.... #####',
    '0': '.###. #...# #..## #.#.# ##..# #...# .###.', '1': '..#.. .##.. ..#.. ..#.. ..#.. ..#.. .###.',
    '2': '.###. #...# ....# ...#. ..#.. .#... #####', '3': '####. ....# ....# .###. ....# ....# ####.',
    '4': '...#. ..##. .#.#. #..#. ##### ...#. ...#.', '5': '##### #.... ####. ....# ....# #...# .###.',
    '6': '..##. .#... #.... ####. #...# #...# .###.', '7': '##### ....# ...#. ..#.. .#... .#... .#...',
    '8': '.###. #...# #...# .###. #...# #...# .###.', '9': '.###. #...# #...# .#### ....# ...#. .##..',
    '!': '# # # # # . #', '.': '. . . . . . #', ',': '.. .. .. .. .. .# #.', ':': '. # . . . # .',
    "'": '# # . . . . .', '?': '.###. #...# ....# ...#. ..#.. ..... ..#..', '-': '.... .... .... #### .... .... ....',
    '+': '..... ..#.. ..#.. ##### ..#.. ..#.. .....', '/': '....# ...#. ...#. ..#.. .#... .#... #....',
    '#': '.#.#. .#.#. ##### .#.#. ##### .#.#. .#.#.', '%': '##... ##..# ...#. ..#.. .#... #..## ...##',
    '$': '..#.. .#### #.#.. .###. ..#.# ####. ..#..', '&': '.##.. #..#. #.#.. .#... #.#.# #..#. .##.#',
    '*': '..... #.#.# .###. ##### .###. #.#.# .....', '@': '.###. #...# #.### #.#.# #.### #.... .####',
    '♥': '..... .#.#. ##### ##### .###. ..#.. .....', '<': '...#. ..#.. .#... #.... .#... ..#.. ...#.',
    '>': '.#... ..#.. ...#. ....# ...#. ..#.. .#...', '=': '..... ..... ##### ..... ##### ..... .....',
}


def _glyph(ch):
    if ch == ' ':
        return np.zeros((7, 3), bool)
    g = _G.get(ch.upper())
    if g is not None:
        return np.array([[p == '#' for p in row] for row in g.split()], bool)
    # anything else: rasterise the pixel font into a 7-row bitmap
    im = text_image(ch, 'dot', 28, fill=(255, 255, 255))
    a = np.asarray(im.split()[3], np.float32)
    w = max(1, int(round(a.shape[1] * 7 / max(1, a.shape[0]))))
    return cv2.resize(a, (w, 7), interpolation=cv2.INTER_AREA) > 90


def _led_layout(lines):
    """order[r, c] = index of the character that lights this dot (-1 = never lit); cells = (row0, col0, w) per char."""
    glyph_lines = [[_glyph(ch) for ch in ln] for ln in lines]
    widths = [sum(g.shape[1] for g in gl) + max(0, len(gl) - 1) for gl in glyph_lines]
    mx, my = 2, 2
    cols = max(widths) + mx * 2
    rows = len(lines) * 7 + (len(lines) - 1) * 3 + my * 2
    order = np.full((rows, cols), -1, np.int32)
    cells = []
    k = 0
    for li, gl in enumerate(glyph_lines):
        r0 = my + li * 10
        x = mx + (cols - mx * 2 - widths[li]) // 2
        for g in gl:
            sub = order[r0:r0 + 7, x:x + g.shape[1]]
            sub[g] = k
            cells.append((r0, x, g.shape[1]))
            x += g.shape[1] + 1
            k += 1
    return order, cells, k


def _dot_kernel(p, frac):
    yy, xx = np.mgrid[0:p, 0:p].astype(np.float32) + 0.5
    r = np.sqrt((xx - p / 2) ** 2 + (yy - p / 2) ** 2)
    return np.clip((p * frac / 2 - r) / max(1.0, p * 0.08) + 0.5, 0, 1)


def _expand(grid, K):
    r, cl = grid.shape
    p = K.shape[0]
    return (grid[:, None, :, None] * K[None, :, None, :]).reshape(r * p, cl * p)


@effect('led-sign', 'the room dims and a glowing LED dot-matrix sign types out your text behind your head',
        {'text': 'sign text, lines joined by | (ON AIR)', 'color': 'lit dot colour (warm amber)',
         'push': 'slow camera push-in (1.05)', 'dim': 'how dark the room gets, 0-1 (0.72)'})
def fx_led_sign(c, e):
    d = e.d
    out = clamp((d - c.lt) / 0.3)
    push = clamp(e.f('push', 1.05), 1.0, 1.4)
    camera(c, 1 + (push - 1) * ease_in_out(c.lt / d) * clamp((d - c.lt) / 0.4))
    k = ease_out(c.lt / 0.35) * out
    with _clean_mask(c):
        _led_draw(c, e, k, out)


def _led_draw(c, e, k, out):
    d = e.d
    _dim_back(c, clamp(e.f('dim', 0.72), 0, 0.95) * k)

    raw = [ln.upper() for ln in (e.list('text') or ['ON AIR'])]
    lines = []
    for ln in raw:                      # wrap very long lines on word boundaries
        cur = ''
        for wd in ln.split():
            if cur and len(cur) + 1 + len(wd) > 12:
                lines.append(cur)
                cur = wd
            else:
                cur = (cur + ' ' + wd).strip()
        if cur:
            lines.append(cur)
    lines = lines[:4] or ['ON AIR']
    col = np.array(rgb(e.o.get('color'), (255, 168, 38)), np.float32) / 255

    def build():
        order, cells, n = _led_layout(lines)
        rows, cols = order.shape
        p = int(max(8, min(c.W * 0.034, c.W * 0.92 / cols, c.H * 0.3 / rows)))
        sw, sh = cols * p, rows * p
        K = _dot_kernel(p, 0.78)
        Kc = _dot_kernel(p, 0.4)
        unlit = _expand((order < 0).astype(np.float32) + (order >= 0), K)
        frame_px = max(3, p // 3)
        W2, H2 = sw + frame_px * 2, sh + frame_px * 2
        panel = np.zeros((H2, W2, 3), np.float32) + np.array([0.11, 0.105, 0.1], np.float32)
        panel[frame_px:-frame_px, frame_px:-frame_px] = np.array([0.03, 0.025, 0.02], np.float32)
        mask = np.asarray(rounded(W2, H2, p * 0.9, fill=(255, 255, 255, 255)).split()[3], np.float32) / 255
        panel[frame_px:-frame_px, frame_px:-frame_px] += unlit[..., None] * (col * 0.11 + 0.025)
        return dict(order=order, cells=cells, n=n, p=p, K=K, Kc=Kc, panel=np.ascontiguousarray(panel),
                    mask=mask, fp=frame_px, W2=W2, H2=H2, colimg=np.full((H2, W2, 3), col, np.float32),
                    white=np.ones((H2, W2, 3), np.float32))
    S = cached(e, 'led', build)
    p, n, order, fp = S['p'], S['n'], S['order'], S['fp']

    # typing: one character every dt seconds after the panel has appeared
    t0 = 0.45
    dt = clamp((min(d * 0.5, 2.2) - t0) / max(1, n), 0.035, 0.11)
    typed = int(clamp(math.floor((c.lt - t0) / dt) + 1, 0, n))
    since = c.lt - (t0 + (typed - 1) * dt)
    bright = (order >= 0) & (order < typed)
    B = bright.astype(np.float32)
    if 0 < typed <= n and since < 0.12:
        B[order == typed - 1] = 1.6                     # freshly lit letter flashes
    if typed < n and c.lt >= t0 - 0.2 and int(c.lt / 0.12) % 2 == 0:
        r0, x0, w = S['cells'][typed]                   # blinking block cursor
        B[r0:r0 + 7, x0:x0 + max(w, 3)] = np.maximum(B[r0:r0 + 7, x0:x0 + max(w, 3)], 0.55)
    flick = 0.94 + 0.06 * math.sin(c.lt * 61.0) * math.sin(c.lt * 17.3)
    B = B * flick
    lit = _expand(B, S['K'])
    core_ = _expand(np.minimum(B, 1.0), S['Kc'])

    fp2 = ((fp, fp), (fp, fp))
    a_lit = np.pad(np.clip(lit, 0, 1), fp2).astype(np.float32)
    a_core = np.pad(np.clip(core_ * 0.5 + lit * 0.12, 0, 0.85), fp2).astype(np.float32)
    sign = cv2.blendLinear(S['colimg'], S['panel'], a_lit, 1 - a_lit)
    sign = cv2.blendLinear(S['white'], sign, a_core, 1 - a_core)

    appear = ease_out((c.lt - 0.1) / 0.3)
    alpha = appear * out
    if alpha <= 0:
        return
    sw, sh = S['W2'], S['H2']
    cx = c.W / 2
    top = max(c.H * 0.045, head_top(c) + c.fw * 0.38 - sh)
    x, y = cx - sw / 2, top
    _comp(c, (sign, S['mask']), x, y, alpha, mode='back')

    # bloom: tight halo plus wide glow spilling onto the room (tint-blend towards the dot colour)
    pad = p * 5
    small = cv2.resize(lit, (max(1, lit.shape[1] // 4), max(1, lit.shape[0] // 4)), interpolation=cv2.INTER_AREA)
    sp = pad // 4
    small = cv2.copyMakeBorder(small, sp, sp, sp, sp, cv2.BORDER_CONSTANT, value=0)
    g1 = cv2.GaussianBlur(small, (0, 0), max(1.0, p * 0.35))
    g2 = cv2.GaussianBlur(small, (0, 0), max(1.0, p * 1.2))
    g = cv2.resize(cv2.addWeighted(g1, 0.9, g2, 1.4, 0), (lit.shape[1] + sp * 8, lit.shape[0] + sp * 8),
                   interpolation=cv2.INTER_LINEAR)
    _tint(c, g, x + fp - sp * 4, y + fp - sp * 4, col, 1.05 * alpha, mode='back')


# ---------- 2. countdown flip ----------
def _flip_card(label, w, h, bg, fg):
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    base = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(base)
    top_c = tuple(min(255, int(v * 1.18 + 6)) for v in bg)
    d.rectangle([0, 0, w, h // 2], fill=top_c + (255,))
    d.rectangle([0, h // 2, w, h], fill=tuple(bg) + (255,))
    t = text_image(label, 'anton', int(h * 0.98), fill=fg)
    if t.height > h * 0.74 or t.width > w * 0.84:
        s = min(h * 0.74 / t.height, w * 0.84 / t.width)
        t = t.resize((max(1, int(t.width * s)), max(1, int(t.height * s))), Image.LANCZOS)
    base.alpha_composite(t, ((w - t.width) // 2, (h - t.height) // 2))
    hl = max(3, int(h * 0.014))
    d = ImageDraw.Draw(base)
    d.rectangle([0, h // 2 - hl // 2, w, h // 2 + hl // 2], fill=(6, 6, 8, 255))
    d.rectangle([0, 0, w, max(2, int(h * 0.012))], fill=(255, 255, 255, 40))
    mask = rounded(w, h, int(w * 0.09)).split()[3]
    im.paste(base, (0, 0), mask)
    return im


@effect('countdown-flip', 'a split-flap flip-clock card above your head counts down 3, 2, 1',
        {'from': 'number to count down from (3)', 'text': 'final card after 1, e.g. GO (none)',
         'color': 'final card colour (coral)'})
def fx_countdown_flip(c, e):
    n0 = int(clamp(e.f('from', 3), 1, 99))
    vals = [str(i) for i in range(n0, 0, -1)]
    final = e.s('text').upper().strip()
    if final:
        vals.append(final)
    n = len(vals)
    d = e.d
    out_t = 0.25
    step = max(0.12, (d - out_t - 0.05) / n)             # a short window flips faster instead of stopping early
    F = min(0.36, step * 0.6)
    h = int(min(c.W * 0.5, c.H * 0.3))                  # fixed asset size; fitted above the head per frame
    fit = clamp((head_top(c) - c.H * 0.06) / h, 0.52, 1.0)
    accent = rgb(e.o.get('color'), (226, 92, 64))

    def build():
        f = font('anton', int(h * 0.98))
        need = max(f.getlength(v) for v in vals) * 0.76 / 0.98 * (0.74 / 0.73)
        w = int(max(h * 0.78, need / 0.84 + h * 0.1))
        cards = []
        for v in vals:
            bg = accent if (final and v == final and v == vals[-1]) else (34, 34, 38)
            cards.append(_flip_card(v, w, h, bg, (250, 250, 250)))
        sh = shadowed(rounded(w, h, int(w * 0.09), fill=(0, 0, 0, 255)), blur=int(h * 0.06), dy=int(h * 0.05),
                      opacity=150)
        sh = Image.fromarray(np.dstack([np.zeros((sh.height, sh.width, 3), np.uint8),
                                        np.asarray(sh.split()[3])]))
        return w, cards, sh
    w, cards, shadow_im = cached(e, 'cards', build)

    # which flip are we in?
    i_cur = int(clamp(math.floor(c.lt / step), 0, n - 1))
    u = (c.lt - i_cur * step) / F if i_cur > 0 else 9.0
    pad = int(w * 0.08)
    cw, ch = w + pad * 2, h
    canvas = Image.new('RGBA', (cw, ch), (0, 0, 0, 0))
    hh = h // 2
    if u < 1.0:
        a, b = cards[i_cur - 1], cards[i_cur]
        canvas.alpha_composite(b.crop((0, 0, w, hh)), (pad, 0))
        canvas.alpha_composite(a.crop((0, hh, w, h)), (pad, hh))
        if u < 0.5:
            s = math.cos(u * math.pi)
            leaf, shade, below = a.crop((0, 0, w, hh)), (1 - s) * 0.55, False
        else:
            s = -math.cos(u * math.pi)
            leaf, shade, below = b.crop((0, hh, w, h)), (1 - s) * 0.45, True
        lw = int(w * (1 + 0.08 * (1 - s)))
        lh = max(1, int(hh * s))
        leaf = leaf.resize((lw, lh), Image.BILINEAR)
        if shade > 0.01:
            arr = np.asarray(leaf).astype(np.float32)
            arr[..., :3] *= (1 - shade)
            leaf = Image.fromarray(arr.astype(np.uint8))
        canvas.alpha_composite(leaf, ((cw - lw) // 2, hh if below else hh - lh))
        ImageDraw.Draw(canvas).rectangle([pad, hh - max(2, int(h * 0.007)), pad + w, hh + max(2, int(h * 0.007))],
                                         fill=(6, 6, 8, 255))
        landed = -1.0
    else:
        canvas.alpha_composite(cards[i_cur], (pad, 0))
        landed = c.lt - (i_cur * step + F) if i_cur > 0 else c.lt - 0.3

    # pop in, bounce after each landing, pop out at the end
    if c.lt < 0.3:
        sc = 0.3 + 0.7 * ease_back(c.lt / 0.3, 2.2)
        al = clamp(c.lt / 0.12)
    else:
        sc, al = 1.0, 1.0
    if landed >= 0:
        sc *= 1 + 0.065 * math.exp(-landed * 7) * math.sin(landed * 24)
    tout = d - c.lt
    if tout < out_t:
        q = 1 - tout / out_t
        # shrink away (growing would push the card down onto the head when there is little room above it)
        sc *= 1 - 0.3 * ease_out(q)
        al *= 1 - q
    sc *= fit
    cy = above_head(c, h * sc, 0.06)
    cx = c.W / 2
    _place(c, shadow_im, cx, cy + h * 0.03 * sc, sc, 0, al * 0.9, mode='guard')
    _place(c, canvas, cx, cy, sc, 0, al, mode='guard')


# ---------- 3. red collage ----------
def _box_line(text, size, fill=(255, 255, 255), box=(10, 10, 10)):
    t = text_image(text, 'black', size, fill=fill)
    px, py = int(size * 0.28), int(size * 0.2)
    im = Image.new('RGBA', (t.width + px * 2, t.height + py * 2), tuple(box) + (255,))
    im.alpha_composite(t, (px, py))
    return im


@effect('red-collage', 'black-and-white poster look: a giant red word behind you and white lines slamming in',
        {'text': 'giant red word behind your head (BOLD)', 'lines': 'lines that slam in, joined by | '
         '(ONE CLIP|ONE CODE|DONE)', 'tag': 'small red tag at the top (none)', 'color': 'word colour (red)'})
def fx_red_collage(c, e):
    d = e.d
    k = envelope(c, e, 0.15, 0.25)
    if k <= 0:
        return
    noise = cached(e, 'grain', lambda: [np.random.default_rng(11 + i).normal(0, 0.035, (c.H, c.W))
                                        .astype(np.float32) for i in range(3)])
    lum = cv2.cvtColor(c.img, cv2.COLOR_RGB2GRAY)
    lum = cv2.addWeighted(lum, 1.3, noise[int(c.lt * 12) % 3], 1.0, -0.17)
    np.clip(lum, 0, 1, out=lum)
    g = cv2.merge([lum, lum, lum])
    c.img = g if k >= 0.999 else cv2.addWeighted(c.img, 1 - k, g, k, 0)

    red = rgb(e.o.get('color'), (228, 26, 34))
    word = e.s('text', 'BOLD').upper() or 'BOLD'
    wim = cached(e, 'word', lambda: fit_text(word, c.W * 0.94, 'anton', int(c.W * 0.62), fill=red))
    u = c.lt / 0.24
    sc = 1 + 0.45 * (1 - ease_out(u))
    bottom = head_top(c) + c.fw * 0.5
    cy = max(c.H * 0.04 + wim.height / 2, bottom - wim.height / 2)
    with _clean_mask(c):
        _place(c, wim, c.W / 2, cy, sc, 0, clamp(c.lt / 0.08) * k, mode='back')

    tag = e.s('tag').upper()
    if tag:
        tim = cached(e, 'tag', lambda: _box_line(tag, int(c.W * 0.046), (255, 255, 255), red))
        ta = clamp((c.lt - 0.2) / 0.12) * k
        _comp(c, tim, c.W * 0.06, c.H * 0.045, ta)

    lines = [s.upper() for s in e.list('lines', 'ONE CLIP|ONE CODE|DONE')][:5]
    imgs = cached(e, 'lines', lambda: _collage_lines(c, lines))
    gap = clamp((d - 1.0) / max(1, len(lines)), 0.18, 0.45)
    y = max(c.fy + c.fw * 0.95, c.H * 0.55)
    total_h = sum(im.height for im in imgs) * 1.18
    y = min(y, c.H * 0.95 - total_h)
    rots = [-2.5, 1.8, -1.2, 2.2, -1.8]
    jolt = 0.0
    for i, im in enumerate(imgs):
        ti = c.lt - (0.35 + i * gap)
        if ti > 0:
            s = 1 + 0.9 * (1 - ease_out(ti / 0.16))
            x = c.W * (0.06 + 0.035 * i) + im.width / 2
            x = min(x, c.W * 0.94 - im.width / 2)
            _place(c, im, x, y + im.height / 2, s, rots[i % 5], clamp(ti / 0.05) * k)
            jolt += max(0.0, 1 - (ti - 0.12) / 0.15) if ti > 0.12 else 0.0
        y += im.height * 1.18
    jolt += max(0.0, 1 - (c.lt - 0.2) / 0.15) if c.lt > 0.2 else 0.0
    shake(c, c.W * 0.012 * min(1.0, jolt))


def _collage_lines(c, lines):
    size = int(c.W * 0.105)
    longest = max(lines, key=lambda s: font('black', size).getlength(s)) if lines else ''
    while size > 20 and font('black', size).getlength(longest) + size * 0.56 > c.W * 0.84:
        size = int(size * 0.94)
    return [_box_line(s, size) for s in lines]


# ---------- 4. scribble ----------
def _wobble(pts, seed, amp, step):
    """Add hand-drawn wobble to a polyline; 'step' re-rolls a small boil every 1/8 s."""
    pts = np.asarray(pts, np.float32)
    n = len(pts)
    s = np.linspace(0, 1, n)
    rng = np.random.default_rng(seed)
    off = np.zeros_like(pts)
    for f in (1.3, 2.7, 5.1):
        ph = rng.uniform(0, 6.28, 2)
        off[:, 0] += np.sin(2 * np.pi * f * s + ph[0]) / f
        off[:, 1] += np.sin(2 * np.pi * f * s + ph[1]) / f
    boil = np.random.default_rng(seed * 131 + step).uniform(-1, 1, 2)
    off += boil * 0.35
    return [tuple(p) for p in pts + off * amp]


def _arc_pts(cx, cy, rx, ry, a0, a1, n=90, tilt=0.0, grow=0.0):
    out = []
    ct, st = math.cos(tilt), math.sin(tilt)
    for i in range(n):
        u = i / (n - 1)
        a = lerp(a0, a1, u)
        r = 1 + grow * (u - 0.5)
        x, y = math.cos(a) * rx * r, math.sin(a) * ry * r
        out.append((cx + x * ct - y * st, cy + x * st + y * ct))
    return out


def _star_pts(cx, cy, r):
    pts = []
    for i in range(9):
        a = -math.pi / 2 + i * math.pi / 4
        rr = r if i % 2 == 0 else r * 0.32
        pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr))
    return pts


@effect('scribble', 'hand-drawn marker doodles draw themselves around you: circle, arrow, sparkles, underline',
        {'text': 'handwritten label by the arrow (none)', 'color': 'marker colour (bright yellow)',
         'side': 'arrow side: left or right (the side with more room)'})
def fx_scribble(c, e):
    k_out = clamp((e.d - c.lt) / 0.25)
    if k_out <= 0:
        return
    col = rgb(e.o.get('color'), (255, 218, 20))
    dark = (18, 18, 20)
    lt = c.lt
    step = int(lt * 8)
    amp = c.W * 0.005
    sd = e.s('side').lower()
    side = -1 if sd.startswith('l') else 1 if sd.startswith('r') else free_side(c)
    W, H = c.W, c.H
    M = W * 0.06
    cx, cy = c.fx, c.fy - c.fw * 0.06
    rx, ry = c.fw * 0.9, c.fw * 1.12
    strokes = []

    # loose oval around the head (a bit more than one turn so the ends overlap)
    a0 = math.pi * (1.1 if side > 0 else -0.1)
    oval = _wobble(_arc_pts(cx, cy, rx, ry, a0, a0 + side * math.pi * 2.18, 110, side * 0.12, 0.08), 3, amp * 1.4,
                   step)
    strokes.append((oval, ease_in_out((lt - 0.1) / 0.55)))

    # arrow from the free side pointing at the head
    ang = math.radians(-42)
    dx, dy = side * math.cos(ang), math.sin(ang)
    E = (cx + dx * rx * 1.18, cy + dy * ry * 1.12)
    L = W * 0.3
    T = (clamp(E[0] + dx * L, M * 1.5, W - M * 1.5), clamp(E[1] + dy * L, H * 0.08, H * 0.9))
    if math.dist(T, E) < W * 0.12:                 # cornered: point down from above instead
        T = (clamp(E[0] + side * W * 0.05, M * 1.5, W - M * 1.5), max(H * 0.08, E[1] - W * 0.25))
    mx_, my_ = (T[0] + E[0]) / 2, (T[1] + E[1]) / 2
    nx, ny = -(E[1] - T[1]), E[0] - T[0]
    nl = math.hypot(nx, ny) or 1
    bend = 0.22 * side
    C = (mx_ + nx / nl * math.dist(T, E) * bend, my_ + ny / nl * math.dist(T, E) * bend)
    shaft = [((1 - u) ** 2 * T[0] + 2 * (1 - u) * u * C[0] + u * u * E[0],
              (1 - u) ** 2 * T[1] + 2 * (1 - u) * u * C[1] + u * u * E[1]) for u in np.linspace(0, 1, 40)]
    shaft = _wobble(shaft, 5, amp, step)
    strokes.append((shaft, ease_out((lt - 0.55) / 0.3)))
    tx, ty = E[0] - shaft[-4][0], E[1] - shaft[-4][1]
    tl = math.hypot(tx, ty) or 1
    tx, ty = tx / tl, ty / tl
    hl = W * 0.07
    for j, sgn in enumerate((1, -1)):
        a = math.radians(150 * sgn)
        hx = tx * math.cos(a) - ty * math.sin(a)
        hy = tx * math.sin(a) + ty * math.cos(a)
        head = _wobble([E, (E[0] + hx * hl * 0.5, E[1] + hy * hl * 0.5), (E[0] + hx * hl, E[1] + hy * hl)],
                       7 + j, amp * 0.5, step)
        strokes.append((head, ease_out((lt - 0.83 - j * 0.07) / 0.12)))

    # sparkles on the other side of the head
    for j, (a_deg, rr, sz) in enumerate(((-60, 1.25, 0.06), (-22, 1.38, 0.042), (-95, 1.2, 0.034))):
        a = math.radians(a_deg)
        px = cx - side * math.cos(a) * rx * rr
        py = cy + math.sin(a) * ry * rr
        px = clamp(px, M + W * sz, W - M - W * sz)
        py = clamp(py, H * 0.05 + W * sz, H)
        tw = 1 + 0.12 * math.sin(lt * 9 + j * 2)
        strokes.append((_wobble(_star_pts(px, py, W * sz * tw), 11 + j, amp * 0.4, step),
                        ease_out((lt - 1.0 - j * 0.12) / 0.22)))

    # label next to the arrow tail, with the wavy underline under it (or under the circle)
    text = e.s('text')
    label = None
    if text:
        label = cached(e, f'label{side}', lambda: text_image(
            text, 'marker', int(W * 0.11), fill=col, stroke=max(4, int(W * 0.006)), stroke_fill=dark
        ).rotate(4 * side, Image.BICUBIC, expand=True))
        lw_, lh_ = label.size
        lx = clamp(T[0] - lw_ / 2, M, W - M - lw_)
        ly = clamp(T[1] - lh_ - W * 0.025, H * 0.04, H - lh_ - M)
        ux0, ux1, uy = lx + lw_ * 0.05, lx + lw_ * 0.95, ly + lh_ + W * 0.005
        if ly + lh_ > T[1]:                       # no room above the tail: put the label below it
            ly = T[1] + W * 0.03
            uy = ly + lh_ + W * 0.005
    else:
        ux0, ux1, uy = cx - rx * 0.6, cx + rx * 0.6, cy + ry * 1.13
    uy = min(uy, H - M)
    wave = [(lerp(ux0, ux1, u), uy + math.sin(u * math.pi * 7) * W * 0.012) for u in np.linspace(0, 1, 60)]
    strokes.append((_wobble(wave, 13, amp * 0.5, step), ease_in_out((lt - 1.2) / 0.35)))

    # draw: dark outline pass for everything, then the colour pass
    lw = max(6, int(W * 0.017))
    ow = lw + 2 * max(2, int(W * 0.005))
    vis = [poly_reveal(s, kk) for s, kk in strokes if kk > 0]
    vis = [pts for pts in vis if len(pts) >= 2]
    wk = ease_out((lt - 0.85) / 0.35) if label is not None else 0
    allp = [p for pts in vis for p in pts]
    if wk > 0:
        allp += [(lx, ly), (lx + label.width, ly + label.height)]
    if not allp:
        return
    xs_ = [p[0] for p in allp]
    ys_ = [p[1] for p in allp]
    ox, oy = int(max(0, min(xs_) - ow)), int(max(0, min(ys_) - ow))
    x1, y1 = int(min(W, max(xs_) + ow + 2)), int(min(H, max(ys_) + ow + 2))
    if x1 <= ox or y1 <= oy:
        return
    canvas = Image.new('RGBA', (x1 - ox, y1 - oy), (0, 0, 0, 0))
    dr = ImageDraw.Draw(canvas)
    for width, colour in ((ow, dark), (lw, col)):
        for pts in vis:
            pts = [(p[0] - ox, p[1] - oy) for p in pts]
            dr.line(pts, fill=colour + (255,), width=width, joint='curve')
            for p in (pts[0], pts[-1]):
                dr.ellipse([p[0] - width / 2, p[1] - width / 2, p[0] + width / 2, p[1] + width / 2],
                           fill=colour + (255,))
    if wk > 0:
        canvas.alpha_composite(label.crop((0, 0, max(1, int(label.width * wk)), label.height)),
                               (int(lx) - ox, int(ly) - oy))
    bbox = canvas.getbbox()
    if bbox:
        bbox = (bbox[0] + ox, bbox[1] + oy, bbox[2] + ox, bbox[3] + oy)
        canvas = canvas.crop((bbox[0] - ox, bbox[1] - oy, bbox[2] - ox, bbox[3] - oy))
        _comp(c, canvas, bbox[0], bbox[1], k_out, mode='guard')


# ---------- 5. headline wall ----------
def _news_card(c, headline, meta, serif, idx):
    W = c.W
    cw = int(W * 0.74)
    pad = int(W * 0.05)
    hf = 'playfair' if serif else 'inter-bold'
    hs = int(W * (0.066 if serif else 0.06))
    lines = wrap(headline, hf, hs, cw - pad * 2)
    if len(lines) > 3:
        lines = lines[:3]
        lines[-1] = lines[-1].rstrip('.,;: ') + '…'
    ms = int(W * 0.032)
    lh = int(hs * 1.2)
    logo = int(ms * 1.5)
    ch = pad + logo + int(ms * 0.9) + lh * len(lines) + int(pad * 0.9)
    im = rounded(cw, ch, int(W * 0.022), fill=(255, 255, 255, 255))
    d = ImageDraw.Draw(im)
    tones = [(214, 64, 52), (40, 96, 200), (30, 30, 30), (226, 130, 30), (40, 150, 90)]
    d.rounded_rectangle([pad, pad, pad + logo, pad + logo], int(logo * 0.25), fill=tones[idx % len(tones)] + (255,))
    ch0 = (meta.strip()[:1] or 'N').upper()
    # draw_text = ImageDraw.text with system-font fallback for emoji and other scripts
    draw_text(im, (pad + logo / 2, pad + logo / 2), ch0, 'inter-black', int(logo * 0.62), (255, 255, 255, 255), 'mm')
    draw_text(im, (pad + logo + int(ms * 0.6), pad + logo / 2), meta, 'inter-semi', ms, (128, 128, 134, 255), 'lm')
    y = pad + logo + int(ms * 0.9)
    for ln in lines:
        draw_text(im, (pad, y), ln, hf, hs, (16, 16, 18, 255))
        y += lh
    return shadowed(im, blur=int(W * 0.016), dy=int(W * 0.01), opacity=130)


def _total_panel(c, shown, lab, fh, bw, bh, accent, big):
    t_im = fit_text(shown, c.W * 0.78, 'inter-black', big, fill=(255, 255, 255))
    panel = rounded(bw, bh, int(c.W * 0.03), fill=accent + (255,))
    y0 = int(c.W * 0.035)
    if lab:
        panel.alpha_composite(lab, ((bw - lab.width) // 2, y0))
        y0 += lab.height + int(c.W * 0.02)
    if t_im.height > fh:
        s = fh / t_im.height
        t_im = t_im.resize((int(t_im.width * s), int(t_im.height * s)), Image.LANCZOS)
    panel.alpha_composite(t_im, ((bw - t_im.width) // 2, y0 + (fh - t_im.height) // 2))
    return shadowed(panel, blur=int(c.W * 0.02), dy=int(c.W * 0.012), opacity=150)


def _fmt_count(prefix, num, dec, commas, suffix, k):
    v = num * k
    s = f'{v:,.{dec}f}' if commas else f'{v:.{dec}f}'
    return prefix + s + suffix


@effect('headline-wall', 'news headline cards pile up behind your head, then an optional total pops in front',
        {'text': 'cards as headline::meta joined by | (placeholder headlines)',
         'total': 'big number that pops in at the end, e.g. 1.2M views (none)',
         'label': 'small label above the total (none)', 'font': 'serif or sans headlines (serif)',
         'color': 'total box colour (red)'})
def fx_headline_wall(c, e):
    d = e.d
    k_out = clamp((d - c.lt) / 0.25)
    if k_out <= 0:
        return
    items = []
    for s in e.list('text'):
        h, _, m = s.partition('::')
        items.append((h.strip() or 'Your headline here', m.strip() or 'source · date'))
    if not items:
        items = [('Your headline here', 'source · date'), ('A second headline goes here', 'source · date'),
                 ('Third headline placeholder', 'source · date'), ('Fourth headline placeholder', 'source · date')]
    items = items[:6]
    n = len(items)
    serif = e.s('font', 'serif').lower() != 'sans'
    cards = cached(e, 'cards', lambda: [_news_card(c, h, m, serif, i) for i, (h, m) in enumerate(items)])

    has_total = e.has('total')
    span = d * (0.5 if has_total else 0.6)
    gap = clamp(span / n, 0.18, 0.55)
    with _clean_mask(c):
        _draw_cards(c, e, cards, gap, k_out)
    if not has_total:
        return
    _draw_total(c, e, n, gap, k_out)


def _draw_cards(c, e, cards, gap, k_out):
    ht = head_top(c)
    xs = [-0.12, 0.12, -0.07, 0.09, -0.13, 0.06]
    fr = [0.0, 1.0, 0.5, 0.22, 0.78, 0.38]
    rs = [-5.5, 4.5, -2.5, 6.0, -4.0, 3.0]
    for i, im in enumerate(cards):
        ti = c.lt - (0.12 + i * gap)
        if ti <= 0:
            continue
        u = ease_out(ti / 0.3)
        ch = im.height
        hw = im.width / 2
        x = clamp(c.W / 2 + xs[i] * c.W, hw - c.W * 0.03, c.W - hw + c.W * 0.03)
        top_y = c.H * 0.035 + ch / 2
        bot_y = max(top_y, ht + c.fw * 0.6 - ch / 2)
        y = lerp(top_y, bot_y, fr[i])
        rot = rs[i] + (1 - u) * 9 * (1 if i % 2 else -1)
        sc = 1.32 - 0.32 * u
        y -= (1 - u) * c.H * 0.03
        if ti >= 0.3:
            fin = cached(e, f'fin{i}', lambda im=im, r=rs[i]: np.asarray(im.rotate(r, Image.BICUBIC, expand=True),
                                                                          np.float32) / 255)
            _comp(c, fin, x - fin.shape[1] / 2, y - fin.shape[0] / 2, k_out, mode='back')
        else:
            _place(c, im, x, y, sc, rot, clamp(ti / 0.08) * k_out, mode='back')


def _draw_total(c, e, n, gap, k_out):
    tt = c.lt - (0.12 + n * gap + 0.15)
    if tt <= 0:
        return
    total = e.s('total')
    m = re.match(r'^(\D*?)(\d[\d,]*\.?\d*)(.*)$', total)
    accent = rgb(e.o.get('color'), (226, 38, 48))
    big = int(c.W * 0.12)
    if m:
        pre, digits, suf = m.groups()
        num = float(digits.replace(',', ''))
        dec = len(digits.split('.')[1]) if '.' in digits else 0
        shown = _fmt_count(pre, num, dec, ',' in digits, suf, ease_out(tt / 0.7))
    else:
        shown = total
    label = e.s('label').upper()

    def box():
        full = fit_text(total, c.W * 0.78, 'inter-black', big, fill=(255, 255, 255))
        lab = text_image(label, 'inter-bold', int(c.W * 0.034), fill=(255, 255, 255), tracking=0.12) if label else None
        bh = full.height + int(c.W * 0.07) + (lab.height + int(c.W * 0.02) if lab else 0)
        bw = max(full.width, lab.width if lab else 0) + int(c.W * 0.12)
        return full.height, lab, bw, bh
    fh, lab, bw, bh = cached(e, 'box', box)
    panel = cached(e, 'panel' + shown, lambda: _total_panel(c, shown, lab, fh, bw, bh, accent, big))
    sc = ease_back(tt / 0.32, 2.4)
    cy = above_head(c, bh, 0.1)
    _place(c, panel, c.W / 2, cy, max(0.02, sc), -2.0, clamp(tt / 0.08) * k_out, mode='guard')
