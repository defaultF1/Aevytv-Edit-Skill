"""Light, camera and colour effects: spotlight, locked-on, swipe."""
import math

import numpy as np
from PIL import Image, ImageDraw

from .core import (camera, cached, clamp, comp, ease_in_out, ease_out, effect, envelope, glow, grade, place, rgb,
                   text_image, fit_text, head_top)


@effect('spotlight', 'the room goes dark and you stay lit, with an optional glowing word behind you',
        {'text': 'a glowing word behind your head (none by default)', 'color': 'glow colour (coral)',
         'strength': 'how dark the room gets, 0-1 (0.8)'})
def fx_spotlight(c, e):
    k = ease_out(c.lt / 0.45) * clamp((e.d - c.lt) / 0.3)
    strength = clamp(e.f('strength', 0.8), 0, 1) * k
    if strength <= 0:
        return
    # dark room with a soft pool of light around the face
    yy, xx = np.ogrid[0:c.H, 0:c.W]
    r = np.sqrt(((xx - c.fx) / (c.W * 0.42)) ** 2 + ((yy - (c.fy + c.fw * 0.8)) / (c.H * 0.36)) ** 2)
    pool = np.clip(1.1 - r, 0, 1).astype(np.float32) ** 1.5
    dim = (1 - strength * (1 - pool * 0.4))[..., None]
    bg = c.img * dim
    a = (1 - c.m)[..., None]
    c.img = c.img * (1 - a) + bg * a
    # light on the person
    c.img = np.clip(c.img * (1 + 0.08 * k * c.m[..., None]), 0, 1)
    word = e.s('text').upper()
    if word:
        col = rgb(e.o.get('color'), (255, 122, 92))
        im = cached(e, 'w', lambda: glow(fit_text(word, c.W * 0.86, 'serif-italic', int(c.W * 0.26), fill=col),
                                         int(c.W * 0.02), 1.6))
        flick = 1.0 if c.lt > 0.9 else (0.0 if int(c.lt * 14) % 3 == 0 else 1.0) * clamp((c.lt - 0.35) / 0.1)
        place(c, im, c.W / 2, max(im.height * 0.6, head_top(c) + c.fw * 0.2), 1.0, 0, flick * k, mode='back')


@effect('locked-on', 'corner brackets snap onto your face and the camera follows you',
        {'text': 'small tag under the brackets (none by default)', 'zoom': 'camera zoom (1.3)',
         'color': 'bracket colour (white)'})
def fx_locked_on(c, e):
    k = ease_in_out(c.lt / 0.5) * clamp((e.d - c.lt) / 0.35)
    camera(c, 1 + (min(e.f('zoom', 1.3), 2.0) - 1) * k, c.fx, c.fy)
    snap = ease_out((c.lt - 0.15) / 0.25)
    if snap <= 0:
        return
    col = rgb(e.o.get('color'), (255, 255, 255))
    half = c.fw * (0.95 + 1.2 * (1 - snap))
    hw, hh = half, half * 1.2
    cx, cy = c.fx, c.fy - c.fw * 0.05
    ln = c.fw * 0.28
    w = max(4, int(c.W * 0.007))
    size = (int(hw * 2 + w * 4), int(hh * 2 + w * 4))
    im = Image.new('RGBA', size, (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    ox, oy = w * 2, w * 2
    x0, y0, x1, y1 = ox, oy, ox + hw * 2, oy + hh * 2
    a = int(255 * clamp((e.d - c.lt) / 0.25))
    for (px, py, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([(px, py), (px + dx * ln, py)], fill=col + (a,), width=w)
        d.line([(px, py), (px, py + dy * ln)], fill=col + (a,), width=w)
    # tiny centre crosshair blink
    if int(c.lt * 6) % 2 == 0:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        d.line([(mx - ln * 0.25, my), (mx + ln * 0.25, my)], fill=col + (a // 2,), width=max(2, w // 2))
    comp(c, im, cx - size[0] / 2, cy - size[1] / 2, 1.0, mode='front')
    tag = e.s('text')
    if tag:
        t = cached(e, 'tag', lambda: text_image(tag.upper(), 'mono-bold', int(c.W * 0.032), fill=(17, 17, 17)))
        pill = Image.new('RGBA', (t.width + 28, t.height + 18), col + (240,))
        pill.alpha_composite(t, (14, 9))
        place(c, pill, cx, cy + hh + pill.height * 0.9, 1.0, 0, snap, mode='front')


@effect('swipe', 'a before-and-after slider sweeps across you, revealing a new look',
        {'grade': 'the "after" look: vivid, mono, warm, cool, moody, film (vivid)',
         'before': 'label for the left side (BEFORE)', 'after': 'label for the right side (AFTER)'})
def fx_swipe(c, e):
    look = e.s('grade', 'vivid').lower()
    after = grade(c.img, look)
    # handle sweeps right to left, pauses in the middle, then finishes
    u = c.lt / e.d
    if u < 0.35:
        p = 1 - 0.5 * ease_in_out(u / 0.35)
    elif u < 0.6:
        p = 0.5 + 0.03 * math.sin((u - 0.35) * 25)
    else:
        p = 0.5 - 0.5 * ease_in_out((u - 0.6) / 0.4)
    x = int(c.W * p)
    out = c.img.copy()
    out[:, x:] = after[:, x:]
    c.img = out
    lw = max(4, int(c.W * 0.006))
    c.img[:, max(0, x - lw // 2):min(c.W, x + lw // 2)] = 1.0
    knob = cached(e, 'knob', lambda: _knob(int(c.W * 0.11)))
    place(c, knob, x, c.H * 0.62, 1.0, 0, 1.0)
    env = envelope(c, e, 0.15, 0.2)
    for lab, side in ((e.s('before', 'BEFORE'), -1), (e.s('after', 'AFTER'), 1)):
        t = cached(e, 'lab' + lab, lambda lab=lab: _pill_label(lab, c))
        lx = x - c.W * 0.04 - t.width / 2 if side < 0 else x + c.W * 0.04 + t.width / 2
        if (side < 0 and x > t.width + c.W * 0.06) or (side > 0 and x < c.W - t.width - c.W * 0.06):
            place(c, t, lx, c.H * 0.12, 1.0, 0, env)


def _knob(s):
    im = Image.new('RGBA', (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([2, 2, s - 3, s - 3], fill=(255, 255, 255, 255))
    m = s / 2
    a = s * 0.16
    d.polygon([(m - a * 0.4, m - a), (m - a * 1.6, m), (m - a * 0.4, m + a)], fill=(30, 30, 30, 255))
    d.polygon([(m + a * 0.4, m - a), (m + a * 1.6, m), (m + a * 0.4, m + a)], fill=(30, 30, 30, 255))
    return im


def _pill_label(text, c):
    t = text_image(text.upper(), 'inter-bold', int(c.W * 0.034), fill=(255, 255, 255), tracking=0.08)
    pad_x, pad_y = int(t.height * 0.9), int(t.height * 0.55)
    im = Image.new('RGBA', (t.width + pad_x * 2, t.height + pad_y * 2), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([0, 0, im.width - 1, im.height - 1], im.height // 2, fill=(0, 0, 0, 150))
    im.alpha_composite(t, (pad_x, pad_y))
    return im
