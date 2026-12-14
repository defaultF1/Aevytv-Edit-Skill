"""Card effects: orbit, carousel-spin, phone-fan, profile-wall, match-cut."""
import math
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from .core import (cached, card, clamp, ease_back, ease_out, effect, fit_text, head_top, lerp, phone_frame, place,
                   rgb, rounded, shadowed, still_images, text_image, to_np)

RED = (224, 49, 47)


# ---------- small helpers ----------
def _out(c, e, fout=0.3):
    """1 while running, falling to 0 over the last fout seconds."""
    return clamp((e.d - c.lt) / fout)


def _comp_pm(c, pm, x, y, alpha=1.0, mode='front'):
    """Composite a premultiplied float RGBA array (h, w, 4) with its top-left at (x, y)."""
    h, w = pm.shape[:2]
    x, y = int(x), int(y)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(c.W, x + w), min(c.H, y + h)
    if x1 <= x0 or y1 <= y0 or alpha <= 0:
        return
    L = pm[y0 - y:y1 - y, x0 - x:x1 - x]
    if mode == 'back':
        k = (1.0 - c.m[y0:y1, x0:x1]) * np.float32(alpha)
    elif mode == 'guard':
        yy, xx = np.ogrid[y0:y1, x0:x1]
        ell = ((xx - c.fx) / (c.fw * 0.62)) ** 2 + ((yy - c.fy) / (c.fw * 0.85)) ** 2
        face = np.clip((1.15 - ell) / 0.3, 0, 1).astype(np.float32)
        k = (1.0 - face * c.m[y0:y1, x0:x1]) * np.float32(alpha)
    else:
        k = None
    dst = c.img[y0:y1, x0:x1]
    if k is None:
        k = np.float32(alpha)
    a = L[..., 3] * k
    inv = 1.0 - a
    for ch in range(3):
        d = dst[..., ch]
        d *= inv
        d += L[..., ch] * k


def _fill_back(c, bg, alpha):
    """Replace the background with bg (float H x W x 3 array or an RGB 0..1 tuple), keeping the person."""
    if alpha <= 0:
        return
    a = (1.0 - np.ascontiguousarray(c.m, np.float32)) * np.float32(alpha)
    a3 = cv2.merge([a, a, a])
    if not c.img.flags['C_CONTIGUOUS'] or c.img.dtype != np.float32:
        c.img = np.ascontiguousarray(c.img, np.float32)
    if isinstance(bg, tuple):
        diff = np.empty_like(c.img)
        diff[:] = np.float32(bg)
        cv2.subtract(diff, c.img, dst=diff)
    else:
        diff = cv2.subtract(bg, c.img)
    cv2.multiply(diff, a3, dst=diff)
    cv2.add(c.img, diff, dst=c.img)


def _place_pm(c, pm, cx, cy, scale=1.0, rot=0.0, alpha=1.0, mode='front', shade=1.0):
    """Draw a premultiplied RGBA array centred on (cx, cy), scaled and rotated (degrees, counter-clockwise)."""
    if scale <= 0.01 or alpha <= 0:
        return
    h, w = pm.shape[:2]
    if abs(scale - 1) < 0.003 and abs(rot) < 0.05 and shade == 1.0:
        _comp_pm(c, pm, int(round(cx - w / 2)), int(round(cy - h / 2)), alpha, mode)
        return
    r = math.radians(rot)
    ca, sa = math.cos(r) * scale, math.sin(r) * scale
    hw, hh = w * abs(ca) / 2 + h * abs(sa) / 2, w * abs(sa) / 2 + h * abs(ca) / 2
    x0, y0 = max(0, int(cx - hw) - 1), max(0, int(cy - hh) - 1)
    x1, y1 = min(c.W, int(cx + hw) + 2), min(c.H, int(cy + hh) + 2)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    # dst = R*S*(src - centre) + (cx, cy), screen y down, rotation counter-clockwise
    M = np.float32([[ca, sa, 0], [-sa, ca, 0]])
    M[0, 2] = cx - x0 - (ca * w / 2 + sa * h / 2)
    M[1, 2] = cy - y0 - (-sa * w / 2 + ca * h / 2)
    out = cv2.warpAffine(pm, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(0, 0, 0, 0))
    if shade != 1.0:
        out[..., :3] *= np.float32(shade)
    _comp_pm(c, out, x0, y0, alpha, mode)


def _warp(c, pm, quad, alpha=1.0, mode='front', shade=1.0):
    """Warp a premultiplied RGBA card onto a screen quad (TL, TR, BR, BL) and composite it."""
    q = np.float32(quad)
    x0, y0 = int(math.floor(q[:, 0].min())), int(math.floor(q[:, 1].min()))
    x1, y1 = int(math.ceil(q[:, 0].max())) + 1, int(math.ceil(q[:, 1].max())) + 1
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(c.W, x1), min(c.H, y1)
    if cx1 - cx0 < 2 or cy1 - cy0 < 2:
        return
    h, w = pm.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(src, q - np.float32([cx0, cy0]))
    out = cv2.warpPerspective(pm, M, (cx1 - cx0, cy1 - cy0), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    if shade != 1.0:
        out[..., :3] *= shade
    _comp_pm(c, out, cx0, cy0, alpha, mode)


def _premul(im):
    a = to_np(im)
    a[..., :3] *= a[..., 3:4]
    return np.ascontiguousarray(a)


def _images(c, e, n):
    return cached(e, 'imgs', lambda: still_images(c, e, n))


def _photo(img, w, h, r, border):
    return card(img, w, h, r, border=border)


def _clean_mask(fn):
    """Run an effect with the person mask cut off just above the head, so stray mask blobs over the head
    (plants, shelves picked up by the matte) don't punch holes in layers drawn behind the person."""
    import functools

    @functools.wraps(fn)
    def run(c, e):
        m0 = c.m
        top = head_top(c) - c.fw * 0.12
        ys = np.arange(c.H, dtype=np.float32)
        ramp = np.clip((ys - top) / max(1.0, c.fw * 0.08), 0, 1)
        c.m = m0 * ramp[:, None]
        try:
            fn(c, e)
        finally:
            c.m = m0
    return run


# ---------- 1. orbit ----------
@effect('orbit', 'photo cards circle your head on a tilted ring: in front below your chin, behind your head at the top',
        {'images': 'folder of images for the cards (frames from the clip)', 'count': 'number of cards, 6-10 (8)',
         'speed': 'turns per second (0.35)', 'tilt': 'ring tilt in degrees (8)'})
@_clean_mask
def fx_orbit(c, e):
    n = int(clamp(round(e.f('count', 8)), 3, 12))
    imgs = _images(c, e, n)
    bw = int(c.W * 0.26)
    bh = int(bw * 1.3)

    def build():
        return [_premul(shadowed(_photo(imgs[i % len(imgs)], bw, bh, bw * 0.1, max(4, int(bw * 0.028))), blur=14,
                                 dy=10, opacity=130)) for i in range(n)]
    cards = cached(e, 'cards', build)

    S = clamp(c.fw, c.W * 0.24, c.W * 0.36)
    fw_card = clamp(S * 0.74, c.W * 0.22, c.W * 0.27)   # front card width in pixels
    fh_card = fw_card * 1.3
    scale_full = fw_card / bw
    cx = c.fx
    cy = c.fy - S * 0.08
    room = min(cx, c.W - cx) - c.W * 0.025 - fw_card * 0.4
    rx = min(max(S * 1.3, c.W * 0.38), room)
    ry = max(S * 0.8, c.fy + c.fw * 0.74 + fh_card / 2 - cy)
    ry = min(ry, c.H * 0.97 - fh_card / 2 - cy)
    tilt = math.radians(e.f('tilt', 8))

    k_in = ease_back(c.lt / 0.5, 1.4)
    out = _out(c, e, 0.35)
    grow = lerp(0.35, 1.0, k_in) * lerp(1.25, 1.0, ease_out(out))
    alpha = clamp(c.lt / 0.18) * out
    spin = 2 * math.pi * e.f('speed', 0.35) * c.lt + (1 - ease_out(c.lt / 0.6)) * -1.2

    items = []
    for i in range(n):
        th = spin + 2 * math.pi * i / n + math.pi / 2
        ex, ey = rx * math.cos(th) * grow, ry * math.sin(th) * grow
        x = cx + ex * math.cos(tilt) - ey * math.sin(tilt)
        y = cy + ex * math.sin(tilt) + ey * math.cos(tilt)
        depth = math.sin(th)                       # +1 near (bottom), -1 far (top)
        items.append((depth, x, y, th, i))
    items.sort()
    for depth, x, y, th, i in items:
        u = (depth + 1) / 2
        sc = scale_full * lerp(0.55, 1.0, u)
        dark = clamp(-depth * 1.3)
        rot = -math.cos(th) * 7 - math.degrees(tilt) * 0.5
        mode = 'back' if depth < -0.12 else 'guard'
        _place_pm(c, cards[i], x, y, sc, rot, alpha, mode, shade=1.0 - dark * 0.42)


# ---------- 2. carousel-spin ----------
@effect('carousel-spin', 'a 3D carousel of tall cards spins around you at chest height and eases to a stop',
        {'images': 'folder of images for the cards (frames from the clip)', 'count': 'number of cards (8)',
         'turns': 'how far it spins before stopping (1.5)'})
@_clean_mask
def fx_carousel_spin(c, e):
    n = int(clamp(round(e.f('count', 8)), 4, 14))
    imgs = _images(c, e, n)
    bw = int(c.W * 0.36)
    hh = 1.5
    bh = int(bw * hh)
    pms = cached(e, 'pm', lambda: [_premul(_photo(imgs[i % len(imgs)], bw, bh, bw * 0.08, max(5, int(bw * 0.03))))
                                   for i in range(n)])
    R, D, H0 = 2.0, 6.0, 3.2
    Wf = clamp(c.fw * 0.95, c.W * 0.31, c.W * 0.35)          # front card width in pixels
    F = Wf * (D - R)
    top_ok = c.fy + c.fw * 0.78
    y_front = min(top_ok + Wf * hh / 2, c.H * 0.985 - Wf * hh / 2)
    cx = lerp(c.fx, c.W / 2, 0.5)

    T = max(0.8, min(e.d * 0.72, e.d - 0.6))
    u = c.lt / T
    steps = max(1, round(e.f('turns', 1.5) * n))
    end = 2 * math.pi * steps / n
    phi = end * (1 - (1 - clamp(u)) ** 3.2)
    pop = ease_back((c.lt - T) / 0.35, 2.0) * _out(c, e, 0.3)
    k_in = ease_out(c.lt / 0.4)
    out = _out(c, e, 0.3)
    alpha = clamp(c.lt / 0.2) * out
    ring = lerp(0.55, 1.0, k_in) * lerp(0.85, 1.0, out)

    def proj(X, Y, Z):
        z = D - Z
        return cx + F * X / z, y_front + F * (Y + H0) / z - F * H0 / (D - R)

    items = []
    for i in range(n):
        a = phi - 2 * math.pi * i / n
        a = (a + math.pi) % (2 * math.pi) - math.pi
        Rr = R * ring
        fwd = pop * 0.45 if i == 0 else 0.0
        X, Z = (Rr + fwd) * math.sin(a), (Rr + fwd) * math.cos(a)
        ux, uz = math.cos(a), -math.sin(a)
        corners = []
        for sx_, sy_ in ((-0.5, -hh / 2), (0.5, -hh / 2), (0.5, hh / 2), (-0.5, hh / 2)):
            corners.append(proj(X + ux * sx_, sy_, Z + uz * sx_))
        items.append((Z, corners, a, i))
    items.sort(key=lambda t: t[0])
    for Z, corners, a, i in items:
        facing = math.cos(a)
        shade = lerp(0.45, 1.0, clamp(facing)) if facing > 0 else 0.45
        if i == 0:
            shade = min(1.0, shade + 0.08 * pop)
        mode = 'back' if Z < -0.05 else 'guard'
        _warp(c, pms[i], corners, alpha, mode, shade)


# ---------- 3. phone-fan ----------
@effect('phone-fan', 'five phones deal one by one into a fan behind your head, with an optional bold headline',
        {'images': 'folder of images for the screens (frames from the clip)',
         'text': 'headline above the fan, lines joined by | (none)', 'color': 'headline colour (white)'})
@_clean_mask
def fx_phone_fan(c, e):
    n = 5
    imgs = _images(c, e, n)
    base = int(c.W * 0.29)
    phones = cached(e, 'ph', lambda: [_premul(shadowed(phone_frame(_upper(imgs[(i + 1) % len(imgs)]), base), 16, 12,
                                                       140)) for i in range(n)])
    lines = [x.upper() for x in e.list('text')]
    head_im = None
    if lines:
        col = rgb(e.o.get('color'), (255, 255, 255))
        head_im = cached(e, 'head', lambda: _headline(lines, c.W * 0.9, int(c.W * 0.135), col))
    top_limit = (c.H * 0.035 + head_im.height * 0.7) if head_im is not None else c.H * 0.05

    pw = clamp(c.fw * 0.85, c.W * 0.25, c.W * 0.29)
    ph = pw * 2.05
    pivot_y = c.fy - c.fw * 0.05
    L = ph * 0.55
    if pivot_y - (L + ph / 2) < top_limit:                         # shrink to fit under the headline
        f = max(0.55, (pivot_y - top_limit) / (L + ph / 2))
        pw, ph, L = pw * f, ph * f, L * f
    spread = 20.0
    amax = math.radians(spread * (n - 1) / 2)
    ext = (L + ph / 2) * math.sin(amax) + pw / 2 * math.cos(amax)    # half-width of the open fan
    margin = c.W * 0.02
    if ext > c.W / 2 - margin:
        f = (c.W / 2 - margin) / ext
        pw, ph, L, ext = pw * f, ph * f, L * f, ext * f
    pivot_x = clamp(c.fx, ext + margin, c.W - ext - margin)
    sc = pw / base
    out = _out(c, e, 0.3)
    for i in range(n):
        slot = i - (n - 1) / 2
        t0 = 0.08 + i * 0.13
        p = clamp((c.lt - t0) / 0.42)
        if p <= 0:
            continue
        rise = ease_out(p)
        ang = slot * spread * ease_back(clamp((p - 0.15) / 0.85), 1.6)
        ang += math.sin(c.lt * 1.8 + i) * 0.8 * clamp(c.lt - 1.2)
        dist = lerp(-ph * 0.9, L, rise)
        drop = (1 - out) * ph * 0.25
        r = math.radians(ang)
        x = pivot_x - math.sin(r) * dist
        y = pivot_y - math.cos(r) * dist + drop
        _place_pm(c, phones[i], x, y, sc * lerp(0.8, 1.0, rise), ang, clamp(p * 3) * out, mode='back')
    if head_im is not None:
        k = ease_back(clamp((c.lt - 0.1) / 0.35), 2.2)
        place(c, head_im, c.W / 2, c.H * 0.035 + head_im.height / 2, lerp(0.6, 1.0, k), 0,
              clamp((c.lt - 0.1) / 0.12) * out, mode='front')


def _upper(img):
    """Crop off the top of tall images so the subject sits in the visible upper half of a phone screen."""
    iw, ih = img.size
    return img.crop((0, int(ih * 0.2), iw, ih)) if ih > iw * 1.3 else img


def _headline(lines, max_w, size, col):
    ims = [fit_text(t, max_w, 'anton', size, fill=col, shadow=10, shadow_alpha=170) for t in lines]
    w = max(i.width for i in ims)
    gap = int(size * 0.02)
    h = sum(i.height for i in ims) + gap * (len(ims) - 1)
    out = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    y = 0
    for i in ims:
        out.alpha_composite(i, ((w - i.width) // 2, y))
        y += i.height + gap
    return out


# ---------- 4. profile-wall ----------
@effect('profile-wall', 'an Instagram-style grid of your images pops in tile by tile on the wall behind you',
        {'images': 'folder of images for the tiles (frames from the clip)', 'rows': 'grid rows, 3 or 4 (4)',
         'count': 'a number to count up to in a pill at the bottom, e.g. 120000 or 1.2M (no counter)',
         'label': 'word after the number (views)', 'dark': '1 for a black page instead of white (0)'})
@_clean_mask
def fx_profile_wall(c, e):
    rows = int(clamp(round(e.f('rows', 4)), 2, 5))
    cols = 3
    n = rows * cols
    imgs = _images(c, e, n)
    g = max(4, int(c.W * 0.008))
    m = int(c.W * 0.012)
    tw = (c.W - 2 * m - (cols - 1) * g) // cols
    th = int(min(tw * 1.25, (c.H * 0.94 - (rows - 1) * g) / rows))
    gy = (c.H - (rows * th + (rows - 1) * g)) // 2
    tiles = cached(e, 'tiles', lambda: [_premul(_photo(imgs[i % len(imgs)], tw, th, max(2, tw * 0.02), 0))
                                         for i in range(n)])
    order = cached(e, 'order', lambda: random.Random(7).sample(range(n), n))
    dark = e.f('dark', 0) > 0.5
    out = _out(c, e, 0.3)
    bgk = ease_out(c.lt / 0.25) * out
    stagger = min(0.11, max(0.04, (e.d * 0.4) / n))
    prog = [(c.lt - 0.1 - rank * stagger) / 0.32 for rank in range(n)]
    settled = sum(1 for p in prog if p >= 1)

    def pos(idx):
        r_, c_ = divmod(idx, cols)
        return m + c_ * (tw + g), gy + r_ * (th + g)

    def build_wall():
        # the page with every settled tile already on it: one full-frame layer instead of many small ones
        wall = np.empty((c.H, c.W, 3), np.float32)
        wall[:] = np.float32(0.04 if dark else 0.97)
        for idx in order[:settled]:
            x, y = pos(idx)
            t = tiles[idx]
            reg = wall[y:y + th, x:x + tw]
            reg *= 1 - t[..., 3:4]
            reg += t[..., :3]
        return wall
    if e.cache.get('wall_n') != settled:
        e.cache['wall'] = build_wall()
        e.cache['wall_n'] = settled
    _fill_back(c, e.cache['wall'], bgk)
    for rank, idx in enumerate(order):
        p = prog[rank]
        if p <= 0 or p >= 1:
            continue
        x, y = pos(idx)
        s = lerp(0.5, 1.0, ease_back(p, 2.6))
        _place_pm(c, tiles[idx], x + tw / 2, y + th / 2, s, 0, clamp(p * 2.5) * out, mode='back')
    if e.has('count'):
        target, fmt = _parse_count(e.s('count'))
        label = e.s('label', 'views')
        t0 = 0.35
        k = ease_back(clamp((c.lt - t0) / 0.35), 2.0)
        if k <= 0:
            return
        tick = ease_out(clamp((c.lt - t0 - 0.1) / 1.4)) ** 0.9
        val = fmt(target * tick) if tick < 1 else fmt(target, final=True)
        size = int(c.W * 0.1)
        final_s = fmt(target, final=True)

        def pill_w():
            # digits differ in width (a 4 is wider than a 9): size the slot for the widest digit in every place
            texts = [final_s] + [fmt(min(target * 0.999, x)) for x in (999, 999999, 999999999)]
            return max(text_image(''.join(dg if ch.isdigit() else ch for ch in t_), 'inter-black', size).width
                       for t_ in texts for dg in '0123456789') + int(size * 0.04)
        widest = cached(e, 'pillw', pill_w)
        num = text_image(val, 'inter-black', size, fill=(17, 17, 17))
        lab = cached(e, 'lab', lambda: text_image(label, 'inter-bold', int(size * 0.55), fill=(110, 110, 115))
                     if label else None)
        ph_ = int(size * 1.55)
        lw = (lab.width + int(size * 0.3)) if lab is not None else 0
        pw_ = int(widest + lw + size * 1.0)
        pill = cached(e, 'pill', lambda: shadowed(rounded(pw_, ph_, ph_ // 2, fill=(255, 255, 255, 250)), 20, 10, 120))
        im = pill.copy()
        off = (pill.width - pw_) // 2
        x = off + int(size * 0.5) + max(0, widest - num.width)
        im.alpha_composite(num, (x, off + (ph_ - num.height) // 2 - int(size * 0.02)))
        if lab is not None:
            im.alpha_composite(lab, (off + int(size * 0.5) + widest + int(size * 0.3),
                                     off + (ph_ - lab.height) // 2 + int(size * 0.08)))
        fit = min(1.0, c.W * 0.92 / pw_)               # a very long number still has to fit in the frame
        place(c, im, c.W / 2, c.H * 0.875, lerp(0.4, 1.0, k) * fit, 0, clamp((c.lt - t0) / 0.1) * out)


def _parse_count(s):
    """Split a count such as 1.2M, $3.4M, 59%, 12,500 or 10K+ into (target, fmt). fmt(v) is the text shown while
    counting up; fmt(v, final=True) is the text it ends on: the user's own (plain whole numbers get commas)."""
    import re
    s = ' '.join(s.split())
    m = re.match(r'^(\D*?)(\d[\d,]*(?:\.\d+)?)(\s*)([kKmMbB](?![A-Za-z]))?(.*)$', s)
    if not m:
        return 0.0, lambda v, final=False: s            # no number in it: just show the text
    pre, digits, sp, suf, post = m.group(1), m.group(2), m.group(3), m.group(4) or '', m.group(5)
    num = float(digits.replace(',', ''))
    dec = len(digits.split('.')[1]) if '.' in digits else 0
    unit = {'k': 1e3, 'm': 1e6, 'b': 1e9}.get(suf.lower(), 1.0)
    commas = ',' in digits or (dec == 0 and not suf)
    if not suf:
        sp, post = '', sp + post

    def number(x, d):
        return f'{x:,.{d}f}' if commas else f'{x:.{d}f}'
    final_s = s if ',' in digits or not commas else pre + number(num, 0) + post

    def fmt(v, final=False):
        if final:
            return final_s
        if v >= unit or not suf:
            return pre + number(v / unit, dec) + sp + suf + post
        # below the target's unit, count like a real counter (0, 850, 12K, 640K ...) instead of 0.0M
        for u_name, u in (('M', 1e6), ('K', 1e3)):
            if u < unit and v >= u:
                return pre + f'{int(v // u)}' + sp + (u_name if suf.isupper() else u_name.lower()) + post
        return pre + f'{int(v)}' + post
    return num * unit, fmt


# ---------- 5. match-cut ----------
PAGE_STYLES = [
    # paper, ink (bars), word colour, word font
    ((244, 239, 228), (150, 144, 134), (20, 20, 20), 'playfair-black'),
    ((16, 16, 18), (78, 78, 84), (255, 255, 255), 'anton'),
    ((255, 255, 255), (178, 178, 184), (17, 17, 17), 'inter-black'),
    ((236, 238, 242), (176, 182, 192), (25, 30, 40), 'black'),
    ((255, 214, 10), (40, 36, 20), (17, 17, 17), 'anton'),
    ((28, 58, 160), (120, 146, 220), (255, 255, 255), 'mono-bold'),
    ((226, 220, 204), (120, 114, 100), (30, 26, 20), 'serif-italic'),
    ((14, 18, 24), (52, 70, 64), (120, 255, 170), 'dot'),
]


@effect('match-cut', 'pages flash behind you in rapid cuts while one word stays locked in a red box behind your head',
        {'text': 'the locked word (CLAUDE)', 'cut': 'seconds per page (0.12)',
         'images': 'folder of images to use as the pages (generated typographic pages)'})
@_clean_mask
def fx_match_cut(c, e):
    word = (e.s('text', 'CLAUDE') or 'CLAUDE').upper()
    use_imgs = e.has('images')
    if use_imgs:
        pages = cached(e, 'pages', lambda: [_cover(im, c.W, c.H) for im in still_images(c, e, 6)])
        styles = [((255, 255, 255), None, (17, 17, 17), f) for f in ('anton', 'inter-black', 'playfair-black')]
    else:
        stills = list(c.stills) or [Image.new('RGB', (360, 640), (90, 90, 90))]
        pages = cached(e, 'pages', lambda: [_page(i, c.W, c.H, stills) for i in range(len(PAGE_STYLES))])
        styles = PAGE_STYLES
    cut = max(0.04, e.f('cut', 0.12))
    k = int(c.lt / cut)
    idx = (k * 3) % len(pages)
    sty = styles[idx % len(styles)]
    out = _out(c, e, 0.2)
    a = clamp(c.lt / 0.08) * out
    bg = pages[idx].astype(np.float32)
    bg *= np.float32(1 / 255.0)
    _fill_back(c, bg, a)

    bw, bh = int(c.W * 0.74), int(c.W * 0.215)
    lw = max(6, int(c.W * 0.011))
    bx = clamp(c.fx, bw / 2 + c.W * 0.04, c.W - bw / 2 - c.W * 0.04)
    by = max(bh / 2 + c.H * 0.03, head_top(c) - bh * 0.28)
    key = ('box', idx % len(styles))

    def build_box():
        paper, _, wcol, fnt = sty
        im = Image.new('RGBA', (bw, bh), (0, 0, 0, 0))
        ImageDraw.Draw(im).rectangle([0, 0, bw - 1, bh - 1], fill=tuple(paper) + (255,), outline=RED + (255,),
                                     width=lw)
        t = fit_text(word, bw * 0.84, fnt, int(bh * 0.8), fill=wcol)
        if t.height > bh * 0.66:
            s = bh * 0.66 / t.height
            t = t.resize((max(1, int(t.width * s)), max(1, int(t.height * s))), Image.LANCZOS)
        im.alpha_composite(t, ((bw - t.width) // 2, (bh - t.height) // 2))
        return im
    box = cached(e, key, build_box)
    place(c, box, bx, by, 1.0, 0, a, mode='back')


def _cover(img, W, H):
    iw, ih = img.size
    s = max(W / iw, H / ih)
    im = img.resize((int(iw * s) + 1, int(ih * s) + 1), Image.BILINEAR)
    l, t = (im.width - W) // 2, (im.height - H) // 2
    return np.asarray(im.crop((l, t, l + W, t + H)).convert('RGB'), np.uint8)


def _bars(d, x, y, w, h, lh, col, rng, thick=0.42):
    """Fill a box with grey bars standing in for body text."""
    yy = y
    while yy + lh <= y + h:
        if rng.random() < 0.09:
            yy += lh * 0.8
            continue
        ww = w if rng.random() > 0.22 else w * rng.uniform(0.35, 0.85)
        d.rounded_rectangle([x, yy, x + ww, yy + lh * thick], radius=int(lh * thick / 2), fill=col)
        yy += lh


def _pic(page, img, x, y, w, h, mono=False, dim=1.0, k=0):
    iw, ih = img.size
    if iw < ih:     # clip frame: use a strip from one edge (background, not the person) so faces aren't doubled
        x0 = 0 if k % 2 == 0 else int(iw * 0.66)
        img = img.crop((x0, int(ih * 0.05), x0 + int(iw * 0.34), int(ih * 0.6)))
    im = card(img, w, h, 0).convert('RGB')
    if mono:
        im = ImageOps.grayscale(im).convert('RGB')
    if dim != 1.0:
        im = ImageEnhance.Brightness(im).enhance(dim)
    page.paste(im, (int(x), int(y)))


def _page(i, W, H, stills):
    paper, ink, _, _ = PAGE_STYLES[i]
    rng = random.Random(100 + i)
    page = Image.new('RGB', (W, H), paper)
    d = ImageDraw.Draw(page)
    u = W / 1080.0
    st = lambda j: stills[(i * 3 + j) % len(stills)]  # noqa: E731
    darker = tuple(max(0, int(v * 0.55)) for v in ink)
    if i == 0:      # broadsheet newspaper
        d.rectangle([60 * u, 90 * u, W - 60 * u, 200 * u], fill=darker)
        d.line([60 * u, 225 * u, W - 60 * u, 225 * u], fill=darker, width=int(6 * u))
        d.line([60 * u, 240 * u, W - 60 * u, 240 * u], fill=darker, width=int(2 * u))
        _pic(page, st(0), 60 * u, 700 * u, 620 * u, 520 * u, mono=True, k=0)
        colw = (W - 120 * u - 60 * u) / 3
        for k in range(3):
            x = 60 * u + k * (colw + 30 * u)
            if k < 2:
                _bars(d, x, 270 * u, colw, 400 * u, 34 * u, ink, rng)
                _bars(d, x, 1250 * u, colw, 600 * u, 34 * u, ink, rng)
            else:
                _bars(d, x, 270 * u, colw, 1580 * u, 34 * u, ink, rng)
        for k in range(1, 3):
            x = 60 * u + k * (colw + 30 * u) - 15 * u
            d.line([x, 270 * u, x, 1850 * u], fill=ink, width=int(2 * u))
    elif i == 1:    # dark magazine
        _pic(page, st(1), 0, 0, W, int(H * 0.42), dim=0.55, k=1)
        d.rectangle([70 * u, 880 * u, 900 * u, 960 * u], fill=(120, 120, 128))
        d.rectangle([70 * u, 990 * u, 700 * u, 1070 * u], fill=(120, 120, 128))
        _bars(d, 70 * u, 1130 * u, 440 * u, 720 * u, 38 * u, ink, rng)
        _bars(d, 570 * u, 1130 * u, 440 * u, 720 * u, 38 * u, ink, rng)
    elif i == 2:    # minimal swiss
        d.rectangle([90 * u, 120 * u, 160 * u, 190 * u], fill=(61, 139, 255))
        d.line([90 * u, 260 * u, W - 90 * u, 260 * u], fill=(20, 20, 20), width=int(4 * u))
        _bars(d, 380 * u, 320 * u, 610 * u, 1450 * u, 46 * u, ink, rng, 0.36)
        _bars(d, 90 * u, 320 * u, 220 * u, 300 * u, 30 * u, (210, 210, 214), rng, 0.4)
        d.rectangle([90 * u, 1790 * u, 200 * u, 1815 * u], fill=(20, 20, 20))
    elif i == 3:    # web article
        d.rectangle([0, 0, W, 130 * u], fill=(255, 255, 255))
        d.ellipse([40 * u, 35 * u, 100 * u, 95 * u], fill=(200, 205, 215))
        for k in range(4):
            d.rounded_rectangle([W - (180 + k * 170) * u, 50 * u, W - (60 + k * 170) * u, 80 * u], 15 * u,
                                fill=(214, 218, 226))
        d.rounded_rectangle([40 * u, 170 * u, W - 40 * u, 1880 * u], 30 * u, fill=(255, 255, 255))
        _pic(page, st(2), 80 * u, 210 * u, W - 160 * u, 560 * u)
        _bars(d, 80 * u, 820 * u, W - 160 * u, 520 * u, 40 * u, ink, rng)
        for k in range(3):
            x = 80 * u + k * 315 * u
            _pic(page, st(3 + k), x, 1400 * u, 290 * u, 220 * u, k=k)
            _bars(d, x, 1650 * u, 290 * u, 200 * u, 34 * u, ink, rng)
    elif i == 4:    # yellow poster
        d.rectangle([60 * u, 60 * u, W - 60 * u, H - 60 * u], outline=(17, 17, 17), width=int(10 * u))
        d.rectangle([110 * u, 120 * u, 980 * u, 300 * u], fill=(17, 17, 17))
        d.rectangle([110 * u, 330 * u, 760 * u, 420 * u], fill=(17, 17, 17))
        _bars(d, 110 * u, 1100 * u, 860 * u, 600 * u, 52 * u, ink, rng, 0.5)
        d.ellipse([760 * u, 1560 * u, 960 * u, 1760 * u], fill=(17, 17, 17))
    elif i == 5:    # blueprint grid
        for x in range(0, W, int(60 * u)):
            d.line([x, 0, x, H], fill=(48, 80, 178), width=1)
        for y in range(0, H, int(60 * u)):
            d.line([0, y, W, y], fill=(48, 80, 178), width=1)
        d.rectangle([80 * u, 140 * u, 600 * u, 200 * u], fill=(230, 236, 255))
        _bars(d, 80 * u, 1000 * u, 420 * u, 820 * u, 40 * u, ink, rng)
        d.rectangle([560 * u, 1000 * u, 1000 * u, 1440 * u], outline=(230, 236, 255), width=int(4 * u))
        d.line([560 * u, 1000 * u, 1000 * u, 1440 * u], fill=(230, 236, 255), width=int(3 * u))
        d.line([1000 * u, 1000 * u, 560 * u, 1440 * u], fill=(230, 236, 255), width=int(3 * u))
        _bars(d, 560 * u, 1500 * u, 440 * u, 320 * u, 40 * u, ink, rng)
    elif i == 6:    # halftone newsprint
        for y in range(0, H, int(14 * u)):
            for x in range((y // int(14 * u)) % 2 * int(7 * u), W, int(14 * u)):
                d.point((x, y), fill=(205, 198, 180))
        d.rectangle([70 * u, 110 * u, W - 70 * u, 160 * u], fill=darker)
        _pic(page, st(4), 70 * u, 1000 * u, 940 * u, 480 * u, mono=True, dim=0.9)
        _bars(d, 70 * u, 220 * u, 450 * u, 260 * u, 36 * u, ink, rng)
        _bars(d, 560 * u, 220 * u, 450 * u, 260 * u, 36 * u, ink, rng)
        _bars(d, 70 * u, 1520 * u, 450 * u, 330 * u, 36 * u, ink, rng)
        _bars(d, 560 * u, 1520 * u, 450 * u, 330 * u, 36 * u, ink, rng)
    else:           # terminal
        y = 120 * u
        while y < H - 80 * u:
            d.rectangle([50 * u, y, 90 * u, y + 14 * u], fill=(40, 52, 50))
            ind = rng.choice([0, 0, 40, 80, 120]) * u
            ww = rng.uniform(150, 760) * u
            d.rounded_rectangle([130 * u + ind, y, 130 * u + ind + ww, y + 14 * u], 7 * u,
                                fill=ink if rng.random() > 0.15 else (70, 120, 100))
            y += 40 * u
    return np.asarray(page, np.uint8)
