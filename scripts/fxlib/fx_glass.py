"""Glass UI effects: glass-widgets, liquid-glass-graph, apple-toggles."""
import math
import re
import zlib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .core import (above_head, cached, clamp, comp, ease_back, ease_in_out, ease_out, effect, envelope, fit_text,
                   glass, head_top, lerp, place, rounded, shadowed, text_image, check_circle)

ORANGE = (217, 119, 87)
GREEN = (52, 199, 89)


# ---------- small helpers (shared with fx_lists) ----------
def burst(size, rgb_=ORANGE, rays=12):
    """An original radial burst mark: rounded rays of alternating length around a centre."""
    s = int(size) * 3
    im = Image.new('RGBA', (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    m = s / 2
    w = s * 0.085
    for i in range(rays):
        a = i * 2 * math.pi / rays + 0.13
        r0, r1 = s * 0.10, s * (0.47 if i % 2 == 0 else 0.36)
        p0 = (m + math.cos(a) * r0, m + math.sin(a) * r0)
        p1 = (m + math.cos(a) * r1, m + math.sin(a) * r1)
        d.line([p0, p1], fill=rgb_ + (255,), width=int(w))
        for (px, py) in (p1,):
            d.ellipse([px - w / 2, py - w / 2, px + w / 2, py + w / 2], fill=rgb_ + (255,))
    d.ellipse([m - s * 0.13, m - s * 0.13, m + s * 0.13, m + s * 0.13], fill=rgb_ + (255,))
    return im.resize((int(size), int(size)), Image.LANCZOS)


def pop(lt, t0, dur=0.32):
    """0..1 pop-in progress (with overshoot via ease_back when used for scale)."""
    return clamp((lt - t0) / dur)


def out_k(c, e, fout=0.25):
    return clamp((e.d - c.lt) / fout)


def aa_rounded(w, h, r, fill, ss=3):
    """Anti-aliased rounded rectangle (drawn big then downsampled)."""
    big = rounded(w * ss, h * ss, r * ss, fill=fill)
    return big.resize((int(w), int(h)), Image.LANCZOS)


def parse_num(s):
    """'$1.2M' -> ('$', 1.2, 1, 'M', commas). Returns None if there is no number."""
    s = str(s).strip()
    m = re.search(r'-?\d[\d,]*(?:\.\d+)?', s)
    if not m:
        return None
    raw = m.group(0)
    commas = ',' in raw
    num = float(raw.replace(',', ''))
    dec = len(raw.split('.')[1]) if '.' in raw else 0
    return s[:m.start()], num, dec, s[m.end():], commas


def fmt_num(pre, v, dec, suf, commas):
    body = f'{v:,.{dec}f}' if commas else f'{v:.{dec}f}'
    return f'{pre}{body}{suf}'


def person_mask(c, x0, y0, x1, y1):
    """The person mask for a region, ignoring stray blobs well above the head (the tracker sometimes leaves a
    ghost there, which would wrongly hide 'back' layers)."""
    m = c.m[y0:y1, x0:x1]
    top = head_top(c) - c.H * 0.035
    yy = np.arange(y0, y1, dtype=np.float32)
    gate = np.clip((yy - top) / (c.H * 0.025), 0, 1)[:, None]
    return m * gate


def put(c, im, cx, cy, scale=1.0, rot=0.0, alpha=1.0, mode='front'):
    """Like core.place, but 'back' uses person_mask so ghost blobs above the head do not hide the layer."""
    if mode != 'back':
        place(c, im, cx, cy, scale, rot, alpha, mode)
        return
    if im is None or scale <= 0.01 or alpha <= 0:
        return
    if abs(scale - 1) > 0.004:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BILINEAR)
    if abs(rot) > 0.05:
        im = im.rotate(rot, Image.BICUBIC, expand=True)
    L = np.asarray(im, np.float32) / 255.0
    h, w = L.shape[:2]
    x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(c.W, x + w), min(c.H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    L = L[y0 - y:y1 - y, x0 - x:x1 - x]
    a = L[..., 3:4] * alpha * (1 - person_mask(c, x0, y0, x1, y1)[..., None])
    dst = c.img[y0:y1, x0:x1]
    dst[:] = dst * (1 - a) + L[..., :3] * a


def glass_panel(c, w, h, r, cx, cy, overlay=None, k=1.0, alpha=1.0, mode='front', **gkw):
    """Frosted glass sampled at (cx, cy), with an overlay, popped in by k (0..1)."""
    if k <= 0 or alpha <= 0:
        return
    g = glass(c, w, h, r, cx, cy, **gkw)
    if overlay is not None:
        g.alpha_composite(overlay)
    s = 0.6 + 0.4 * ease_back(k, 2.2)
    put(c, g, cx, cy, s, 0, alpha * clamp(k * 2.5), mode=mode)


# ---------- 1. glass-widgets ----------
@effect('glass-widgets', 'frosted glass widgets float around your head: a big word, a render bar and an edited-by pill',
        {'text': 'big word on the main tile (/effects)', 'label': 'small label above the big word (Claude)',
         'name': 'adds a profile card with this name (none)', 'handle': 'handle under the name on the profile card (none)',
         'pill': 'pill under your chin (Edited by Claude)', 'status': 'title of the progress card (Rendering)'})
def fx_glass_widgets(c, e):
    W, H = c.W, c.H
    ko = out_k(c, e, 0.25)
    if ko <= 0:
        return
    m = W * 0.045
    ht = head_top(c)
    wA, hA = int(W * 0.46), int(H * 0.11)
    wB = hB = int(W * 0.21)
    wC, hC = int(W * 0.44), int(H * 0.085)
    wD, hD = int(W * 0.40), int(H * 0.075)
    topA = ht - H * 0.255
    shift = max(0.0, H * 0.04 - topA)
    rows = {
        'A': (m + wA / 2, topA + hA / 2 + shift),
        'C': (W - m - wC / 2, topA + H * 0.045 + hC / 2 + shift),
    }
    rows['B'] = (m + wB / 2 + W * 0.05, rows['A'][1] + hA / 2 + H * 0.018 + hB / 2)
    rows['D'] = (W - m - wD / 2 - W * 0.02, rows['C'][1] + hC / 2 + H * 0.018 + hD / 2)
    gk = dict(tint=(255, 255, 255), tint_a=0.16, dark=0.3, border=0.85)
    order = ['A', 'C', 'B', 'D']
    for i, key in enumerate(order):
        k = pop(c.lt, 0.05 + i * 0.12, 0.34)
        if k <= 0:
            continue
        cx, cy = rows[key]
        cy += math.sin(c.lt * 1.9 + i * 1.7) * H * 0.005
        cx += math.cos(c.lt * 1.3 + i * 2.1) * W * 0.003
        if key == 'A':
            ov = cached(e, 'A', lambda: _tile_word(e, wA, hA, W))
            glass_panel(c, wA, hA, W * 0.05, cx, cy, ov, k, ko, 'back', **gk)
        elif key == 'B':
            ov = Image.new('RGBA', (wB, hB), (0, 0, 0, 0))
            b = cached(e, 'B', lambda: burst(int(wB * 0.56)))
            b = b.rotate(-c.lt * 40, Image.BICUBIC)
            ov.alpha_composite(b, ((wB - b.width) // 2, (hB - b.height) // 2))
            glass_panel(c, wB, hB, W * 0.05, cx, cy, ov, k, ko, 'back', **gk)
        elif key == 'C':
            p = ease_in_out((c.lt - 0.4) / max(0.5, e.d - 1.2))
            ov = _progress_card(e, wC, hC, W, p)
            glass_panel(c, wC, hC, W * 0.045, cx, cy, ov, k, ko, 'back', **gk)
        else:
            if e.has('name'):
                ov = cached(e, 'D', lambda: _profile(c, e, wD, hD, W))
            else:
                ov = _wave(e, wD, hD, W, c.lt)
            glass_panel(c, wD, hD, W * 0.045, cx, cy, ov, k, ko, 'back', **gk)
    # the pill under the chin, in front
    k = pop(c.lt, 0.55, 0.34)
    if k > 0:
        ov = cached(e, 'E', lambda: _pill(e, W))
        pw, ph = ov.size
        cy = c.fy + c.fw * 0.62 + ph / 2
        cy = min(cy, H * 0.9)
        glass_panel(c, pw, ph, ph / 2, c.fx, cy + math.sin(c.lt * 2.2) * H * 0.003, ov, k, ko, 'front',
                    tint=(255, 255, 255), tint_a=0.15, dark=0.38, border=0.9)


def _tile_word(e, w, h, W):
    ov = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    lab = text_image(e.s('label', 'Claude'), 'inter-semi', int(W * 0.03), fill=(255, 255, 255), alpha=215)
    word = fit_text(e.s('text', '/effects'), w * 0.84, 'inter-black', int(h * 0.5), fill=(255, 255, 255),
                    shadow=3, shadow_alpha=90)
    pad = int(w * 0.08)
    dot = burst(lab.height + 6)
    ov.alpha_composite(dot, (pad, int(h * 0.15)))
    ov.alpha_composite(lab, (pad + dot.width + 10, int(h * 0.15) + (dot.height - lab.height) // 2))
    ov.alpha_composite(word, (pad - 2, int(h * 0.9) - word.height))
    return ov


def _progress_card(e, w, h, W, p):
    key = ('C', int(p * 100))
    if key in e.cache:
        return e.cache[key]
    ov = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    pad = int(w * 0.08)
    done = p >= 0.999
    title = e.s('status', 'Rendering') if not done else 'Done'
    t = text_image(title, 'inter-bold', int(W * 0.04), fill=(255, 255, 255))
    ov.alpha_composite(t, (pad, int(h * 0.2)))
    if done:
        ck = check_circle(int(t.height * 1.15), 1.0)
        ov.alpha_composite(ck, (w - pad - ck.width, int(h * 0.2) + (t.height - ck.height) // 2))
    else:
        pc = text_image(f'{int(p * 100)}%', 'mono-bold', int(W * 0.036), fill=(255, 255, 255), alpha=230)
        ov.alpha_composite(pc, (w - pad - pc.width, int(h * 0.2) + (t.height - pc.height) // 2))
    bh = int(h * 0.16)
    by = int(h * 0.66)
    bw = w - pad * 2
    track = aa_rounded(bw, bh, bh / 2, (255, 255, 255, 70))
    ov.alpha_composite(track, (pad, by))
    fw = int(bw * p)
    if fw > bh:
        fill = aa_rounded(fw, bh, bh / 2, (GREEN if done else ORANGE) + (255,))
        ov.alpha_composite(fill, (pad, by))
    if len(e.cache) > 400:
        for k_ in [k_ for k_ in e.cache if isinstance(k_, tuple)]:
            del e.cache[k_]
    e.cache[key] = ov
    return ov


def _wave(e, w, h, W, lt):
    ov = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    pad = int(w * 0.08)
    lab = cached(e, 'wlab', lambda: text_image('Audio', 'inter-bold', int(W * 0.034), fill=(255, 255, 255)))
    ov.alpha_composite(lab, (pad, (h - lab.height) // 2))
    d = ImageDraw.Draw(ov)
    x0 = pad + lab.width + int(w * 0.07)
    n = 14
    gap = (w - pad - x0) / n
    bw = max(4, int(gap * 0.5))
    for i in range(n):
        a = 0.5 + 0.5 * math.sin(lt * 7.0 + i * 0.9) * math.sin(lt * 3.1 + i * 0.37)
        bh = h * (0.14 + 0.5 * abs(a))
        x = x0 + i * gap
        d.rounded_rectangle([x, h / 2 - bh / 2, x + bw, h / 2 + bh / 2], bw // 2, fill=(255, 255, 255, 235))
    return ov


def _profile(c, e, w, h, W):
    ov = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    pad = int(h * 0.16)
    av = int(h - pad * 2)
    st = c.stills[len(c.stills) // 2] if c.stills else None
    if st is not None:
        sw, sh = st.size
        fx, fy, fw = c.fx / c.W * sw, c.fy / c.H * sh, c.fw / c.W * sw
        r = fw * 0.7
        crop = st.crop((int(fx - r), int(fy - r * 1.05), int(fx + r), int(fy + r * 0.95))).resize((av * 2, av * 2))
        crop = crop.convert('RGBA')
        mk = Image.new('L', (av * 2, av * 2), 0)
        ImageDraw.Draw(mk).ellipse([0, 0, av * 2 - 1, av * 2 - 1], fill=255)
        crop.putalpha(mk)
        crop = crop.resize((av, av), Image.LANCZOS)
    else:
        crop = aa_rounded(av, av, av / 2, ORANGE + (255,))
    ring = aa_rounded(av + 6, av + 6, (av + 6) / 2, (255, 255, 255, 230))
    ov.alpha_composite(ring, (pad - 3, pad - 3))
    ov.alpha_composite(crop, (pad, pad))
    tx = pad + av + int(h * 0.18)
    maxw = w - tx - pad
    name = fit_text(e.s('name'), maxw, 'inter-bold', int(W * 0.031), fill=(255, 255, 255))
    if e.has('handle'):
        hd = fit_text(e.s('handle'), maxw, 'inter-medium', int(W * 0.024), fill=(255, 255, 255), alpha=190)
        tot = name.height + hd.height + 6
        y = (h - tot) // 2
        ov.alpha_composite(name, (tx, y))
        ov.alpha_composite(hd, (tx, y + name.height + 6))
    else:
        ov.alpha_composite(name, (tx, (h - name.height) // 2))
    return ov


def _pill(e, W):
    t = text_image(e.s('pill', 'Edited by Claude'), 'inter-bold', int(W * 0.042), fill=(255, 255, 255))
    b = burst(int(t.height * 1.35))
    padx, pady = int(t.height * 0.9), int(t.height * 0.62)
    w = padx * 2 + b.width + int(t.height * 0.45) + t.width
    h = max(b.height, t.height) + pady * 2
    ov = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    ov.alpha_composite(b, (padx, (h - b.height) // 2))
    ov.alpha_composite(t, (padx + b.width + int(t.height * 0.45), (h - t.height) // 2))
    return ov


# ---------- 2. liquid-glass-graph ----------
def liquid_glass(c, w, h, r, cx, cy, dark=0.45):
    """Liquid glass: the video refracted at the edges (lens bulge), lightly blurred, with a bright rim."""
    w, h = int(w), int(h)
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    key = ('lgmap', w, h, int(r))
    maps = c.shared.get(key)
    if maps is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # distance to the rounded-rect edge (inside positive)
        qx = np.abs(xx - w / 2) - (w / 2 - r)
        qy = np.abs(yy - h / 2) - (h / 2 - r)
        outside = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2)
        inside = np.minimum(np.maximum(qx, qy), 0)
        dist = r - outside - inside  # >0 inside
        band = h * 0.22
        t = np.clip(1 - dist / band, 0, 1) ** 2  # 1 at edge, 0 inside
        dx = (xx - w / 2) / (w / 2)
        dy = (yy - h / 2) / (h / 2)
        amt = t * h * 0.16
        mapx = (xx - dx * amt).astype(np.float32)
        mapy = (yy - dy * amt).astype(np.float32)
        rim = np.clip(1 - dist / (h * 0.035), 0, 1).astype(np.float32)
        top = np.clip(1 - yy / (h * 0.5), 0, 1).astype(np.float32)
        mask = (dist > 0).astype(np.float32)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.0)
        maps = (mapx, mapy, t.astype(np.float32), rim, top, mask)
        c.shared[key] = maps
    mapx, mapy, t, rim, top, mask = maps
    pad = int(h * 0.2)
    sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
    sx1, sy1 = min(c.W, x0 + w + pad), min(c.H, y0 + h + pad)
    crop = np.zeros((h + pad * 2, w + pad * 2, 3), np.float32) + 0.35
    src = c.img[sy0:sy1, sx0:sx1]
    crop[sy0 - (y0 - pad):sy0 - (y0 - pad) + src.shape[0], sx0 - (x0 - pad):sx0 - (x0 - pad) + src.shape[1]] = src
    # blur at half resolution (much faster) and refract straight out of the small image
    small = cv2.resize(crop, (crop.shape[1] // 2, crop.shape[0] // 2), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(2, c.W * 0.005))
    out = cv2.remap(small, (mapx + pad) * 0.5, (mapy + pad) * 0.5, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT)
    out = out * (1 - dark) + 0.02
    out = out * (1 - t[..., None] * 0.15) + t[..., None] * 0.12
    out = out + rim[..., None] * 0.5 + top[..., None] * 0.06
    rgba = np.dstack([np.clip(out, 0, 1), mask * 0.97]).astype(np.float32)
    return rgba


def _graph_points(seed, n, w, h, x0, y0):
    rng = np.random.default_rng(seed)
    pts = []
    val = 0.05
    for i in range(n):
        u = i / (n - 1)
        target = 0.06 + 0.88 * u ** 1.45
        val = target + rng.uniform(-0.07, 0.05) * (1 - u * 0.7)
        if i == n - 1:
            val = 0.96
        pts.append((x0 + u * w, y0 + h * (1 - clamp(val, 0.0, 1.0))))
    return pts


@effect('liquid-glass-graph', 'a liquid glass card under your chin with a line graph that climbs and a number counting up',
        {'text': 'label on the card (Growth)', 'from': 'number to count from (0)',
         'to': 'number to count up to, e.g. 59% or 197K (none: graph only)', 'pos': 'below (under chin) or top (below)',
         'color': 'line colour (green)'})
def fx_liquid_glass_graph(c, e):
    from .core import rgb
    W, H = c.W, c.H
    k_in = pop(c.lt, 0.0, 0.38)
    ko = out_k(c, e, 0.25)
    if k_in <= 0 or ko <= 0:
        return
    w, h = int(W * 0.8), int(H * 0.2)
    r = int(h * 0.2)
    if e.s('pos', 'below').lower() in ('top', 'above', 'up'):
        cy = above_head(c, h)
    else:
        cy = min(c.fy + c.fw * 0.6 + h / 2, H * 0.94 - h / 2)
    cx = clamp(c.fx, W * 0.045 + w / 2, W * 0.955 - w / 2)
    cy += (1 - ease_out(k_in)) * H * 0.04
    layer = liquid_glass(c, w, h, r, cx, cy)
    col = rgb(e.o.get('color'), (60, 220, 110))
    pad = int(w * 0.06)
    # static text
    lab = cached(e, 'lab', lambda: text_image(e.s('text', 'Growth'), 'inter-bold', int(W * 0.046),
                                             fill=(255, 255, 255), shadow=2, shadow_alpha=110))
    gt0 = 0.3
    gdur = clamp(e.d * 0.6, 1.2, 3.0)
    g = ease_in_out((c.lt - gt0) / gdur)
    # graph area
    gx0, gy0 = pad, int(h * 0.38)
    gw, gh = w - pad * 2, int(h * 0.5)
    seed = zlib.crc32((e.s('text', 'Growth') + e.s('to')).encode())
    pts = cached(e, 'pts', lambda: _graph_points(seed, 22, gw, gh, gx0, gy0))
    rgb_l = np.ascontiguousarray(layer[..., :3])
    # faint grid
    for j in range(4):
        yy = int(gy0 + gh * j / 3)
        rgb_l[yy:yy + 2, gx0:gx0 + gw] = rgb_l[yy:yy + 2, gx0:gx0 + gw] * 0.75 + 0.25
    from .core import poly_reveal
    vis = poly_reveal(pts, g)
    colf = tuple(v / 255 for v in col)
    if len(vis) >= 2:
        arr = np.array(vis, np.float32)
        poly = np.vstack([arr, [[arr[-1][0], gy0 + gh], [arr[0][0], gy0 + gh]]])
        fm = np.zeros((h, w), np.float32)
        cv2.fillPoly(fm, [np.round(poly * 4).astype(np.int32)], 1.0, cv2.LINE_AA, shift=2)
        grad = cached(e, 'grad', lambda: np.clip(1 - (np.arange(h, dtype=np.float32) - gy0) / gh, 0, 1)[:, None])
        fa = (fm * grad * 0.6)[..., None]
        rgb_l[:] = rgb_l * (1 - fa) + np.array(colf, np.float32) * fa
        ip = np.round(arr * 4).astype(np.int32)
        th = max(5, int(W * 0.011))
        gl = np.zeros((h // 2, w // 2), np.float32)
        cv2.polylines(gl, [np.round(arr * 2).astype(np.int32)], False, 1.0, max(2, th * 3 // 2), cv2.LINE_AA, shift=2)
        gl = cv2.GaussianBlur(gl, (0, 0), th * 0.6)
        gl = cv2.resize(gl, (w, h), interpolation=cv2.INTER_LINEAR)[..., None] * 0.7
        rgb_l[:] = rgb_l * (1 - gl) + np.array(colf, np.float32) * gl
        cv2.polylines(rgb_l, [ip], False, colf, th, cv2.LINE_AA, shift=2)
        hx, hy = vis[-1]
        rr = int(W * 0.013)
        cv2.circle(rgb_l, (int(hx * 4), int(hy * 4)), (rr + 6) * 4, (1, 1, 1), -1, cv2.LINE_AA, shift=2)
        cv2.circle(rgb_l, (int(hx * 4), int(hy * 4)), rr * 4, colf, -1, cv2.LINE_AA, shift=2)
    np.clip(rgb_l, 0, 1, out=rgb_l)
    layer = np.dstack([rgb_l, layer[..., 3]])
    im = Image.fromarray((layer * 255).astype(np.uint8), 'RGBA')
    im.alpha_composite(lab, (pad, int(h * 0.1)))
    # counter
    to = parse_num(e.s('to')) if e.has('to') else None
    if to:
        fr = parse_num(e.s('from', '0'))
        v0 = fr[1] if fr else 0.0
        pre, v1, dec, suf, commas = to
        base_y = pts[0][1]
        top_y = min(p_[1] for p_ in vis) if len(vis) >= 2 else base_y
        frac = 1.0 if g >= 1 else clamp((base_y - top_y) / max(1.0, base_y - pts[-1][1]))
        v = lerp(v0, v1, frac)
        txt = fmt_num(pre, v, dec, suf, commas)
        num = text_image(txt, 'inter-black', int(W * 0.075), fill=(255, 255, 255), shadow=2, shadow_alpha=110)
        if num.width > w * 0.5:
            num = num.resize((int(w * 0.5), int(num.height * w * 0.5 / num.width)), Image.LANCZOS)
        im.alpha_composite(num, (w - pad - num.width, max(4, int(h * 0.1) + lab.height - num.height + 6)))
    s = 0.85 + 0.15 * ease_back(k_in, 2.0)
    place(c, im, cx, cy, s, 0, clamp(k_in * 2.5) * ko, mode='front')


# ---------- 3. apple-toggles ----------
def _switch(e, h, p):
    q = round(clamp(p) * 24) / 24
    key = ('sw', h, q)
    if key in e.cache:
        return e.cache[key]
    ss = 4
    H_ = h * ss
    W_ = int(H_ * 1.64)
    im = Image.new('RGBA', (W_, H_), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    off, on = (233, 233, 235), GREEN
    colr = tuple(int(lerp(off[i], on[i], ease_in_out(q))) for i in range(3))
    d.rounded_rectangle([0, 0, W_ - 1, H_ - 1], H_ // 2, fill=colr + (255,))
    m = int(H_ * 0.075)
    kd = H_ - m * 2
    stretch = kd * 0.28 * math.sin(math.pi * q)
    kx0 = lerp(m, W_ - m - kd, ease_in_out(q)) - stretch * (0.5 if q > 0.5 else 0)
    kx0 = clamp(kx0, m, W_ - m - kd - stretch)
    sh = Image.new('RGBA', im.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([kx0, m + H_ * 0.04, kx0 + kd + stretch, m + kd + H_ * 0.04], kd // 2,
                                         fill=(0, 0, 0, 70))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(H_ * 0.04)))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([kx0, m, kx0 + kd + stretch, m + kd], kd // 2, fill=(255, 255, 255, 255))
    out = im.resize((W_ // ss, h), Image.LANCZOS)
    e.cache[key] = out
    return out


def times_list(e, key, n, default_fn):
    vals = []
    for s in e.list(key):
        try:
            v = float(s)
        except ValueError:
            continue
        if math.isfinite(v):                # 'nan' and 'inf' parse as numbers but are not times
            vals.append(v)
    while len(vals) < n:
        vals.append(default_fn(len(vals)))
    return vals[:n]


@effect('apple-toggles', 'an iOS settings card whose switches flip on one by one',
        {'text': 'rows joined by | (Good lighting|Main character|Edited by Claude)',
         'ticks': 'seconds from effect start when each switch flips, joined by | (evenly spaced)',
         'pos': 'above (over your head) or below (under your chin) (above)'})
def fx_apple_toggles(c, e):
    W, H = c.W, c.H
    rows = e.list('text', 'Good lighting|Main character|Edited by Claude')[:6] or ['Edited by Claude']
    n = len(rows)
    k_in = pop(c.lt, 0.0, 0.36)
    ko = out_k(c, e, 0.25)
    if k_in <= 0 or ko <= 0:
        return
    span = max(0.6, e.d - 1.5)
    ticks = times_list(e, 'ticks', n, lambda i: 0.65 + (i + 0.3) * span / n)
    cw = int(W * 0.84)
    rh = int(H * 0.064)
    padv = int(rh * 0.18)
    ch = rh * n + padv * 2
    base = cached(e, 'base', lambda: _toggle_card(e, rows, cw, rh, padv, W))
    im = base.copy()
    sh_pad = (base.width - cw) // 2, (base.height - ch) // 2
    swh = int(rh * 0.6)
    bump = 0.0
    for i in range(n):
        p = clamp((c.lt - ticks[i]) / 0.28)
        sw = _switch(e, swh, p)
        x = sh_pad[0] + cw - int(cw * 0.06) - sw.width
        y = sh_pad[1] + padv + i * rh + (rh - sw.height) // 2
        if 0 < c.lt - ticks[i] < 0.5:
            fl = 1 - (c.lt - ticks[i]) / 0.5
            hl = aa_rounded(cw - 16, rh - 8, int(W * 0.02), (52, 199, 89, int(45 * fl)))
            im.alpha_composite(hl, (sh_pad[0] + 8, sh_pad[1] + padv + i * rh + 4))
            bump = max(bump, math.sin(clamp((c.lt - ticks[i]) / 0.3) * math.pi) * 0.025)
        im.alpha_composite(sw, (x, y))
    if e.s('pos', 'above').lower() in ('below', 'bottom', 'under', 'chin'):
        cy = min(c.fy + c.fw * 0.62 + ch / 2, H * 0.95 - ch / 2)
    else:
        cy = above_head(c, ch)
    s = (0.6 + 0.4 * ease_back(k_in, 2.0)) * (1 + bump)
    place(c, im, c.W / 2 if abs(c.fx - W / 2) < W * 0.1 else clamp(c.fx, cw / 2 + W * 0.05, W - cw / 2 - W * 0.05),
          cy - (1 - ease_out(k_in)) * H * 0.03, s, 0, clamp(k_in * 3) * ko, mode='front')


def _toggle_card(e, rows, cw, rh, padv, W):
    ch = rh * len(rows) + padv * 2
    card_ = aa_rounded(cw, ch, int(W * 0.045), (255, 255, 255, 250))
    d = ImageDraw.Draw(card_)
    pad = int(cw * 0.06)
    swh = int(rh * 0.6)
    for i, r_ in enumerate(rows):
        y = padv + i * rh
        icon_s = int(rh * 0.56)
        colours = [(255, 159, 10), (175, 82, 222), ORANGE, (0, 122, 255), (255, 55, 95), (90, 200, 250)]
        ic = aa_rounded(icon_s, icon_s, icon_s * 0.24, colours[i % len(colours)] + (255,))
        if i == len(rows) - 1 or 'claude' in r_.lower():
            bb = burst(int(icon_s * 0.8), (255, 255, 255))
            ic.alpha_composite(bb, ((icon_s - bb.width) // 2, (icon_s - bb.height) // 2))
        else:
            dd = ImageDraw.Draw(ic)
            q = icon_s * 0.3
            dd.ellipse([q, q, icon_s - q, icon_s - q], fill=(255, 255, 255, 255))
        card_.alpha_composite(ic, (pad, y + (rh - icon_s) // 2))
        tx = pad + icon_s + int(cw * 0.04)
        maxw = cw - tx - pad - int(swh * 1.64) - int(cw * 0.04)
        t = fit_text(r_, maxw, 'inter-semi', int(W * 0.047), fill=(20, 20, 22))
        card_.alpha_composite(t, (tx, y + (rh - t.height) // 2))
        if i < len(rows) - 1:
            d.line([(tx, y + rh), (cw - 1, y + rh)], fill=(60, 60, 67, 45), width=2)
    return shadowed(card_, blur=int(W * 0.022), dy=int(W * 0.012), opacity=120)
