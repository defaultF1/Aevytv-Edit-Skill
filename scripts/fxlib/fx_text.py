"""Big-word effects: backdrop-word, confetti-slam, fire-word, crayon-write, reject-stamp, knockout-text."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .core import (FONTS, cached, clamp, comp, ease_back, ease_in, ease_out, effect, font, head_top, lerp, place,
                   poly_reveal, rgb, shake, text_image, to_np)


# ---------- helpers ----------
def _fit_size(text, fname, max_w, max_h, tracking=0.0):
    """Font size so that the text's ink box fits inside max_w x max_h."""
    probe = 200
    f = font(fname, probe)
    l, t, r, b = f.getbbox(text)
    w = (r - l) + tracking * probe * max(0, len(text) - 1)
    h = max(1, b - t)
    return max(10, int(probe * min(max_w / max(1, w), max_h / h)))


def _word(text, fname, max_w, max_h, **kw):
    size = _fit_size(text, fname, max_w, max_h, kw.get('tracking', 0.0))
    im = text_image(text, fname, size, **kw)
    # text_image pads for the shadow; shrink again if the result still overflows
    s = min(1.0, max_w / max(1, im.width) * 1.06, max_h / max(1, im.height) * 1.12)
    if s < 0.97:
        im = text_image(text, fname, int(size * s), **kw)
    return im


def _font_name(e, default='anton'):
    f = e.s('font', default).strip().lower()
    f = {'bold': 'anton', 'sans': 'anton', 'heavy': 'black'}.get(f, f)
    return f if f in FONTS else default


def _caps(text, fname):
    return text.upper() if fname in ('anton', 'black', 'inter-black', 'inter-bold', 'mono-bold') else text


def _behind_center_y(c, h, overlap=0.32):
    """Centre y for a word of height h whose lower part is hidden behind the top of the head."""
    bottom = head_top(c) + c.fw * overlap
    return max(h / 2 + c.H * 0.04, bottom - h / 2)


def _room_above(c, overlap=0.32):
    return head_top(c) + c.fw * overlap - c.H * 0.04


def _out(c, e, t=0.25):
    return clamp((e.d - c.lt) / t)


def _slam_scale(lt, t_hit, big):
    """Scale that drops from big to 1 by t_hit (accelerating), then a small damped bounce."""
    if lt < t_hit:
        return lerp(big, 1.0, ease_in(lt / t_hit))
    u = lt - t_hit
    return 1.0 - 0.06 * math.sin(u * 30) * math.exp(-u * 9)


def _impact_shake(c, lt, t_hit, amp, dur=0.35):
    u = lt - t_hit
    if 0 <= u < dur:
        shake(c, amp * (1 - u / dur) ** 2)


def _grain(w, h, seed, sigma=1.0, streak=0):
    """Deterministic noise field 0..1 (approx), optionally streaked along a diagonal like crayon strokes."""
    rng = np.random.default_rng(seed)
    n = rng.standard_normal((h, w)).astype(np.float32)
    if streak:
        k = np.zeros((streak, streak), np.float32)
        cv2.line(k, (0, streak - 1), (streak - 1, 0), 1.0, 1)
        n = cv2.filter2D(n, -1, k / k.sum())
    if sigma:
        n = cv2.GaussianBlur(n, (0, 0), sigma)
    n = (n - n.mean()) / (n.std() + 1e-6)
    return n


def _with_alpha(im, alpha):
    a = Image.fromarray(np.clip(alpha * 255, 0, 255).astype(np.uint8))
    out = im.copy()
    out.putalpha(a)
    return out


# ---------- 1. backdrop-word ----------
@effect('backdrop-word', 'a giant word drops in from above and sits behind your head',
        {'text': 'the word (WOW)', 'font': 'anton (bold, default), serif, or any font name',
         'color': 'word colour (white)'})
def fx_backdrop_word(c, e):
    fname = _font_name(e)
    word = _caps(e.s('text', 'WOW') or 'WOW', fname)
    col = rgb(e.o.get('color'), (255, 255, 255))
    room = _room_above(c)

    def build():
        return _word(word, fname, c.W * 0.86, min(c.H * 0.3, room), fill=col,
                     shadow=max(6, int(c.W * 0.014)), shadow_alpha=170)
    im = cached(e, ('bw', c.W), build)
    cy = _behind_center_y(c, im.height)
    p = c.lt / 0.42
    drop = ease_back(p, 2.2)
    y = lerp(-im.height * 0.9, cy, drop)
    # a touch of squash right as it lands
    sq = 1.0 + 0.05 * math.sin(clamp((c.lt - 0.3) / 0.25) * math.pi) if c.lt > 0.3 else 1.0
    out = _out(c, e, 0.3)
    y -= (1 - out) * c.H * 0.06
    a = clamp(c.lt / 0.12) * out
    if abs(sq - 1) > 0.004:
        im = im.resize((int(im.width * sq), int(im.height / sq)), Image.BILINEAR)
    place(c, im, c.W / 2, y + (im.height - cached(e, ('bw', c.W), build).height) / 2, 1.0, 0, a, mode='back')


# ---------- 2. confetti-slam ----------
CONFETTI = [(255, 59, 48), (255, 204, 0), (52, 199, 89), (0, 122, 255), (255, 45, 146), (255, 149, 0),
            (175, 82, 222), (90, 200, 250), (255, 255, 255)]


def _confetti_params(n, seed=7):
    rng = np.random.default_rng(seed)
    ang = rng.uniform(-math.pi * 0.97, -math.pi * 0.03, n)          # mostly upwards and sideways
    ang = np.where(rng.random(n) < 0.18, rng.uniform(0.1, math.pi - 0.1, n), ang)  # a few shoot downwards
    return {
        'ox': rng.uniform(-0.5, 0.5, n), 'oy': rng.uniform(-0.35, 0.35, n),
        'ang': ang, 'sp': rng.uniform(0.9, 2.6, n), 'k': rng.uniform(1.8, 3.2, n),
        'vt': rng.uniform(0.10, 0.20, n), 'sz': rng.uniform(0.011, 0.022, n), 'asp': rng.uniform(1.5, 2.6, n),
        'rot0': rng.uniform(0, 360, n), 'spin': rng.uniform(-540, 540, n), 'flip': rng.uniform(5, 15, n),
        'ph': rng.uniform(0, 6.28, n), 'sway': rng.uniform(0.004, 0.018, n), 'swf': rng.uniform(2, 5, n),
        'life': rng.uniform(2.2, 3.6, n), 'col': rng.integers(0, len(CONFETTI), n),
        'shape': rng.random(n), 'front': rng.random(n) < 0.45,
    }


def _draw_confetti(c, P, t, x0, y0, w0, h0, front, fade):
    if t <= 0:
        return
    W, H = c.W, c.H
    k = P['k']
    ex = (1 - np.exp(-k * t)) / k
    vx = np.cos(P['ang']) * P['sp'] * W
    vy = np.sin(P['ang']) * P['sp'] * W
    vt = P['vt'] * H
    xs = x0 + P['ox'] * w0 + vx * ex + np.sin(P['swf'] * t + P['ph']) * P['sway'] * W * clamp(t / 0.4)
    ys = y0 + P['oy'] * h0 + vt * t + (vy - vt) * ex
    alpha = np.clip((P['life'] - t) / 0.6, 0, 1) * fade
    sel = (P['front'] == front) & (alpha > 0.02) & (xs > -50) & (xs < W + 50) & (ys > -50) & (ys < H + 50)
    idx = np.nonzero(sel)[0]
    if len(idx) == 0:
        return
    pad = int(W * 0.04)
    bx0, by0 = int(max(0, xs[idx].min() - pad)), int(max(0, ys[idx].min() - pad))
    bx1, by1 = int(min(W, xs[idx].max() + pad)), int(min(H, ys[idx].max() + pad))
    if bx1 <= bx0 or by1 <= by0:
        return
    layer = Image.new('RGBA', (bx1 - bx0, by1 - by0), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i in idx:
        cx, cy = xs[i] - bx0, ys[i] - by0
        s = P['sz'][i] * W
        flip = math.cos(P['flip'][i] * t + P['ph'][i])
        shade = 0.55 + 0.45 * abs(flip)
        col = tuple(int(v * shade) for v in CONFETTI[P['col'][i]]) + (int(255 * alpha[i]),)
        if P['shape'][i] < 0.22:      # round dot (seen edge-on when flipping)
            rx, ry = s * 0.55, s * 0.55 * max(0.15, abs(flip))
            d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col)
            continue
        hw = s * 0.5
        hh = s * P['asp'][i] * 0.5 * max(0.12, abs(flip))
        a = math.radians(P['rot0'][i] + P['spin'][i] * t)
        ca, sa = math.cos(a), math.sin(a)
        pts = [(cx + px * ca - py * sa, cy + px * sa + py * ca) for px, py in
               ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]
        d.polygon(pts, fill=col)
    comp(c, layer, bx0, by0, 1.0, mode='guard' if front else 'back')


@effect('confetti-slam', 'a big word slams in above your head and a burst of confetti explodes out',
        {'text': 'the word (WOW)', 'count': 'number of confetti pieces (140)', 'color': 'word colour (white)',
         'font': 'word font (black)'})
def fx_confetti_slam(c, e):
    fname = _font_name(e, 'black')
    word = _caps(e.s('text', 'WOW') or 'WOW', fname)
    col = rgb(e.o.get('color'), (255, 255, 255))
    n = int(clamp(e.f('count', 140), 10, 600))
    room = head_top(c) - c.H * 0.06

    def build():
        return _word(word, fname, c.W * 0.86, min(c.H * 0.17, room), fill=col, stroke=max(3, int(c.W * 0.006)),
                     stroke_fill=(20, 20, 24), shadow=max(6, int(c.W * 0.012)), shadow_alpha=200)
    im = cached(e, ('cw', c.W), build)
    P = cached(e, ('cp', n), lambda: _confetti_params(n))
    cx = c.W / 2
    cy = max(im.height / 2 + c.H * 0.04, head_top(c) - c.H * 0.02 - im.height / 2)
    t_hit = 0.2
    out = _out(c, e, 0.3)
    tb = c.lt - t_hit
    fade = clamp((e.d - c.lt) / 0.4)
    _draw_confetti(c, P, tb, cx, cy, im.width * 0.9, im.height, False, fade)
    _draw_confetti(c, P, tb, cx, cy, im.width * 0.9, im.height, True, fade)
    s = _slam_scale(c.lt, t_hit, 2.4) * (1 + 0.15 * (1 - out))
    jx = jy = 0.0
    u = c.lt - t_hit
    if 0 <= u < 0.3:
        amp = c.W * 0.012 * (1 - u / 0.3)
        jx, jy = amp * math.sin(u * 95), amp * math.cos(u * 77)
    place(c, im, cx + jx, cy + jy, s, 0, clamp(c.lt / 0.08) * out, mode='front')
    _impact_shake(c, c.lt, t_hit, c.W * 0.01, 0.3)


# ---------- 3. fire-word ----------
FLAME_LAYERS = [((205, 30, 10), 1.00, 0.0), ((255, 100, 15), 0.80, 0.03), ((255, 180, 35), 0.58, 0.07),
                ((255, 240, 170), 0.34, 0.12)]


def _tongue(bx, by, bw, bh, t, ph, lean):
    """Teardrop flame tongue with a flickering, serpentine tip. Returns polygon points."""
    pts = []
    n = 36
    for j in range(n + 1):
        th = 2 * math.pi * j / n
        x = math.sin(th) * math.sin(th / 2) ** 2.2
        y = math.cos(th)                      # 1 at the tip side (th=0), -1 at the round bottom
        v = (1 + y) / 2                       # 0 bottom .. 1 tip
        wave = math.sin(2 * math.pi * (v * 1.3 - t * 2.4) + ph) * 0.22 * v ** 1.4
        px = bx + x * bw * 0.5 * 1.3 + (wave + lean * v ** 2) * bw
        py = by - v * bh + bw * 0.35 * (1 - v) ** 3
        pts.append((px, py))
    return pts


def _flame(w, h, t, seed=3, ember=True):
    """Procedural flame, base at the bottom centre of a w x h RGBA image."""
    rng = np.random.default_rng(seed)
    tongues = [(0.0, 1.0, 0.62), (-0.24, 0.62, 0.42), (0.25, 0.7, 0.42), (-0.1, 0.82, 0.4), (0.12, 0.55, 0.36)]
    phs = rng.uniform(0, 6.28, (len(tongues), 3))
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    base_y = h * 0.93
    for li, (colr, sc, lift) in enumerate(FLAME_LAYERS):
        lay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        for ti, (ox, hh, ww) in enumerate(tongues):
            if li == 3 and ti > 2:
                continue
            f1, f2, f3 = phs[ti]
            flick = 1 + 0.13 * math.sin(t * 11.0 + f1) + 0.07 * math.sin(t * 23.0 + f2) + 0.04 * math.sin(t * 37 + f3)
            bh = h * 0.86 * hh * sc * flick
            bw = w * ww * sc * (1 + 0.05 * math.sin(t * 9 + f2))
            bx = w / 2 + ox * w * sc * 0.9
            lean = 0.12 * math.sin(t * 3.1 + f3)
            d.polygon(_tongue(bx, base_y - h * lift, bw, bh, t + f1, f1 + li * 0.4, lean), fill=colr + (255,))
        lay = lay.filter(ImageFilter.GaussianBlur(max(1.5, w * (0.012 + 0.006 * (3 - li)))))
        im = Image.alpha_composite(im, lay)
    if ember:
        d = ImageDraw.Draw(im)
        er = np.random.default_rng(seed + 11)
        for k in range(14):
            rate, off, xo, sw = er.uniform(0.5, 1.1), er.random(), er.uniform(-0.3, 0.3), er.uniform(0.02, 0.07)
            p = (t * rate + off) % 1.0
            ex = w / 2 + xo * w + math.sin(t * 4 + k) * sw * w
            ey = base_y - h * (0.35 + p * 0.65)
            r = max(1.5, w * 0.012 * (1 - p * 0.6))
            a = int(255 * (1 - p) * clamp(p / 0.1))
            d.ellipse([ex - r, ey - r, ex + r, ey + r], fill=(255, 210, 90, a))
    return im


def _glowed(im, radius, strength, tint):
    pad = radius * 2
    big = Image.new('RGBA', (im.width + pad * 2, im.height + pad * 2), (0, 0, 0, 0))
    big.alpha_composite(im, (pad, pad))
    a = np.asarray(big.split()[3], np.float32)
    g = cv2.GaussianBlur(a, (0, 0), radius) * strength
    glow_im = Image.new('RGBA', big.size, tint + (0,))
    glow_im.putalpha(Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)))
    return Image.alpha_composite(glow_im, big), pad


@effect('fire-word', 'a huge word slams in behind your head with a burning, flickering flame',
        {'text': 'the word (FIRE)', 'color': 'word colour (white)', 'flame': 'end (flame after the word) or behind (end)',
         'font': 'word font (anton)'})
def fx_fire_word(c, e):
    fname = _font_name(e)
    word = _caps(e.s('text', 'FIRE') or 'FIRE', fname)
    col = rgb(e.o.get('color'), (255, 255, 255))
    behind = e.s('flame', 'end').lower().startswith('b')
    room = _room_above(c, 0.3)
    max_h = min(c.H * 0.24, room * 0.72 if behind else room)
    max_w = c.W * (0.84 if behind else 0.66)

    def build():
        im = _word(word, fname, max_w, max_h, fill=col, shadow=max(6, int(c.W * 0.012)), shadow_alpha=170)
        if not behind:
            # word + flame side by side must fit inside the frame: the flame is about as wide as the word is tall
            total = im.width + im.height * 1.55 * 0.62 * 0.88
            if total > c.W * 0.88:
                k = c.W * 0.88 / total
                im = _word(word, fname, im.width * k, im.height * k, fill=col, shadow=max(6, int(c.W * 0.012)),
                           shadow_alpha=170)
        return im
    im = cached(e, ('fw', c.W), build)
    t_hit = 0.2
    out = _out(c, e, 0.28)
    cy = _behind_center_y(c, im.height, 0.3)
    fh = int(im.height * (1.15 if behind else 1.55))
    if behind:
        # the tallest flame stands 1.15 x fh above the word: keep its tip inside the top of the frame
        fh = cached(e, ('fwh', c.W), lambda: max(8, min(fh, int((cy - im.height * 0.05 - c.H * 0.012) / 1.12))))
    fwid = int(fh * 0.62)
    gap = -fwid * 0.12
    if behind:
        gx = c.W / 2
    else:
        total = im.width + gap + fwid
        left = clamp(c.W / 2 - total / 2, c.W * 0.04, c.W * 0.96 - total)
        gx = left + im.width / 2
    # flame grows in right after the word lands
    g = ease_back((c.lt - t_hit) / 0.35, 1.8) * out
    if g > 0.02:
        tt = c.t
        if behind:
            n = max(3, int(round(im.width / (fwid * 0.55))))
            span = im.width * 0.95
            for i in range(n):
                fx_ = gx - span / 2 + span * (i + 0.5) / n
                hscale = 0.8 + 0.35 * math.sin(i * 2.3 + 1.0) ** 2
                fl = _flame(fwid, int(fh * hscale), tt + i * 0.37, seed=3 + i, ember=(i % 2 == 0))
                fl, pad = _glowed(fl, int(fwid * 0.12), 0.55, (255, 90, 10))
                base_y = cy - im.height * 0.05
                place(c, fl, fx_, base_y - fl.height / 2 + pad + fl.height * 0.035, g, 0, 1.0, mode='back')
        else:
            fl = _flame(fwid, fh, tt)
            fl, pad = _glowed(fl, int(fwid * 0.14), 0.6, (255, 90, 10))
            fx_ = gx + im.width / 2 + gap + fwid / 2
            base_y = cy + im.height * 0.48
            sc = g
            place(c, fl, fx_, base_y - (fl.height / 2 - pad - fl.height * 0.035) * sc, sc, 0, 1.0, mode='back')
    s = _slam_scale(c.lt, t_hit, 1.7) * (1 + 0.1 * (1 - out))
    place(c, im, gx, cy, s, 0, clamp(c.lt / 0.07) * out, mode='back')
    _impact_shake(c, c.lt, t_hit, c.W * 0.012, 0.32)


# ---------- 4. crayon-write ----------
def _crayon_tex(alpha, seed):
    """Waxy crayon look: streaky grain, speckled holes and a rough edge."""
    h, w = alpha.shape
    gr = _grain(w, h, seed, 0.8, streak=max(5, w // 90))
    fine = _grain(w, h, seed + 1, 0.6)
    a = cv2.GaussianBlur(alpha, (0, 0), 1.2)
    a = np.clip((a - 0.5 + 0.18 * fine) * 3.5 + 0.5, 0, 1)
    a = a * np.clip(0.8 + 0.28 * gr, 0.25, 1.0)
    a = a * (fine < 1.9)
    return a.astype(np.float32)


def _crayon_tip(size, colr):
    """Small crayon pointing down-left; returns (image, tip_xy)."""
    L = size
    wd = size * 0.2
    ang = math.radians(-50)              # crayon axis direction from tip towards the back end
    ux, uy = math.cos(ang), math.sin(ang)
    nx, ny = -uy, ux
    pad = int(size * 0.12)
    W = int(abs(ux) * L + wd * 2 + pad * 2)
    H = int(abs(uy) * L + wd * 2 + pad * 2)
    tip = (pad + wd * 0.3, H - pad - wd * 0.3)
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    def P(a, b):  # a along the axis, b across
        return (tip[0] + ux * a + nx * b, tip[1] + uy * a + ny * b)
    cone = L * 0.2
    dark = tuple(int(v * 0.7) for v in colr)
    d.polygon([P(0, 0), P(cone, -wd / 2), P(L, -wd / 2), P(L, wd / 2), P(cone, wd / 2)], fill=colr + (255,))
    d.polygon([P(cone, wd * 0.18), P(L, wd * 0.18), P(L, wd / 2), P(cone, wd / 2)], fill=dark + (255,))
    # paper wrapper with two stripes
    w0, w1 = L * 0.38, L * 0.93
    d.polygon([P(w0, -wd / 2 - 1), P(w1, -wd / 2 - 1), P(w1, wd / 2 + 1), P(w0, wd / 2 + 1)],
              fill=tuple(min(255, int(v * 0.55 + 110)) for v in colr) + (255,))
    for s in (0.47, 0.84):
        a0 = L * s
        d.polygon([P(a0, -wd / 2 - 1), P(a0 + L * 0.04, -wd / 2 - 1), P(a0 + L * 0.04, wd / 2 + 1),
                   P(a0, wd / 2 + 1)], fill=dark + (255,))
    d.line([P(cone * 0.4, -wd * 0.1), P(L * 0.36, -wd * 0.3)], fill=(255, 255, 255, 110), width=max(2, int(wd * 0.12)))
    return im, tip


@effect('crayon-write', 'a crayon hand-writes a word behind your head, then underlines it with a swoosh',
        {'text': 'the word (WOW)', 'color': 'crayon colour (red)'})
def fx_crayon_write(c, e):
    word = e.s('text', 'WOW') or 'WOW'
    col = rgb(e.o.get('color', 'red'), (224, 49, 47))
    room = _room_above(c, 0.3)

    def build():
        im = _word(word, 'marker', c.W * 0.86, c.H * 0.16, fill=col)
        a = np.asarray(im.split()[3], np.float32) / 255
        tex = _crayon_tex(a, 5)
        # underline swoosh, drawn on its own layer below the word
        uw, uh = int(im.width * 1.04), int(im.height * 0.42)
        ul = Image.new('L', (uw, uh), 0)
        thick = max(6, int(im.height * 0.085))
        pts = []
        for j in range(25):
            u = j / 24
            x = thick + u * (uw - thick * 2)
            y = uh * 0.45 + math.sin(u * math.pi) * uh * 0.1 - (u ** 6) * uh * 0.32
            pts.append((x, y))
        ImageDraw.Draw(ul).line(pts, fill=255, width=thick, joint='curve')
        for p_ in (pts[0], pts[-1]):
            ImageDraw.Draw(ul).ellipse([p_[0] - thick / 2, p_[1] - thick / 2, p_[0] + thick / 2, p_[1] + thick / 2],
                                       fill=255)
        ua = _crayon_tex(np.asarray(ul, np.float32) / 255, 9)
        rough = _grain(1, im.height, 12, 3.0)[:, 0]
        return {'rgb': im, 'a': tex, 'ul_pts': pts, 'ul_a': ua, 'ul_size': (uw, uh), 'rough': rough,
                'thick': thick}
    A = cached(e, ('cr', c.W), build)
    im, tex = A['rgb'], A['a']
    w, h = im.size
    cx = c.W / 2
    cy = _behind_center_y(c, h + A['ul_size'][1] * 0.55, 0.3) - A['ul_size'][1] * 0.27
    x0, y0 = cx - w / 2, cy - h / 2
    write_d = clamp(0.3 + 0.1 * len(word), 0.6, 1.5)
    ul_t0, ul_d = write_d + 0.08, 0.3
    out = _out(c, e, 0.3)
    p = clamp(c.lt / write_d)
    tip_xy = None
    if p > 0:
        edge = p * (w + h * 0.1) - h * 0.05 + A['rough'] * h * 0.06
        xs = np.arange(w, dtype=np.float32)[None, :]
        reveal = np.clip((edge[:, None] - xs) / max(3, h * 0.03), 0, 1)
        a = tex * reveal
        layer = np.dstack([to_np(im.convert('RGB')), a])
        comp(c, layer, x0, y0, out, mode='back')
        if p < 1:
            wob = 0.5 + 0.34 * math.sin(c.lt * 2 * math.pi * 4.3) + 0.08 * math.sin(c.lt * 31)
            col_x = int(clamp(edge.mean(), 0, w - 1))
            column = tex[:, max(0, col_x - 6):col_x + 1].max(axis=1) if col_x > 0 else np.zeros(h)
            ys_ = np.nonzero(column > 0.3)[0]
            ty = ys_[int(clamp(wob) * (len(ys_) - 1))] if len(ys_) else h * wob
            tip_xy = (x0 + edge.mean(), y0 + ty)
    # underline swoosh
    q = clamp((c.lt - ul_t0) / ul_d)
    if q > 0:
        uw, uh = A['ul_size']
        ux0, uy0 = cx - uw / 2, y0 + h * 0.88
        pts = A['ul_pts']
        part = poly_reveal(pts, ease_out(q))
        endx = part[-1][0]
        xs = np.arange(uw, dtype=np.float32)[None, :]
        rv = np.clip((endx + A['thick'] * 0.5 - xs) / 4, 0, 1)
        la = A['ul_a'] * rv
        layer = np.zeros((uh, uw, 4), np.float32)
        layer[..., :3] = np.array(col, np.float32) / 255
        layer[..., 3] = la
        comp(c, layer, ux0, uy0, out, mode='back')
        if q < 1:
            tip_xy = (ux0 + part[-1][0], uy0 + part[-1][1])
    # the crayon itself: follows the writing point, then lifts away
    lift = clamp((c.lt - (ul_t0 + ul_d)) / 0.3)
    if tip_xy is None and lift < 1:
        pts = A['ul_pts']
        uw, uh = A['ul_size']
        tip_xy = (cx - uw / 2 + pts[-1][0], y0 + h * 0.88 + pts[-1][1])
    if tip_xy is not None and lift < 1:
        cr, tip = cached(e, ('tip', c.W), lambda: _crayon_tip(int(c.W * 0.2), col))
        tx = tip_xy[0] + lift * c.W * 0.12
        ty = tip_xy[1] - lift * c.W * 0.18
        a = clamp(c.lt / 0.1) * (1 - lift) * out
        comp(c, cr, tx - tip[0], ty - tip[1], a, mode='back')


# ---------- 5. reject-stamp ----------
def _stamp_image(text, colr, max_w, max_h, seed=21):
    pad_x_ratio, pad_y_ratio = 0.42, 0.34
    # pick the font size so text + padding + borders fit max_w x max_h
    probe = _fit_size(text, 'black', max_w * 0.8, max_h * 0.6, tracking=0.06)
    size = probe
    for _ in range(12):
        t = text_image(text, 'black', size, fill=colr, tracking=0.06)
        bw = t.width + t.height * pad_x_ratio * 2
        bh = t.height * (1 + pad_y_ratio * 2)
        if bw <= max_w and bh <= max_h:
            break
        size = int(size * 0.93)
    th = t.height
    border = max(6, int(th * 0.13))
    inner = max(3, int(th * 0.05))
    gap = max(4, int(th * 0.08))
    W = int(t.width + th * pad_x_ratio * 2 + border * 2)
    H = int(th * (1 + pad_y_ratio * 2) + border * 2)
    pad = border * 2
    im = Image.new('RGBA', (W + pad * 2, H + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = int(th * 0.22)
    d.rounded_rectangle([pad, pad, pad + W, pad + H], r, outline=colr + (255,), width=border)
    o = border + gap
    d.rounded_rectangle([pad + o, pad + o, pad + W - o, pad + H - o], max(2, r - o), outline=colr + (255,),
                        width=inner)
    im.alpha_composite(t, (int(pad + (W - t.width) / 2), int(pad + (H - t.height) / 2)))
    a = np.asarray(im.split()[3], np.float32) / 255
    h_, w_ = a.shape
    fine = _grain(w_, h_, seed, 0.9)
    blotch = _grain(w_, h_, seed + 1, max(8, th * 0.4))
    a = cv2.GaussianBlur(a, (0, 0), 1.4)
    a = np.clip((a - 0.5 + 0.12 * fine) * 3.0 + 0.62, 0, 1)
    a = a * np.clip(0.9 + 0.1 * blotch, 0.6, 1) * (fine < 2.1)
    out = Image.new('RGBA', im.size, colr + (0,))
    return _with_alpha(out, a * 0.97)


@effect('reject-stamp', 'a rubber stamp slams down on your chest with a camera shake',
        {'text': 'stamp text (APPROVED)', 'color': 'ink colour (red)', 'angle': 'tilt in degrees (8)',
         'y': 'centre height as a fraction of the frame (on the chest)'})
def fx_reject_stamp(c, e):
    text = (e.s('text', 'APPROVED') or 'APPROVED').upper()
    col = rgb(e.o.get('color', 'red'), (224, 49, 47))
    ang = e.f('angle', 8)

    def build():
        return _stamp_image(text, col, c.W * 0.84, c.H * 0.2)
    im = cached(e, ('st', c.W), build)
    rad = math.radians(abs(ang))
    rot_h = im.width * math.sin(rad) + im.height * math.cos(rad)
    rot_w = im.width * math.cos(rad) + im.height * math.sin(rad)
    if e.has('y'):
        cy = clamp(e.f('y', 0.7), 0, 1) * c.H
    else:
        chin = c.fy + c.fw * 0.5
        cy = chin + c.fw * 0.12 + rot_h * 0.42
    cy = clamp(cy, rot_h / 2 + c.H * 0.03, c.H * 0.95 - rot_h / 2)
    cx = clamp(c.fx, rot_w / 2 + c.W * 0.04, c.W * 0.96 - rot_w / 2)
    t_hit = 0.16
    out = _out(c, e, 0.25)
    s = _slam_scale(c.lt, t_hit, 2.6)
    if c.lt < t_hit:
        a = clamp(c.lt / 0.08)
    else:
        a = 1.0
    # small extra rotation while it falls, settling on impact
    r = ang + (1 - clamp(c.lt / t_hit)) * 6
    place(c, im, cx, cy, s, r, a * out, mode='front')
    _impact_shake(c, c.lt, t_hit, c.W * 0.022, 0.38)


# ---------- 6. knockout-text ----------
@effect('knockout-text', 'a solid colour block slides in with a bold word and a second word cut out of it',
        {'text': 'two words split by | : the bold word | the cut-out word (WATCH|THIS)',
         'color': 'block colour (yellow)', 'ink': 'colour of the bold word (near-black)',
         'pos': 'bottom (below the chin, default) or top (above the head)'})
def fx_knockout_text(c, e):
    parts = e.list('text') or ['WATCH', 'THIS']
    if len(parts) == 1:
        w1, w2 = '', parts[0]
    else:
        w1, w2 = parts[0], ' '.join(parts[1:])
    w1, w2 = w1.upper(), w2.upper()
    col = rgb(e.o.get('color', 'yellow'), (255, 214, 10))
    ink = rgb(e.o.get('ink'), (18, 18, 20))
    top = e.s('pos', 'bottom').lower().startswith('t')
    if top:
        y1 = min(head_top(c) - c.H * 0.025, c.H * 0.34)
        y0 = max(c.H * 0.05, y1 - c.H * 0.26)
    else:
        y0 = max(c.fy + c.fw * 0.62, c.H * 0.6)
        y0 = min(y0, c.H * 0.7)
        y1 = min(c.H * 0.93, y0 + c.H * 0.27)
    bh = int(max(c.H * 0.12, y1 - y0))
    bw = c.W

    def build():
        block = np.zeros((bh, bw, 4), np.float32)
        block[..., :3] = np.array(col, np.float32) / 255
        block[..., 3] = 1.0
        mx = c.W * 0.07
        if w1:
            t1 = _word(w1, 'anton', bw - mx * 2, bh * 0.3, fill=ink)
            t2 = _word(w2, 'anton', bw - mx * 2, bh * 0.52, fill=(255, 255, 255))
            gap = bh * 0.035
            ty = (bh - (t1.height + gap + t2.height)) / 2
            pos1 = (int((bw - t1.width) / 2), int(ty))
            pos2 = (int((bw - t2.width) / 2), int(ty + t1.height + gap))
            a1 = to_np(t1)
            sl = block[pos1[1]:pos1[1] + t1.height, pos1[0]:pos1[0] + t1.width]
            sl[..., :3] = sl[..., :3] * (1 - a1[..., 3:4]) + a1[..., :3] * a1[..., 3:4]
        else:
            t2 = _word(w2, 'anton', bw - mx * 2, bh * 0.74, fill=(255, 255, 255))
            pos2 = (int((bw - t2.width) / 2), int((bh - t2.height) / 2))
        a2 = np.asarray(t2.split()[3], np.float32) / 255
        sl = block[pos2[1]:pos2[1] + t2.height, pos2[0]:pos2[0] + t2.width]
        sl[..., 3] *= (1 - a2)
        return block
    blk = cached(e, ('ko', c.W, bh), build)
    tin, tout = 0.35, 0.3
    if c.lt < tin:
        x = -bw * (1 - ease_out(c.lt / tin))
    elif c.lt > e.d - tout:
        x = bw * ease_in((c.lt - (e.d - tout)) / tout)
    else:
        x = 0.0
    # soft shadow under the block, then the block
    sh_h = int(c.H * 0.012)
    if not top:
        ys = slice(int(max(0, y0 - sh_h)), int(y0))
    else:
        ys = slice(int(y0 + bh), int(min(c.H, y0 + bh + sh_h)))
    xs0, xs1 = int(max(0, x)), int(min(c.W, x + bw))
    if xs1 > xs0 and ys.stop > ys.start:
        n = ys.stop - ys.start
        g = np.linspace(0, 1, n, dtype=np.float32)
        g = g if not top else g[::-1]
        c.img[ys, xs0:xs1] *= (1 - 0.35 * g ** 2)[:, None, None]
    comp(c, blk, x, y0, 1.0, mode='front')
