"""Screen and app-UI effects: comment-box, messages, tap, cover-star, timeline."""
import math
import zlib

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .core import (cached, clamp, comp, draw_text, ease_back, ease_in_out, ease_out, effect, font,
                   head_top, lerp, place, rgb, shadowed, text_image, text_width, wrap, fit_text)

PALETTE = [(255, 122, 92), (61, 139, 255), (164, 107, 255), (52, 199, 89), (255, 159, 10), (255, 95, 162),
           (46, 196, 182)]


# ---------- small helpers (local to this module) ----------
def _u(c):
    return c.W / 1080.0


def _seed(s):
    return zlib.crc32(str(s).encode('utf-8')) & 0xffffffff


def _txt(text, fname, size, fill=(255, 255, 255), alpha=255):
    """Text with a fixed line box (ascent + descent) so rows line up whatever the letters are."""
    f = font(fname, size)
    asc, desc = f.getmetrics()
    w = int(text_width(text, fname, size)) + 4
    im = Image.new('RGBA', (max(1, w), asc + desc), (0, 0, 0, 0))
    draw_text(im, (1, 0), text, fname, size, tuple(fill) + (alpha,))   # (falls back for emoji / other scripts)
    return im


def _alpha(im, k):
    if k >= 0.999:
        return im
    out = im.copy()
    out.putalpha(im.getchannel('A').point(lambda v: int(v * max(0.0, k))))
    return out


def _paste(dst, im, x, y, k=1.0):
    if im is None or k <= 0:
        return
    dst.alpha_composite(_alpha(im, k), (int(round(x)), int(round(y))))


def _avatar(size, name):
    s = int(size)
    col = PALETTE[_seed(name) % len(PALETTE)]
    S = s * 3
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([0, 0, S - 1, S - 1], fill=col + (255,))
    letter = (name.strip().lstrip('@')[:1] or '?').upper()
    draw_text(im, (S / 2, S / 2 + S * 0.02), letter, 'inter-bold', S * 0.48, (255, 255, 255, 255), 'mm')
    return im.resize((s, s), Image.LANCZOS)


def _rr(w, h, r, fill, ss=3):
    """Anti-aliased rounded rectangle."""
    w, h = max(1, int(w)), max(1, int(h))
    im = Image.new('RGBA', (w * ss, h * ss), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([0, 0, w * ss - 1, h * ss - 1], int(r * ss), fill=fill)
    return im.resize((w, h), Image.LANCZOS)


def _soft_shadow(w, h, r, blur, opacity=120):
    pad = blur * 3
    im = Image.new('RGBA', (int(w) + pad * 2, int(h) + pad * 2), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([pad, pad, pad + int(w), pad + int(h)], int(r), fill=(0, 0, 0, opacity))
    return im.filter(ImageFilter.GaussianBlur(blur)), pad


def _tick(size, col=(255, 255, 255), width=None):
    s = int(size)
    ss = 3
    im = Image.new('RGBA', (s * ss, s * ss), (0, 0, 0, 0))
    w = int((width or s * 0.16) * ss)
    pts = [(s * 0.12 * ss, s * 0.52 * ss), (s * 0.40 * ss, s * 0.80 * ss), (s * 0.90 * ss, s * 0.22 * ss)]
    ImageDraw.Draw(im).line(pts, fill=tuple(col) + (255,), width=w, joint='curve')
    return im.resize((s, s), Image.LANCZOS)


def _ellipsize(text, fname, size, max_w):
    if text_width(text, fname, size) <= max_w:
        return text
    while text and text_width(text + '...', fname, size) > max_w:
        text = text[:-1]
    return text.rstrip() + '...'


def _lines(text, fname, size, max_w, max_lines):
    ls = wrap(text, fname, size, max_w) or ['']
    if len(ls) > max_lines:
        ls = ls[:max_lines]
        ls[-1] = _ellipsize(ls[-1] + ' ...', fname, size, max_w)
    return [_ellipsize(x, fname, size, max_w) for x in ls]


def _block(lines, fname, size, fill=(255, 255, 255), align='left', pitch=1.0, shadow=0, shadow_alpha=170):
    """Several lines of text in one RGBA image, aligned left/right/center, with an optional soft shadow."""
    f = font(fname, size)
    asc, desc = f.getmetrics()
    lh = int(size * pitch)
    widths = [text_width(l, fname, size) for l in lines]
    pad = shadow * 3 + 4
    w = int(max(widths or [1])) + pad * 2
    h = lh * (len(lines) - 1) + asc + desc + pad * 2
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))

    def draw(target, col, dy=0):
        for i, (l, lw) in enumerate(zip(lines, widths)):
            x = pad if align == 'left' else (w - pad - lw if align == 'right' else (w - lw) / 2)
            draw_text(target, (x, pad + i * lh + dy), l, fname, size, col)
    if shadow:
        sh = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        draw(sh, (0, 0, 0, shadow_alpha), shadow * 0.5)
        im = sh.filter(ImageFilter.GaussianBlur(shadow))
    draw(im, tuple(fill) + (255,))
    return im


def _schedule(times, d, tail=0.4):
    """Scale a list of key times down if they do not fit in the effect duration."""
    need = max(times) + tail
    s = min(1.0, (d - 0.05) / need) if need > 0 else 1.0
    return [t * s for t in times]


def _fast_vignette(c, strength):
    """Darken the edges (cv2, float32, multithreaded) - much cheaper than full-frame numpy broadcasting."""
    if strength <= 0.005:
        return
    key = ('fs_vig', c.W, c.H)
    v = c.shared.get(key)
    if v is None:
        yy, xx = np.ogrid[0:c.H, 0:c.W]
        r = np.sqrt(((xx - c.W / 2) / (c.W * 0.62)) ** 2 + ((yy - c.H / 2) / (c.H * 0.62)) ** 2)
        v = np.clip(r - 0.35, 0, 1).astype(np.float32)
        c.shared[key] = v
    g = cv2.addWeighted(v, -float(strength), v, 0.0, 1.0)
    c.img = cv2.multiply(c.img, cv2.merge([g, g, g]))


def _affine_grade(c, M, k):
    """Blend the frame towards an affine colour transform M (3x4, rows = output r,g,b) by k."""
    if k <= 0.005:
        return
    I = np.hstack([np.eye(3, dtype=np.float32), np.zeros((3, 1), np.float32)])
    T = (I * (1 - k) + np.asarray(M, np.float32) * k).astype(np.float32)
    out = cv2.transform(c.img, T)
    c.img = np.clip(out, 0, 1, out=out)


def _lut_grade(c, lut, k):
    """Blend towards a look defined per output channel as a function of luminance (lut: 256 x 3 uint8)."""
    if k <= 0.005:
        return
    gray = cv2.cvtColor(c.img, cv2.COLOR_RGB2GRAY)
    g8 = cv2.convertScaleAbs(gray, alpha=255.0)
    look = cv2.LUT(cv2.merge([g8, g8, g8]), lut.reshape(1, 256, 3)).astype(np.float32)
    c.img = cv2.addWeighted(c.img, 1.0 - float(k), look, float(k) / 255.0, 0.0)


def _glass_overlay(w, h, r, border):
    """Static parts of a glass panel: rounded mask (L) and a sheen + rim overlay (RGBA)."""
    mask = Image.new('L', (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], int(r), fill=238)
    ov = Image.new('RGBA', (w, h), (255, 255, 255, 0))
    if border:
        sheen = Image.new('L', (w, h), 0)
        ImageDraw.Draw(sheen).rounded_rectangle([0, 0, w - 1, int(h * 0.45)], int(r), fill=int(40 * border))
        ov.putalpha(sheen.filter(ImageFilter.GaussianBlur(max(2, h // 10))))
        ImageDraw.Draw(ov).rounded_rectangle([1, 1, w - 2, h - 2], int(r), outline=(255, 255, 255, int(128 * border)),
                                             width=max(2, int(w * 0.004)))
    return mask, ov


def _fast_glass(c, e, w, h, r, cx, cy, tint=(255, 255, 255), tint_a=0.16, dark=0.0, border=0.55):
    """Frosted glass like core.glass, but blurred at quarter resolution and with cached masks (much faster)."""
    w, h = int(w), int(h)
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    pad = int(c.W * 0.04)
    sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
    sx1, sy1 = min(c.W, x0 + w + pad), min(c.H, y0 + h + pad)
    base = np.full((h, w, 3), 0.4, np.float32)
    if sx1 - sx0 > 8 and sy1 - sy0 > 8:
        crop = c.img[sy0:sy1, sx0:sx1]
        sw, sh = max(2, (sx1 - sx0) // 4), max(2, (sy1 - sy0) // 4)
        small = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), max(1.5, c.W * 0.022 * 0.6 / 4))
        big = cv2.resize(small, (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_LINEAR)
        px0, py0 = x0 - sx0, y0 - sy0
        src = big[max(0, py0):max(0, py0) + h, max(0, px0):max(0, px0) + w]
        src = src[:max(0, h - max(0, -py0)), :max(0, w - max(0, -px0))]      # panel partly off the top / left edge
        base[max(0, -py0):max(0, -py0) + src.shape[0], max(0, -px0):max(0, -px0) + src.shape[1]] = src
    t = np.array(tint, np.float32) / 255
    base = cv2.addWeighted(base, (1 - tint_a) * (1 - dark) * 1.04, np.zeros_like(base) + t, tint_a * (1 - dark) * 1.04,
                           0.02)
    im = Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8)).convert('RGBA')
    mask, ov = cached(e, ('glass', w, h, int(r), border), lambda: _glass_overlay(w, h, r, border))
    im.putalpha(mask)
    if border:
        im.alpha_composite(ov)
        im.putalpha(mask)
    return im


def _np(e, key, build):
    """Cache a static PIL layer as a float array so core.comp skips the conversion every frame."""
    return cached(e, ('np',) + tuple(key if isinstance(key, tuple) else (key,)),
                  lambda: np.asarray(build(), np.float32) / 255.0)


# =====================================================================
# 1. comment-box
# =====================================================================
def _cb_build(c, e):
    u = _u(c)
    text = e.s('text', 'CODES')
    handle = e.s('handle', 'you')
    reply = e.s('reply', '')
    rhandle = e.s('reply_handle', 'creator')
    accent = rgb(e.o.get('color'), (0, 149, 246))
    W = int(c.W * 0.88)
    pad = int(40 * u)
    L = {'W': W, 'pad': pad, 'accent': accent, 'div_y': int(118 * u)}
    # rows
    av = int(92 * u)
    tx = pad + av + int(26 * u)
    tw = W - tx - pad
    csz = int(52 * u)
    clines = _lines(text, 'inter-medium', csz, tw, 2)
    row = Image.new('RGBA', (W, 10), (0, 0, 0, 0))
    hd = _txt(handle, 'inter-bold', int(34 * u), (235, 235, 240))
    now = _txt('now', 'inter', int(30 * u), (142, 142, 147))
    body = _block(clines, 'inter-semi', csz, (255, 255, 255), pitch=1.22)
    rh = max(av, hd.height + int(4 * u) + body.height - 8)
    row = Image.new('RGBA', (W, rh), (0, 0, 0, 0))
    row.alpha_composite(_avatar(av, handle), (pad, 0))
    row.alpha_composite(hd, (tx, 0))
    row.alpha_composite(now, (tx + hd.width + int(16 * u), int(2 * u)))
    row.alpha_composite(body, (tx - 4, hd.height + int(4 * u) - 4))
    L['row'] = row
    rrow = None
    if reply:
        rav = int(60 * u)
        rx = pad + int(110 * u)
        rtx = rx + rav + int(20 * u)
        rsz = int(38 * u)
        rlines = _lines(reply, 'inter-medium', rsz, W - rtx - pad, 2)
        rhd = _txt(rhandle, 'inter-bold', int(28 * u), (235, 235, 240))
        rnow = _txt('now', 'inter', int(26 * u), (142, 142, 147))
        rbody = _block(rlines, 'inter-medium', rsz, (240, 240, 245), pitch=1.22)
        rrh = max(rav, rhd.height + int(2 * u) + rbody.height - 8)
        rrow = Image.new('RGBA', (W, rrh), (0, 0, 0, 0))
        rrow.alpha_composite(_avatar(rav, rhandle), (rx, 0))
        rrow.alpha_composite(rhd, (rtx, 0))
        rrow.alpha_composite(rnow, (rtx + rhd.width + int(14 * u), int(2 * u)))
        rrow.alpha_composite(rbody, (rtx - 4, rhd.height + int(2 * u) - 4))
    L['rrow'] = rrow
    # vertical layout
    title_y = int(48 * u)
    div_y = int(118 * u)
    list_y = div_y + int(30 * u)
    list_h = row.height + ((int(26 * u) + rrow.height) if rrow is not None else 0)
    bar_y = list_y + list_h + int(30 * u)
    bar_h = int(108 * u)
    H = bar_y + bar_h + pad
    L.update(title_y=title_y, list_y=list_y, list_h=list_h, bar_y=bar_y, bar_h=bar_h, H=H)
    r = int(46 * u)
    bx0, bx1 = pad - int(8 * u), W - pad + int(8 * u)
    bav = int(66 * u)
    post = _txt('Post', 'inter-bold', int(38 * u), (255, 255, 255))
    pw, ph = post.width + int(52 * u), int(76 * u)
    px = bx1 - int(16 * u) - pw
    L.update(post=post, pw=pw, ph=ph, px=px, py=bar_y + (bar_h - ph) // 2,
             in_x=bx0 + int(20 * u) + bav + int(22 * u), in_w=px - (bx0 + int(20 * u) + bav + int(22 * u)) - int(16 * u),
             in_sz=int(42 * u))
    L['post_dim'] = _txt('Post', 'inter-bold', int(38 * u), accent, 120)
    L['post_on'] = _txt('Post', 'inter-bold', int(38 * u), accent, 255)
    L['ph_text'] = _txt('Add a comment...', 'inter-medium', int(40 * u), (142, 142, 147))
    L['empty'] = _txt('No comments yet', 'inter-medium', int(36 * u), (120, 120, 126))
    L['pill'] = _rr(pw, ph, ph // 2, accent + (255,))
    sh, spad = _soft_shadow(W, H, r, int(26 * u), 150)
    L['shadow'], L['spad'] = sh, spad
    L['text'] = text
    return L


@effect('comment-box', 'a dark comment sheet slides in above your head, your comment types itself and gets posted',
        {'text': 'the comment that types itself (CODES)', 'handle': 'name on the comment and the avatar letter (you)',
         'reply': 'optional reply that appears under it (none)', 'reply_handle': 'name on the reply (creator)',
         'color': 'Post button colour (blue)', 'x': 'card centre x as a fraction (0.5)',
         'y': 'card centre as a fraction of the height (auto, above the head)'})
def fx_comment_box(c, e):
    L = cached(e, 'cb', lambda: _cb_build(c, e))
    u = _u(c)
    text = L['text']
    n = len(text)
    tch = clamp(1.4 / max(n, 1), 0.06, 0.13)
    t_t0 = 0.55
    t_t1 = t_t0 + n * tch
    t_post = t_t1 + 0.35
    t_show = t_post + 0.22
    t_reply = t_show + 0.9
    keys = [t_t0, t_t1, t_post, t_show] + ([t_reply] if L['rrow'] is not None else [])
    keys = _schedule(keys, e.d, 0.75)
    t_t0, t_t1, t_post, t_show = keys[:4]
    t_reply = keys[4] if len(keys) > 4 else 1e9
    lt = c.lt
    k_in = ease_out(lt / 0.38)
    k_out = clamp((e.d - lt) / 0.3)
    if k_in <= 0 or k_out <= 0:
        return
    W, H = L['W'], L['H']
    card = cached(e, 'cb_card', lambda: _cb_card(L, u))
    im = card.copy()
    # --- list area
    posted = ease_out((lt - t_show) / 0.35)
    gone = clamp((lt - t_post) / 0.15)
    if gone < 1:
        em = L['empty']
        _paste(im, em, (W - em.width) / 2, L['list_y'] + (L['list_h'] - em.height) / 2, 1 - gone)
    if posted > 0:
        _paste(im, L['row'], 0, L['list_y'] + int(40 * u) * (1 - posted), posted)
    if L['rrow'] is not None:
        rk = ease_out((lt - t_reply) / 0.35)
        if rk > 0:
            _paste(im, L['rrow'], int(30 * u) * (1 - rk), L['list_y'] + L['row'].height + int(26 * u), rk)
    # --- input bar
    d = ImageDraw.Draw(im)
    bar_mid = L['bar_y'] + L['bar_h'] / 2
    typed_n = 0 if lt < t_t0 else min(n, int((lt - t_t0) / max(1e-3, (t_t1 - t_t0) / max(n, 1))) + 1)
    if lt >= t_t1:
        typed_n = n
    cleared = lt >= t_show
    caret_on = (t_t0 - 0.2 <= lt < t_t1 + 0.05) or (int(lt * 2.6) % 2 == 0)
    cx = L['in_x']
    if cleared or typed_n == 0:
        ph = L['ph_text']
        _paste(im, ph, L['in_x'], bar_mid - ph.height / 2 - 2 * u, 1.0)
    else:
        sub = text[:typed_n]
        ti = cached(e, ('typed', typed_n), lambda: _txt(sub, 'inter-semi', L['in_sz'], (255, 255, 255)))
        if ti.width > L['in_w']:
            ti = ti.crop((ti.width - L['in_w'], 0, ti.width, ti.height))
        _paste(im, ti, L['in_x'], bar_mid - ti.height / 2 - 2 * u)
        cx = L['in_x'] + ti.width
    if caret_on and not cleared:
        d.rounded_rectangle([cx + 3 * u, bar_mid - 26 * u, cx + 7 * u, bar_mid + 26 * u], int(2 * u),
                            fill=L['accent'] + (255,))
    # --- post button
    press = (lt - t_post) / 0.32
    px, py, pw, ph_ = L['px'], L['py'], L['pw'], L['ph']
    p = L['post']
    if 0 <= press < 1:
        bump = 1 + 0.12 * math.sin(press * math.pi)
        pill = L['pill'].resize((int(pw * bump), int(ph_ * bump)), Image.BILINEAR)
        _paste(im, pill, px + (pw - pill.width) / 2, py + (ph_ - pill.height) / 2, min(1, (1 - press) * 3))
        _paste(im, p, px + (pw - p.width) / 2, py + (ph_ - p.height) / 2)
    else:
        lab = L['post_on'] if (typed_n > 0 and not cleared) else L['post_dim']
        _paste(im, lab, px + (pw - lab.width) / 2, py + (ph_ - lab.height) / 2)
    # --- place: above the head, scaled down if it would not fit
    top_m = c.H * 0.04
    avail = head_top(c) - top_m - c.H * 0.012
    s = clamp(avail / H, 0.72, 1.0)
    if e.has('y'):
        cy = e.f('y', 0.2) * c.H
    else:
        cy = top_m + H * s / 2
    cx_ = clamp(e.f('x', 0.5), 0, 1) * c.W
    cx_ = clamp(cx_, W * s / 2 + c.W * 0.02, c.W - W * s / 2 - c.W * 0.02)
    slide = (1 - k_in) * c.H * 0.06
    alpha = min(1.0, k_in * 1.4) * k_out
    mode = 'back' if cy + H * s / 2 > head_top(c) - 4 else 'front'
    sh, spad = L['shadow'], L['spad']
    place(c, sh, cx_, cy + slide + 10 * u * s, s, 0, alpha * 0.9, mode)
    place(c, im, cx_, cy + slide, s, 0, alpha, mode)


def _cb_card(L, u):
    W, H, pad = L['W'], L['H'], L['pad']
    r = int(46 * u)
    base = _rr(W, H, r, (24, 24, 27, 246))
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([W / 2 - 50 * u, 18 * u, W / 2 + 50 * u, 28 * u], int(5 * u), fill=(90, 90, 96, 255))
    t = _txt('Comments', 'inter-bold', int(40 * u), (255, 255, 255))
    base.alpha_composite(t, (int((W - t.width) / 2), L['title_y']))
    d.line([(0, int(118 * u)), (W, int(118 * u))], fill=(255, 255, 255, 28), width=max(1, int(2 * u)))
    bx0, bx1 = pad - int(8 * u), W - pad + int(8 * u)
    base.alpha_composite(_rr(bx1 - bx0, L['bar_h'], L['bar_h'] // 2, (44, 44, 48, 255)), (bx0, L['bar_y']))
    bav = int(66 * u)
    handle_av = L['row'].crop((pad, 0, pad + int(92 * u), int(92 * u))).resize((bav, bav), Image.LANCZOS)
    base.alpha_composite(handle_av, (bx0 + int(20 * u), L['bar_y'] + (L['bar_h'] - bav) // 2))
    return base


# =====================================================================
# 2. messages
# =====================================================================
def _msg_icon(s, col=(52, 199, 89)):
    S = s * 3
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    grad = np.zeros((S, S, 4), np.uint8)
    top = np.array([min(255, col[0] + 40), min(255, col[1] + 25), min(255, col[2] + 30)], np.float32)
    bot = np.array(col, np.float32) * 0.88
    k = np.linspace(0, 1, S)[:, None, None]
    grad[..., :3] = (top * (1 - k) + bot * k).astype(np.uint8)
    grad[..., 3] = 255
    g = Image.fromarray(grad, 'RGBA')
    m = Image.new('L', (S, S), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, S - 1, S - 1], int(S * 0.23), fill=255)
    im.paste(g, (0, 0), m)
    d = ImageDraw.Draw(im)
    bx0, by0, bx1, by1 = S * 0.18, S * 0.22, S * 0.82, S * 0.70
    d.ellipse([bx0, by0, bx1, by1], fill=(255, 255, 255, 255))
    d.polygon([(S * 0.30, S * 0.60), (S * 0.22, S * 0.82), (S * 0.46, S * 0.66)], fill=(255, 255, 255, 255))
    return im.resize((s, s), Image.LANCZOS)


def _msg_content(c, title, msg, bw, dark):
    u = _u(c)
    pad = int(34 * u)
    ic = int(112 * u)
    tx = pad + ic + int(26 * u)
    tw = bw - tx - pad
    main = (20, 20, 22) if not dark else (255, 255, 255)
    sub = (95, 95, 100) if not dark else (190, 190, 196)
    msz = int(44 * u)
    lines = _lines(msg, 'inter-medium', msz, tw, 2)
    tt = _txt(_ellipsize(title, 'inter-bold', int(42 * u), tw - 110 * u), 'inter-bold', int(42 * u), main)
    now = _txt('now', 'inter-medium', int(32 * u), sub)
    body = _block(lines, 'inter-medium', msz, main, pitch=1.2)
    h = pad * 2 + tt.height + body.height - 8 - int(4 * u)
    h = max(h, ic + pad * 2)
    im = Image.new('RGBA', (bw, h), (0, 0, 0, 0))
    im.alpha_composite(_msg_icon(ic), (pad, (h - ic) // 2))
    ty = (h - (tt.height + body.height - 8 - int(4 * u))) // 2
    im.alpha_composite(tt, (tx, ty))
    im.alpha_composite(now, (bw - pad - now.width, ty + int(3 * u)))
    im.alpha_composite(body, (tx - 4, ty + tt.height - int(4 * u) - 4))
    return im


@effect('messages', 'phone message notifications pop in one after another and stack, clear of your face',
        {'text': 'messages, separated by | (New message|You have 2 new messages)',
         'title': 'sender / app name on each banner (Messages)',
         'pos': 'top or bottom (top)', 'y': 'top of the stack as a fraction of the height (auto)',
         'dark': '1 for dark glass banners (0)', 'gap': 'seconds between banners (auto)'})
def fx_messages(c, e):
    u = _u(c)
    msgs = e.list('text', 'New message|You have 2 new messages') or ['New message']
    title = e.s('title', 'Messages')
    dark = e.f('dark', 0) > 0.5
    bw = int(c.W * 0.92)
    r = int(50 * u)
    contents = cached(e, 'mc', lambda: [_msg_content(c, title, m, bw, dark) for m in msgs])
    n = len(msgs)
    gap_t = e.f('gap', 0) or clamp((e.d * 0.55) / max(n, 1), 0.35, 1.0)
    starts = [0.1 + i * gap_t for i in range(n)]
    lt = c.lt
    k_out = clamp((e.d - lt) / 0.3)
    if k_out <= 0:
        return
    vgap = int(22 * u)
    bottom = e.s('pos', 'top').lower().startswith('b')
    if bottom:
        anchor = c.H * 0.94
        limit = c.fy + c.fw * 0.95
    else:
        anchor = e.f('y', 0.045) * c.H
        limit = head_top(c) - c.H * 0.01
    cx = c.W / 2
    peek = 24 * u
    # pass 1 (newest to oldest): where each banner sits; overflow tucks behind the newer one above it
    lay = {}
    prev_edge = None   # outer edge (bottom in top mode, top in bottom mode) of the newer banner
    tucked = 0
    for i in range(n - 1, -1, -1):
        age = lt - starts[i]
        if age < 0:
            continue
        h = contents[i].height
        push = 0.0
        for j in range(i + 1, n):
            aj = lt - starts[j]
            if aj > 0:
                push += (contents[j].height + vgap) * ease_out(aj / 0.28)
        if bottom:
            y_top = anchor - push - h
            over = max(0.0, limit - y_top)
        else:
            y_top = anchor + push
            over = max(0.0, y_top + h - limit)
        f = clamp(over / (h * 0.15))
        s_t, a_t, ft = 1.0, 1.0, 0.0
        if f > 0 and prev_edge is not None:
            ty = (prev_edge - h + peek) if not bottom else (prev_edge - peek)
            y_top = lerp(y_top, ty, ease_in_out(f))
            s_t = 1 - 0.06 * f
            ft = f
            a_t = 1 - 0.25 * f if tucked == 0 else 1 - f
            tucked += 1 if f >= 1 else 0
        elif f > 0:
            a_t = 1 - f
        lay[i] = (y_top, s_t, a_t, ft)
        prev_edge = (y_top + h) if not bottom else y_top
        if f > 0:
            prev_edge = None if tucked > 1 else prev_edge
    # pass 2 (oldest first so newer banners sit on top)
    for i in range(n):
        if i not in lay:
            continue
        age = lt - starts[i]
        im = contents[i]
        h = im.height
        y_top, s_t, a_t, ft = lay[i]
        if a_t <= 0.01:
            continue
        pop = age / 0.5
        s = (0.62 + 0.38 * ease_back(pop, 2.4) if pop < 1 else 1.0) * s_t
        a = clamp(age / 0.15) * a_t * k_out
        drop = (1 - ease_out(age / 0.35)) * (40 * u) * (1 if bottom else -1)
        cy = y_top + h / 2 + drop
        # one cached halo layer (soft drop shadow + white glow) that flares on the pop and settles
        gk = 0.55 + 0.45 * (1 - ease_out(age / 0.7))
        halo = cached(e, ('halo', h), lambda h=h: _halo(bw, h, r, u, dark))
        if abs(s - 1) < 0.004:
            hn = _np(e, ('halo', h), lambda: halo)
            comp(c, hn, cx - hn.shape[1] / 2, cy - hn.shape[0] / 2 + 6 * u, a * gk)
        else:
            place(c, halo, cx, cy + 6 * u * s, s, 0, a * gk)
        if dark:
            g = _fast_glass(c, e, bw, h, r, cx, cy, tint=(20, 20, 24), tint_a=0.55, dark=0.15, border=0.35)
        else:
            g = _fast_glass(c, e, bw, h, r, cx, cy, tint=(252, 252, 254), tint_a=0.84, border=0.8)
        g.alpha_composite(_alpha(im, 1 - ft), (0, 0))
        place(c, g, cx, cy, s, 0, a)


def _halo(w, h, r, u, dark):
    blur = int(30 * u)
    gl = _soft_glow(w, h, r, blur)
    if dark:
        gl.putalpha(gl.getchannel('A').point(lambda v: int(v * 0.6)))
    sh, spad = _soft_shadow(w, h, r, int(22 * u), 90)
    out = Image.new('RGBA', (max(gl.width, sh.width), max(gl.height, sh.height) + int(12 * u)), (0, 0, 0, 0))
    out.alpha_composite(sh, ((out.width - sh.width) // 2, (out.height - sh.height) // 2 + int(6 * u)))
    out.alpha_composite(gl, ((out.width - gl.width) // 2, (out.height - gl.height) // 2 - int(6 * u)))
    return out


def _soft_glow(w, h, r, blur):
    pad = blur * 3
    im = Image.new('RGBA', (int(w) + pad * 2, int(h) + pad * 2), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([pad - blur * 0.4, pad - blur * 0.4, pad + w + blur * 0.4,
                                          pad + h + blur * 0.4], int(r), fill=(255, 255, 255, 170))
    return im.filter(ImageFilter.GaussianBlur(blur))


# =====================================================================
# 3. tap
# =====================================================================
def _cursor(size):
    s = int(size)
    ss = 4
    S = s * ss
    pts = [(0, 0), (0, 0.80), (0.21, 0.62), (0.35, 0.95), (0.49, 0.89), (0.35, 0.57), (0.60, 0.57)]
    o = 0.06 * S
    P = [(o + x * S * 0.9, o + y * S * 0.9) for x, y in pts]
    im = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.polygon(P, fill=(255, 255, 255, 255), outline=(15, 15, 15, 255), width=int(S * 0.045))
    im = im.resize((s, s), Image.LANCZOS)
    return shadowed(im, max(3, s // 12), max(2, s // 16), 140)


def _pill_btn(c, label, fill, txt_col, tick=False):
    u = _u(c)
    sz = int(68 * u)
    t = _txt(label, 'inter-bold', sz, txt_col)
    tk = _tick(int(56 * u), txt_col, 9 * u) if tick else None
    h = int(156 * u)
    inner = t.width + (tk.width + int(18 * u) if tk else 0)
    w = inner + int(170 * u)
    im = _rr(w, h, h // 2, tuple(fill) + (255,))
    ImageDraw.Draw(im).rounded_rectangle([1, 1, w - 2, h - 2], h // 2, outline=(255, 255, 255, 80 if tick else 50),
                                         width=max(2, int(4 * u)))
    # soft top sheen
    sheen = _rr(w - int(16 * u), h // 2 - int(6 * u), h // 2 - 8 * u, (255, 255, 255, 34))
    im.alpha_composite(sheen, (int(8 * u), int(6 * u)))
    x = (w - inner) // 2
    if tk:
        im.alpha_composite(tk, (x, (h - tk.height) // 2))
        x += tk.width + int(16 * u)
    im.alpha_composite(t, (x, (h - t.height) // 2 - int(3 * u)))
    return shadowed(im, int(20 * u), int(10 * u), 130)


@effect('tap', 'a Follow button pops up, a cursor taps it and it flips to Following with a tick',
        {'text': 'button label (Follow)', 'done': 'label after the tap (Following)',
         'x': 'button centre x as a fraction (face x)', 'y': 'button centre y as a fraction (chest)',
         'at': 'seconds from the effect start when the tap lands (40% through)', 'color': 'button colour (blue)'})
def fx_tap(c, e):
    u = _u(c)
    accent = rgb(e.o.get('color'), (0, 149, 246))
    b1 = cached(e, 'b1', lambda: _pill_btn(c, e.s('text', 'Follow'), accent, (255, 255, 255)))
    b2 = cached(e, 'b2', lambda: _pill_btn(c, e.s('done', 'Following'), (62, 62, 68), (255, 255, 255), True))
    cur = cached(e, 'cur', lambda: _cursor(int(124 * u)))
    lt = c.lt
    at = e.f('at', e.d * 0.4) if e.has('at') else e.d * 0.4
    at = clamp(at, 0.55, max(0.55, e.d - 0.5))
    k_out = clamp((e.d - lt) / 0.3)
    if k_out <= 0:
        return
    px = (e.f('x', 0) * c.W) if e.has('x') else c.fx
    py = (e.f('y', 0) * c.H) if e.has('y') else c.fy + c.fw * 1.45
    px = clamp(px, b2.width / 2 + c.W * 0.02, c.W - b2.width / 2 - c.W * 0.02)
    py = clamp(py, b2.height / 2 + c.H * 0.03, c.H * 0.92 - b2.height / 2)
    # --- button state
    pop = ease_back(lt / 0.38, 2.0)
    q = lt - at
    sx = sy = 1.0
    btn = b1
    if q >= 0:
        if q < 0.1:
            k = ease_out(q / 0.1)
            sx, sy = 1 + 0.07 * k, 1 - 0.2 * k
        elif q < 0.2:
            k = ease_in_out((q - 0.1) / 0.1)
            sx, sy = 1.07 - 0.03 * k, 0.8 * (1 - k)
        else:
            btn = b2
            k = ease_back((q - 0.2) / 0.3, 2.2)
            sx, sy = lerp(1.04, 1.0, clamp(k)), max(0.02, k)
    s = pop
    if s > 0.01:
        w, h = max(1, int(btn.width * s * sx)), max(1, int(btn.height * s * sy))
        bi = btn.resize((w, h), Image.BILINEAR)
        place(c, bi, px, py, 1.0, 0, clamp(lt / 0.12) * k_out, 'guard')
    # --- ripple
    if 0 <= q < 0.6:
        k = ease_out(q / 0.6)
        rad = lerp(30 * u, b1.width * 0.62, k)
        a = int(230 * (1 - q / 0.6))
        sz = int(rad * 2 + 20 * u)
        rim = Image.new('RGBA', (sz, sz), (0, 0, 0, 0))
        dr = ImageDraw.Draw(rim)
        m = sz / 2
        dr.ellipse([m - rad, m - rad, m + rad, m + rad], outline=(255, 255, 255, a), width=max(3, int(8 * u * (1 - k) + 3)))
        r2 = rad * 0.55
        dr.ellipse([m - r2, m - r2, m + r2, m + r2], fill=(255, 255, 255, int(a * 0.25)))
        place(c, rim, px, py, 1.0, 0, k_out, 'guard')
    # --- cursor: arcs in, taps, drifts away
    tip_x, tip_y = px + 6 * u, py + 4 * u
    sx0 = clamp(px + c.W * 0.38, 0, c.W - 40 * u)
    sy0 = clamp(py + c.H * 0.22, 0, c.H - 40 * u)
    t0, t1 = 0.25, at - 0.06
    if lt < t0:
        return
    if lt < t1:
        k = ease_in_out((lt - t0) / max(0.05, t1 - t0))
        ctrl = (lerp(sx0, tip_x, 0.15) + c.W * 0.05, lerp(sy0, tip_y, 0.75))
        x = (1 - k) ** 2 * sx0 + 2 * (1 - k) * k * ctrl[0] + k ** 2 * tip_x
        y = (1 - k) ** 2 * sy0 + 2 * (1 - k) * k * ctrl[1] + k ** 2 * tip_y
    else:
        k = ease_out((lt - at - 0.25) / 0.6)
        x, y = tip_x + k * 70 * u, tip_y + k * 90 * u
    press = 1.0
    if -0.06 <= q < 0.16:
        press = 1 - 0.18 * math.sin(clamp((q + 0.06) / 0.22) * math.pi)
    ca = clamp((lt - t0) / 0.15) * k_out
    # cursor image tip sits at its own pad offset
    cs = int(124 * u)
    pad = max(3, cs // 12) * 2 + max(2, cs // 16)
    off = pad + 0.06 * cs
    ci = cur if press > 0.995 else cur.resize((int(cur.width * press), int(cur.height * press)), Image.BILINEAR)
    comp(c, ci, x - off * press, y - off * press, ca, 'front')


# =====================================================================
# 4. cover-star
# =====================================================================
def _barcode(c, seed):
    u = _u(c)
    w, h = int(210 * u), int(150 * u)
    im = _rr(w, h, int(6 * u), (255, 255, 255, 250))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(seed)
    x = int(16 * u)
    bh = int(92 * u)
    while x < w - int(18 * u):
        bwid = int(rng.choice([1, 1, 2, 3]) * max(1, 2.2 * u))
        if rng.random() < 0.62:
            d.rectangle([x, int(14 * u), x + bwid - 1, int(14 * u) + bh], fill=(10, 10, 10, 255))
        x += bwid + max(1, int(1.6 * u))
    digits = ''.join(str(int(v)) for v in rng.integers(0, 10, 12))
    t = _txt(digits[0] + ' ' + digits[1:6] + ' ' + digits[6:11] + ' ' + digits[11], 'mono-bold', int(19 * u),
             (10, 10, 10))
    im.alpha_composite(t, ((w - t.width) // 2, int(112 * u)))
    return im


def _masthead(c, e, word, col, avail_h):
    im = fit_text(word, c.W * 0.93, 'playfair-black', int(c.W * 0.5), fill=col, shadow=int(6 * _u(c)), shadow_alpha=90)
    # stretch tall if there is room above the head (condensed editorial look)
    stretch = clamp(avail_h / max(1, im.height), 1.0, 1.9)
    if stretch > 1.02:
        im = im.resize((im.width, int(im.height * stretch)), Image.LANCZOS)
    return im


@effect('cover-star', 'the frame becomes a magazine cover: big masthead behind your head, cover lines and a barcode',
        {'text': 'masthead title (EDITS)', 'issue': 'issue line under the masthead (ISSUE 01)',
         'lines': 'three cover lines separated by | (The new way to edit|One line of text|No timeline)',
         'color': 'masthead colour (white)', 'accent': 'cover-line accent colour (red)'})
def fx_cover_star(c, e):
    u = _u(c)
    lt = c.lt
    k_out = clamp((e.d - lt) / 0.3)
    if k_out <= 0:
        return
    kg = ease_out(lt / 0.35) * k_out
    # warm editorial grade
    if kg > 0:
        d = np.array([1.08, 1.0, 0.86]) * 1.1
        _affine_grade(c, [[d[0], 0, 0, -0.028], [0, d[1], 0, -0.028], [0, 0, d[2], -0.028]], kg)
        _fast_vignette(c, 0.28 * kg)
    word = e.s('text', 'EDITS').upper()
    col = rgb(e.o.get('color'), (255, 255, 255))
    acc = rgb(e.o.get('accent'), (230, 49, 47))
    top = c.H * 0.03
    ht = head_top(c)
    mh = cached(e, 'mh', lambda: _masthead(c, e, word, col, (ht + c.fw * 0.35) - top - c.H * 0.045))
    # masthead wipe (left to right, soft edge)
    wk = ease_in_out((lt - 0.08) / 0.5)
    if wk > 0:
        im = _np(e, 'mh', lambda: mh)
        if wk < 1:
            cut = max(1, int(mh.width * wk))
            im = im[:, :cut].copy()
            im[..., 3] *= np.clip((cut - np.arange(cut)) / max(1, 40 * u), 0, 1).astype(np.float32)[None, :]
        _comp_behind_head(c, im, (c.W - mh.width) / 2, top + c.H * 0.035, k_out)
    # issue line, tracked caps between two rules, above the masthead
    ik = ease_out((lt - 0.4) / 0.3) * k_out
    if ik > 0:
        il = _np(e, 'issue', lambda: _issue_bar(c, e.s('issue', 'ISSUE 01'), col))
        comp(c, il, (c.W - il.shape[1]) / 2, top, ik, 'front')
    # cover lines
    lines = (e.list('lines', 'The new way to edit|One line of text|No timeline') + ['', '', ''])[:3]
    left_w = max(c.W * 0.25, c.fx - c.fw * 0.62 - c.W * 0.06)
    right_w = max(c.W * 0.25, c.W - (c.fx + c.fw * 0.62) - c.W * 0.06)
    mx = c.W * 0.045
    specs = [
        (lines[0], 'left', left_w, int(78 * u), mx, c.fy - c.fw * 0.2),
        (lines[1], 'right', right_w, int(78 * u), c.W - mx, c.fy + c.fw * 0.6),
        (lines[2], 'left', c.W * 0.64, int(116 * u), mx, c.H * 0.80),
    ]
    for i, (txt, align, mw, sz, ax, ay) in enumerate(specs):
        if not txt:
            continue
        k = ease_out((lt - 0.6 - i * 0.2) / 0.35) * k_out
        if k <= 0:
            continue
        im = _np(e, ('cl', i), lambda txt=txt, align=align, mw=mw, sz=sz, i=i:
                 _cover_line(c, txt, align, mw, sz, acc, i))
        ih, iw = im.shape[:2]
        slide = (1 - k) * 50 * u * (-1 if align == 'left' else 1)
        x = ax + slide if align == 'left' else ax - iw + slide
        y = clamp(ay - ih / 2, c.H * 0.03, c.H * 0.97 - ih)
        comp(c, im, x, y, k, 'guard')
    bk = ease_out((lt - 1.1) / 0.3) * k_out
    if bk > 0:
        bc = _np(e, 'bar', lambda: shadowed(_barcode(c, _seed(word)), int(10 * u), int(5 * u), 120))
        comp(c, bc, c.W - bc.shape[1] - c.W * 0.03, c.H * 0.965 - bc.shape[0], bk, 'front')


def _comp_behind_head(c, layer, x, y, alpha):
    """Like comp(mode='back') but only hides the layer where the person's head/shoulders are, so stray
    mask specks elsewhere in the background never punch holes in it."""
    L = np.asarray(layer, np.float32) / 255.0 if isinstance(layer, Image.Image) else layer
    h, w = L.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(c.W, x + w), min(c.H, y + h)
    if x1 <= x0 or y1 <= y0 or alpha <= 0:
        return
    L = L[y0 - y:y1 - y, x0 - x:x1 - x]
    a = L[..., 3] * alpha
    yy, xx = np.ogrid[y0:y1, x0:x1]
    zone = (np.abs(xx - c.fx) < c.fw * 1.25) & (yy > head_top(c) - c.fw * 0.35)
    if zone.any():
        a = a * (1 - c.m[y0:y1, x0:x1] * zone)
    a = a[..., None]
    dst = c.img[y0:y1, x0:x1]
    dst[:] = dst * (1 - a) + L[..., :3] * a


def _issue_bar(c, issue, col):
    u = _u(c)
    t = text_image(issue.upper(), 'inter-bold', int(30 * u), fill=col, tracking=0.32, shadow=int(3 * u))
    w = int(c.W * 0.9)
    im = Image.new('RGBA', (w, t.height + 8), (0, 0, 0, 0))
    im.alpha_composite(t, ((w - t.width) // 2, 4))
    d = ImageDraw.Draw(im)
    ym = im.height // 2
    gap = int(28 * u)
    lw = max(2, int(3 * u))
    d.line([(0, ym), ((w - t.width) // 2 - gap, ym)], fill=col + (220,), width=lw)
    d.line([((w + t.width) // 2 + gap, ym), (w, ym)], fill=col + (220,), width=lw)
    return im


def _cover_line(c, txt, align, max_w, size, acc, idx):
    u = _u(c)
    words = txt.upper()
    lines = wrap(words, 'anton', size, max_w)
    if len(lines) > 4:
        size = int(size * 0.8)
        lines = wrap(words, 'anton', size, max_w)
    body = _block(lines, 'anton', size, (255, 255, 255), align=align, pitch=1.04, shadow=int(7 * u), shadow_alpha=200)
    bar_w, bar_h = int(90 * u), int(12 * u)
    num = _txt('0%d' % (idx + 1), 'mono-bold', int(34 * u), acc)
    im = Image.new('RGBA', (max(body.width, bar_w + num.width + 30), body.height + bar_h + int(18 * u)), (0, 0, 0, 0))
    pad = int(7 * u) * 3 + 4
    if align == 'left':
        ImageDraw.Draw(im).rectangle([pad, int(4 * u), pad + bar_w, int(4 * u) + bar_h], fill=acc + (255,))
        im.alpha_composite(num, (pad + bar_w + int(14 * u), int(4 * u) + bar_h // 2 - num.height // 2))
        im.alpha_composite(body, (0, bar_h + int(10 * u)))
    else:
        x1 = im.width - pad
        ImageDraw.Draw(im).rectangle([x1 - bar_w, int(4 * u), x1, int(4 * u) + bar_h], fill=acc + (255,))
        im.alpha_composite(num, (x1 - bar_w - int(14 * u) - num.width, int(4 * u) + bar_h // 2 - num.height // 2))
        im.alpha_composite(body, (im.width - body.width, bar_h + int(10 * u)))
    return im


# =====================================================================
# 5. timeline
# =====================================================================
def _parse_tc(s):
    try:
        parts = [float(p) for p in str(s).replace(';', ':').split(':') if p != '']
    except ValueError:
        return 0.0, 0
    if not all(abs(p) < 1e7 for p in parts):        # nan / inf / absurd numbers: start from zero
        return 0.0, 0
    if len(parts) == 4:
        h, m, sec, f = parts
        return h * 3600 + m * 60 + sec, f
    if len(parts) == 3:
        m, sec, f = parts
        return m * 60 + sec, f
    if len(parts) == 2:
        return parts[0] * 60 + parts[1], 0
    return (parts[0] if parts else 0.0), 0


def _tl_panel(c, e):
    """Static timeline content: ruler, track labels, clips. Returns dict with image and clip rects."""
    u = _u(c)
    W = int(c.W - 56 * u)
    H = int(420 * u)
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lab_w = int(92 * u)
    x0, x1 = lab_w + int(10 * u), W - int(22 * u)
    ruler_y = int(22 * u)
    ruler_h = int(46 * u)
    # ruler
    n_ticks = 40
    for i in range(n_ticks + 1):
        x = x0 + (x1 - x0) * i / n_ticks
        big = i % 8 == 0
        d.line([(x, ruler_y + ruler_h - (22 if big else 10) * u), (x, ruler_y + ruler_h)],
               fill=(255, 255, 255, 150 if big else 70), width=max(1, int(2 * u)))
        if big and i < n_ticks:
            t = _txt('00:%02d' % (i // 8 * 2), 'mono', int(20 * u), (200, 200, 205))
            im.alpha_composite(t, (int(x + 6 * u), ruler_y - int(2 * u)))
    tracks = [('V2', (164, 107, 255)), ('V1', (61, 139, 255)), ('A1', (52, 199, 89))]
    row_h = int(92 * u)
    gap = int(14 * u)
    ty0 = ruler_y + ruler_h + int(18 * u)
    rng = np.random.default_rng(_seed(e.s('text', 'Edited in Claude')))
    stills = c.stills or []
    rects = []
    for ti, (name, col) in enumerate(tracks):
        y = ty0 + ti * (row_h + gap)
        d.rounded_rectangle([0, y, lab_w, y + row_h], int(12 * u), fill=(255, 255, 255, 16))
        t = _txt(name, 'mono-bold', int(28 * u), (220, 220, 226))
        im.alpha_composite(t, ((lab_w - t.width) // 2, y + (row_h - t.height) // 2))
        d.rectangle([x0, y, x1, y + row_h], fill=(255, 255, 255, 9))
        x = x0 + (rng.uniform(0.02, 0.12) * (x1 - x0) if ti == 0 else 0)
        si = ti
        while x < x1 - 30 * u:
            seg = (x1 - x0) * (rng.uniform(0.16, 0.34) if ti != 0 else rng.uniform(0.12, 0.22))
            xe = min(x1, x + seg)
            cw = int(xe - x - 6 * u)
            if cw < 20 * u:
                break
            clip = _rr(cw, row_h, int(12 * u), col + (235,))
            cd = ImageDraw.Draw(clip)
            if name == 'V1' and stills:
                th_w = int(row_h * 0.9)
                tx = int(6 * u)
                while tx < cw - 6 * u:
                    st = stills[si % len(stills)]
                    si += 1
                    tw = min(th_w, int(cw - 6 * u - tx))
                    if tw < 12 * u:
                        break
                    thumb = st.convert('RGB').resize((tw, int(row_h - 12 * u)), Image.BILINEAR).convert('RGBA')
                    clip.alpha_composite(thumb, (tx, int(6 * u)))
                    tx += tw + int(3 * u)
                m = Image.new('L', clip.size, 0)
                ImageDraw.Draw(m).rounded_rectangle([0, 0, cw - 1, row_h - 1], int(12 * u), fill=255)
                clip.putalpha(m)
                ImageDraw.Draw(clip).rounded_rectangle([0, 0, cw - 1, row_h - 1], int(12 * u),
                                                       outline=col + (255,), width=max(2, int(4 * u)))
            elif name == 'A1':
                mid = row_h / 2
                for wx in range(int(8 * u), cw - int(8 * u), max(3, int(6 * u))):
                    amp = (0.25 + 0.75 * abs(math.sin(wx * 0.05 + rng.uniform(0, 0.6)))) * rng.uniform(0.3, 1.0)
                    hh = amp * row_h * 0.36
                    cd.line([(wx, mid - hh), (wx, mid + hh)], fill=(10, 60, 25, 200), width=max(2, int(3 * u)))
            else:
                lab = _txt(['TITLE', 'FX', 'TEXT', 'ZOOM'][int(rng.integers(0, 4))], 'inter-bold', int(26 * u),
                           (255, 255, 255))
                clip.alpha_composite(lab, (int(16 * u), (row_h - lab.height) // 2))
                cd.line([(int(12 * u), int(3 * u)), (cw - int(12 * u), int(3 * u))], fill=(255, 255, 255, 90),
                        width=max(1, int(2 * u)))
            im.alpha_composite(clip, (int(x), y))
            rects.append((int(x), y, int(x) + cw, y + row_h))
            x = xe + (rng.uniform(0.0, 0.08) * (x1 - x0) if ti == 0 else 0)
    return {'im': im, 'rects': rects, 'x0': x0, 'x1': x1, 'W': W, 'H': H, 'ruler_y': ruler_y,
            'bottom': ty0 + 3 * (row_h + gap)}


@effect('timeline', 'dark red cinematic grade with an editing-app UI: timeline, glowing playhead, REC and timecode',
        {'text': 'title (Edited in Claude)', 'sub': 'small line under the title (none)',
         'tc': 'starting timecode mm:ss:ff (00:00:00)', 'strength': 'how red the grade is, 0-1 (0.85)',
         'color': 'playhead colour (red)'})
def fx_timeline(c, e):
    u = _u(c)
    lt = c.lt
    k_in = ease_out(lt / 0.35)
    k_out = clamp((e.d - lt) / 0.3)
    k = k_in * k_out
    if k <= 0:
        return
    acc = rgb(e.o.get('color'), (255, 59, 48))
    # --- grade: dark red, contrasty, vignetted
    s = clamp(e.f('strength', 0.85), 0, 1) * k
    lut = cached(e, 'redlut', _red_lut)
    _lut_grade(c, lut, s)
    _fast_vignette(c, 0.55 * k)
    # --- viewfinder corners (four small layers, not a full-frame one)
    for (cxp, cyp, arr) in cached(e, 'corners', lambda: _corners(c)):
        comp(c, arr, cxp, cyp, k * 0.9, 'front')
    # --- top bar: REC + timecode
    top = c.H * 0.045
    dot_on = int(lt * 2) % 2 == 0
    rec = _np(e, ('rec', dot_on), lambda: _rec_label(c, dot_on))
    comp(c, rec, c.W * 0.07, top, k, 'front')
    base_s, base_f = _parse_tc(e.s('tc', '00:00:00'))
    fps = max(1, int(round(c.fps)))
    tot_f = int(round(base_s * fps + base_f + lt * fps))
    mm, rem = divmod(tot_f, 60 * fps)
    ss, ff = divmod(rem, fps)
    tc = '%02d:%02d:%02d' % (mm % 100, ss, ff)
    tci = cached(e, ('tc', tc), lambda: text_image(tc, 'mono-bold', int(60 * u), fill=(255, 255, 255),
                                                       shadow=int(4 * u), shadow_alpha=170))
    comp(c, tci, c.W * 0.93 - tci.width, top + rec.shape[0] / 2 - tci.height / 2, k, 'front')
    # --- title + sub (above the head)
    tk = ease_out((lt - 0.25) / 0.4) * k_out
    if tk > 0:
        ttl = _np(e, 'title', lambda: _tl_title(c, e))
        th, tw = ttl.shape[:2]
        ty = top + c.H * 0.06
        ty = min(ty, head_top(c) - th - c.H * 0.01)
        _comp_behind_head(c, ttl, (c.W - tw) / 2, ty + (1 - tk) * 30 * u, tk)
    # --- timeline panel
    P = cached(e, 'panel', lambda: _tl_panel(c, e))
    pw, ph = P['W'], P['H']
    px = (c.W - pw) / 2
    py = c.H - 92 * u - ph
    slide = (1 - k_in) * ph * 0.6
    pcx, pcy = px + pw / 2, py + ph / 2
    g = _fast_glass(c, e, pw, ph, int(30 * u), pcx, pcy + slide, tint=(16, 8, 10), tint_a=0.6, dark=0.35, border=0.3)
    g.alpha_composite(P['im'])
    # playhead position over the effect
    prog = clamp((lt - 0.2) / max(0.3, e.d - 0.5))
    hx = lerp(P['x0'] + 4 * u, P['x1'] - 4 * u, prog)
    d = ImageDraw.Draw(g)
    for (rx0, ry0, rx1, ry1) in P['rects']:
        if rx0 <= hx <= rx1:
            d.rounded_rectangle([rx0, ry0, rx1, ry1], int(12 * u), outline=(255, 255, 255, 235),
                                width=max(3, int(5 * u)))
    gl = cached(e, 'phglow', lambda: _playhead(c, P['bottom'] - P['ruler_y'], acc))
    g.alpha_composite(gl, (int(hx - gl.width / 2), int(P['ruler_y'] - 16 * u)))
    comp(c, g, px, py + slide, k_in * k_out, 'front')


def _corners(c):
    u = _u(c)
    m, ln, w = int(34 * u), int(80 * u), max(3, int(6 * u))
    S = ln + w
    h0 = w // 2
    out = []
    for (dx, dy) in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        im = Image.new('RGBA', (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        x = h0 if dx > 0 else S - 1 - h0
        y = h0 if dy > 0 else S - 1 - h0
        d.line([(x, y), (x + dx * ln, y)], fill=(255, 255, 255, 230), width=w)
        d.line([(x, y), (x, y + dy * ln)], fill=(255, 255, 255, 230), width=w)
        px = m - h0 if dx > 0 else c.W - m - (S - 1 - h0)
        py = m - h0 if dy > 0 else c.H - m - (S - 1 - h0)
        out.append((px, py, np.asarray(im, np.float32) / 255.0))
    return out


def _red_lut():
    """Dark red cinematic look as a function of luminance: tinted mono, more contrast, darker mids."""
    x = np.arange(256, dtype=np.float32) / 255.0
    w = np.array([1.25, 0.42, 0.38], np.float32)
    off = np.array([0.05, 0.0, 0.0], np.float32)
    r = np.clip(x[:, None] * w[None] * 0.95 + off[None], 0, 1)
    r = np.clip((r - 0.5) * 1.15 + 0.45, 0, 1)
    r = np.power(r, 1.35) * 0.92
    return (np.clip(r, 0, 1) * 255).astype(np.uint8)


def _rec_label(c, on):
    u = _u(c)
    t = text_image('REC', 'inter-black', int(50 * u), fill=(255, 255, 255), tracking=0.06, shadow=int(4 * u))
    ds = int(36 * u)
    w = ds + int(18 * u) + t.width + int(20 * u)
    h = max(ds, t.height) + int(20 * u)
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    if on:
        dot = Image.new('RGBA', (ds * 3, ds * 3), (0, 0, 0, 0))
        ImageDraw.Draw(dot).ellipse([ds * 0.6, ds * 0.6, ds * 2.4, ds * 2.4], fill=(255, 40, 40, 255))
        dot = Image.alpha_composite(dot.filter(ImageFilter.GaussianBlur(ds * 0.35)), dot)
        dot = dot.resize((int(ds * 1.6), int(ds * 1.6)), Image.LANCZOS)
        im.alpha_composite(dot, (int(-ds * 0.3), (h - dot.height) // 2))
    im.alpha_composite(t, (ds + int(18 * u), (h - t.height) // 2))
    return im


def _tl_title(c, e):
    u = _u(c)
    title = e.s('text', 'Edited in Claude')
    t = fit_text(title, c.W * 0.86, 'inter-black', int(104 * u), fill=(255, 255, 255), shadow=int(8 * u),
                 shadow_alpha=190)
    sub = e.s('sub', '')
    if not sub:
        return t
    st = fit_text(sub.upper(), c.W * 0.8, 'mono-bold', int(32 * u), fill=(255, 205, 200), tracking=0.18,
                  shadow=int(4 * u))
    im = Image.new('RGBA', (max(t.width, st.width), t.height + st.height + int(14 * u)), (0, 0, 0, 0))
    im.alpha_composite(t, ((im.width - t.width) // 2, 0))
    im.alpha_composite(st, ((im.width - st.width) // 2, t.height + int(14 * u)))
    return im


def _playhead(c, h, acc):
    u = _u(c)
    w = int(60 * u)
    H = int(h + 40 * u)
    im = Image.new('RGBA', (w, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lw = max(3, int(5 * u))
    d.rectangle([w / 2 - lw / 2 - 3 * u, 12 * u, w / 2 + lw / 2 + 3 * u, H - 6 * u], fill=acc + (255,))
    d.polygon([(w / 2 - 18 * u, 0), (w / 2 + 18 * u, 0), (w / 2 + 18 * u, 18 * u), (w / 2, 34 * u),
               (w / 2 - 18 * u, 18 * u)], fill=acc + (255,))
    g = im.filter(ImageFilter.GaussianBlur(9 * u))
    out = Image.alpha_composite(g, g)
    out = Image.alpha_composite(out, im)
    core = ImageDraw.Draw(out)
    core.rectangle([w / 2 - 1 * u, 30 * u, w / 2 + 1 * u, H - 8 * u], fill=(255, 235, 230, 255))
    return out
