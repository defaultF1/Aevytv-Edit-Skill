"""List effects: todo, checklist, tier-list."""
import math

from PIL import Image, ImageChops, ImageDraw

from .core import (cached, check_circle, clamp, ease_back, ease_in_out, ease_out, effect, fit_text, free_side,
                   glass, head_top, lerp, shadowed, spinner, text_image)
from .fx_glass import ORANGE, GREEN, aa_rounded, burst, out_k, pop, put, times_list

INK = (34, 34, 38)


# ---------- 4. todo ----------
@effect('todo', 'a paper to-do list beside your head whose items tick off and strike through one by one',
        {'title': 'heading (TO DO)', 'text': 'items joined by | (Write the hook|Film it|Edit with Claude)',
         'ticks': 'VIDEO seconds when each item ticks, joined by | (evenly spaced)'})
def fx_todo(c, e):
    W, H = c.W, c.H
    items = e.list('text', 'Write the hook|Film it|Edit with Claude')[:7] or ['Done']
    n = len(items)
    k_in = pop(c.lt, 0.0, 0.4)
    ko = out_k(c, e, 0.25)
    if k_in <= 0 or ko <= 0:
        return
    span = max(0.6, e.d - 1.4)
    ticks = [t - e.start for t in times_list(e, 'ticks', n, lambda i: e.start + 0.7 + (i + 0.3) * span / n)]
    cw = int(W * 0.64)
    rh = int(H * 0.058)
    th = int(H * 0.082)
    pad = int(W * 0.035)
    ch = th + rh * n + pad
    base = cached(e, 'base', lambda: _todo_paper(e, items, cw, ch, th, rh, pad, W))
    im = base.copy()
    d = ImageDraw.Draw(im)
    done = 0
    bs = int(rh * 0.5)
    ox, oy = (base.width - cw) // 2, (base.height - ch) // 2
    bx = ox + pad + int(cw * 0.05)
    for i, it in enumerate(items):
        u = c.lt - ticks[i]
        y = oy + th + i * rh + (rh - bs) // 2
        if u > 0:
            done += 1
            # tick, drawn like a marker stroke
            a = clamp(u / 0.22)
            p1, p2, p3 = (bx + bs * 0.15, y + bs * 0.5), (bx + bs * 0.42, y + bs * 0.82), (bx + bs * 1.05, y - bs * 0.15)
            wid = max(4, int(bs * 0.2))
            k1 = clamp(a * 2)
            d.line([p1, (lerp(p1[0], p2[0], k1), lerp(p1[1], p2[1], k1))], fill=GREEN + (255,), width=wid,
                   joint='curve')
            if a > 0.5:
                k2 = (a - 0.5) * 2
                d.line([p2, (lerp(p2[0], p3[0], k2), lerp(p2[1], p3[1], k2))], fill=GREEN + (255,), width=wid,
                       joint='curve')
            # greyed text and strike-through
            tg = cached(e, ('tg', i), lambda i=i: _todo_text(items[i], cw, pad, bs, W, (150, 150, 150)))
            tx = bx + bs + int(cw * 0.05)
            ty = oy + th + i * rh + (rh - tg.height) // 2
            cover = Image.new('RGBA', (tg.width + 8, tg.height + 4), (252, 249, 240, 255))
            fade = clamp((u - 0.1) / 0.25)
            if fade > 0:
                cover.putalpha(int(255 * fade))
                im.alpha_composite(cover, (tx - 4, ty - 2))
                tg2 = tg.copy()
                tg2.putalpha(tg2.split()[3].point(lambda v, f=fade: int(v * f)))
                im.alpha_composite(tg2, (tx, ty))
            s = clamp((u - 0.12) / 0.3)
            if s > 0:
                sy = ty + tg.height * 0.55
                d.line([(tx - 6, sy), (tx - 6 + (tg.width + 12) * ease_out(s), sy)], fill=(225, 60, 50, 255),
                       width=max(4, int(rh * 0.07)))
    # counter pill
    cnt = cached(e, ('cnt', done), lambda: _counter(f'{done} of {n}', W))
    last = max([t for t in ticks if t <= c.lt], default=-9)
    bump = 1 + 0.18 * math.sin(math.pi * clamp((c.lt - last) / 0.3)) if c.lt - last < 0.3 else 1.0
    if bump != 1.0:
        cnt = cnt.resize((int(cnt.width * bump), int(cnt.height * bump)), Image.BILINEAR)
    im.alpha_composite(cnt, (base.width - cnt.width - int((base.width - cw) / 2) - pad,
                             int((base.height - ch) / 2) + (th - cnt.height) // 2 + int(H * 0.004)))
    side = free_side(c)
    m = W * 0.05
    cx = clamp(W / 2 + side * W * 0.17, m + cw / 2, W - m - cw / 2)
    ht = head_top(c)
    # shrink to fit the room above the head (it never drops below about the hairline)
    fit = clamp((ht - H * 0.03 - H * 0.045) / ch, 0.62, 1.0)
    chs = ch * fit
    cy = max(chs / 2 + H * 0.045, ht - H * 0.03 - chs / 2)
    cy -= (1 - ease_out(k_in)) * H * 0.05
    rot = side * -1 * (2.0 + 6 * (1 - ease_out(k_in)))
    s = (0.7 + 0.3 * ease_back(k_in, 2.0)) * fit
    put(c, im, cx, cy, s, rot, clamp(k_in * 3) * ko, mode='back')


def _todo_text(t, cw, pad, bs, W, col):
    maxw = cw - pad * 2 - bs - int(cw * 0.12)
    return fit_text(t, maxw, 'inter-semi', int(W * 0.047), fill=col)


def _counter(s, W):
    t = text_image(s, 'mono-bold', int(W * 0.036), fill=(255, 255, 255))
    p = int(t.height * 0.55)
    im = aa_rounded(t.width + p * 2.4, t.height + p * 1.6, (t.height + p * 1.6) / 2, INK + (255,))
    im.alpha_composite(t, (int(p * 1.2), int(p * 0.8)))
    return im


def _todo_paper(e, items, cw, ch, th, rh, pad, W):
    paper = aa_rounded(cw, ch, int(W * 0.018), (252, 249, 240, 255))
    d = ImageDraw.Draw(paper)
    for i in range(len(items) + 1):
        y = th + i * rh
        d.line([(int(cw * 0.03), y), (cw - int(cw * 0.03), y)], fill=(150, 185, 230, 150), width=2)
    mx = pad + int(cw * 0.05) - int(cw * 0.025)
    d.line([(mx, int(th * 0.15)), (mx, ch - 6)], fill=(235, 120, 120, 120), width=2)
    title = fit_text(e.s('title', 'TO DO'), cw * 0.55, 'marker', int(W * 0.08), fill=INK)
    paper.alpha_composite(title, (pad + int(cw * 0.04), (th - title.height) // 2))
    bs = int(rh * 0.5)
    bx = pad + int(cw * 0.05)
    for i, it in enumerate(items):
        y = th + i * rh + (rh - bs) // 2
        d.rounded_rectangle([bx, y, bx + bs, y + bs], int(bs * 0.2), outline=INK + (255,), width=max(3, bs // 9))
        t = _todo_text(it, cw, pad, bs, W, INK)
        paper.alpha_composite(t, (bx + bs + int(cw * 0.05), th + i * rh + (rh - t.height) // 2))
    out = shadowed(paper, blur=int(W * 0.018), dy=int(W * 0.012), opacity=120)
    # a strip of tape at the top
    tw, tpe = int(cw * 0.26), int(W * 0.04)
    tape = Image.new('RGBA', (tw, tpe), (245, 225, 150, 170)).rotate(4, Image.BICUBIC, expand=True)
    out.alpha_composite(tape, ((out.width - tape.width) // 2, (out.height - ch) // 2 - tape.height // 2))
    return out


# ---------- 5. checklist ----------
def _rows(e):
    out = []
    for r in e.list('text', 'Found your face::tracking|Cut you out::mask|Added the effect::render')[:6]:
        step, _, meta = r.partition('::')
        out.append((step.strip(), meta.strip()))
    return out or [('Working', '')]


@effect('checklist', 'a dark glass "Claude task list" under your chin: each step spins, then turns into a green tick',
        {'title': 'card title (Claude is editing)',
         'text': "rows as 'step::meta|step::meta' (Found your face::tracking|Cut you out::mask|Added the effect::render)",
         'ticks': 'seconds from effect start when each step finishes, joined by | (evenly spaced)'})
def fx_checklist(c, e):
    W, H = c.W, c.H
    rows = _rows(e)
    n = len(rows)
    k_in = pop(c.lt, 0.0, 0.36)
    ko = out_k(c, e, 0.25)
    if k_in <= 0 or ko <= 0:
        return
    t0 = 0.4
    span = max(0.6, e.d - t0 - 0.9)
    ends = times_list(e, 'ticks', n, lambda i: t0 + (i + 1) * span / n)
    starts = [t0] + ends[:-1]
    cw = int(W * 0.86)
    th = int(H * 0.07)
    rh = int(H * 0.056)
    pad = int(W * 0.05)
    ch = th + rh * n + int(H * 0.022)
    top = c.fy + c.fw * 0.6
    cy = min(top + ch / 2, H * 0.955 - ch / 2)
    cx = clamp(c.fx, W * 0.045 + cw / 2, W * 0.955 - cw / 2)
    cy += (1 - ease_out(k_in)) * H * 0.03
    g = glass(c, cw, ch, int(W * 0.045), cx, cy, tint=(14, 14, 18), tint_a=0.74, dark=0.2, border=0.6)
    static = cached(e, 'static', lambda: _check_static(e, rows, cw, ch, th, rh, pad, W))
    g.alpha_composite(static)
    all_done = c.lt >= ends[-1]
    bsz = int(th * 0.48)
    b = cached(e, 'burst', lambda: burst(bsz))
    if not all_done:
        b = b.rotate(-c.lt * 120, Image.BICUBIC)
    g.alpha_composite(b, (pad, (th - bsz) // 2 + int(H * 0.006)))
    isz = int(rh * 0.5)
    for i, (step, meta) in enumerate(rows):
        y = th + i * rh
        iy = y + (rh - isz) // 2
        if c.lt >= ends[i]:
            k = clamp((c.lt - ends[i]) / 0.25)
            ck = check_circle(isz, k)
            s = 0.6 + 0.4 * ease_back(clamp((c.lt - ends[i]) / 0.2), 2.5)
            ck = ck.resize((max(1, int(isz * s)), max(1, int(isz * s))), Image.BILINEAR)
            g.alpha_composite(ck, (pad + (isz - ck.width) // 2, iy + (isz - ck.height) // 2))
            txt = cached(e, ('row', i, 1), lambda i=i: _row_text(rows[i][0], cw, pad, isz, W, 255))
            g.alpha_composite(txt, (pad + isz + int(W * 0.03), y + (rh - txt.height) // 2))
            if meta:
                mt = cached(e, ('meta', i), lambda i=i: text_image(rows[i][1], 'mono-bold', int(W * 0.036),
                                                                 fill=(80, 220, 120)))
                ma = clamp((c.lt - ends[i]) / 0.25)
                mt2 = mt.copy()
                mt2.putalpha(mt2.split()[3].point(lambda v, a=ma: int(v * a)))
                g.alpha_composite(mt2, (cw - pad - mt.width + int((1 - ma) * W * 0.02), y + (rh - mt.height) // 2))
        elif c.lt >= starts[i]:
            sp = spinner(isz, (c.lt * 400) % 360, ORANGE)
            g.alpha_composite(sp, (pad, iy))
            txt = cached(e, ('row', i, 1), lambda i=i: _row_text(rows[i][0], cw, pad, isz, W, 255))
            g.alpha_composite(txt, (pad + isz + int(W * 0.03), y + (rh - txt.height) // 2))
            dots = '.' * (1 + int(c.lt * 4) % 3)
            dt = cached(e, ('dots', dots), lambda: text_image(dots, 'mono-bold', int(W * 0.04), fill=(255, 170, 140)))
            g.alpha_composite(dt, (cw - pad - int(W * 0.06), y + (rh - dt.height) // 2))
        else:
            ring = cached(e, 'ring', lambda: _ring(isz))
            g.alpha_composite(ring, (pad, iy))
            txt = cached(e, ('row', i, 0), lambda i=i: _row_text(rows[i][0], cw, pad, isz, W, 110))
            g.alpha_composite(txt, (pad + isz + int(W * 0.03), y + (rh - txt.height) // 2))
    s = 0.7 + 0.3 * ease_back(k_in, 2.0)
    put(c, g, cx, cy, s, 0, clamp(k_in * 3) * ko, mode='front')


def _ring(s):
    big = Image.new('RGBA', (s * 3, s * 3), (0, 0, 0, 0))
    ImageDraw.Draw(big).ellipse([6, 6, s * 3 - 7, s * 3 - 7], outline=(255, 255, 255, 110), width=int(s * 0.3))
    return big.resize((s, s), Image.LANCZOS)


def _row_text(t, cw, pad, isz, W, a):
    maxw = cw - pad * 2 - isz - int(W * 0.03) - int(W * 0.2)
    return fit_text(t, maxw, 'inter-semi', int(W * 0.043), fill=(255, 255, 255), alpha=a)


def _check_static(e, rows, cw, ch, th, rh, pad, W):
    ov = Image.new('RGBA', (cw, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    bsz = int(th * 0.48)
    t = fit_text(e.s('title', 'Claude is editing'), cw - pad * 2 - bsz - int(W * 0.03), 'inter-bold', int(W * 0.044),
                 fill=(255, 255, 255))
    ov.alpha_composite(t, (pad + bsz + int(W * 0.03), (th - t.height) // 2 + int(W * 0.006)))
    d.line([(pad, th - 2), (cw - pad, th - 2)], fill=(255, 255, 255, 40), width=2)
    return ov


# ---------- 6. tier-list ----------
TIERS = [('S', (255, 127, 127)), ('A', (255, 191, 127)), ('B', (255, 223, 127)), ('C', (255, 255, 127))]


def _chip(text, h, W, bg, fg, icon=False):
    t = text_image(text, 'inter-bold', int(h * 0.5), fill=fg)
    if t.width > W * 0.42:
        t = fit_text(text, W * 0.42, 'inter-bold', int(h * 0.5), fill=fg)
    padx = int(h * 0.32)
    ic = burst(int(h * 0.5), (255, 255, 255)) if icon else None
    w = t.width + padx * 2 + ((ic.width + int(h * 0.15)) if ic else 0)
    im = aa_rounded(w, h, h * 0.22, bg + (255,))
    x = padx
    if ic:
        im.alpha_composite(ic, (x, (h - ic.height) // 2))
        x += ic.width + int(h * 0.15)
    im.alpha_composite(t, (x, (h - t.height) // 2))
    return im


@effect('tier-list', 'a tier board drops in and the hero item flies into S tier with a bounce',
        {'item': 'the hero chip that lands in S (Claude)', 'others': 'chips in A/B/C joined by | (Tool A|Tool B|Tool C)',
         'title': 'heading above the board (none)'})
def fx_tier_list(c, e):
    W, H = c.W, c.H
    ko = out_k(c, e, 0.25)
    if ko <= 0:
        return
    bw = int(W * 0.9)
    rh = int(H * 0.074)
    gap = max(3, int(H * 0.003))
    bh = rh * 4 + gap * 3
    has_title = e.has('title')
    ttl = cached(e, 'title', lambda: fit_text(e.s('title'), bw, 'inter-black', int(W * 0.07), fill=(255, 255, 255),
                                              shadow=4, shadow_alpha=170)) if has_title else None
    top0 = H * 0.04
    th_ = (ttl.height + H * 0.012) if ttl else 0
    # shrink the whole board to fit above the head
    fit = clamp((head_top(c) - H * 0.015 - top0) / (th_ + bh), 0.6, 1.0)
    top = top0 + th_ * fit
    kb = pop(c.lt, 0.0, 0.5)
    if kb <= 0:
        return
    drop = (1 - ease_back(kb, 1.6)) * -H * 0.3
    board = cached(e, 'board', lambda: _board(bw, rh, gap, W))
    lab = rh
    chip_h = int(rh * 0.7)
    # chips placed in rows A, B, C
    others = e.list('others', 'Tool A|Tool B|Tool C')[:9]
    im = board.copy()
    cursor = {1: lab + int(W * 0.025), 2: lab + int(W * 0.025), 3: lab + int(W * 0.025)}
    for j, name in enumerate(others):
        row = 1 + j % 3
        ch_ = cached(e, ('chip', j), lambda name=name: _chip(name, chip_h, W, (245, 245, 247), INK))
        k = pop(c.lt, 0.45 + j * 0.12, 0.3)
        x = cursor[row]
        cursor[row] += ch_.width + int(W * 0.02)
        if k <= 0 or x + ch_.width > bw - 8:
            continue
        s = 0.5 + 0.5 * ease_back(k, 2.5)
        cs = ch_.resize((max(1, int(ch_.width * s)), max(1, int(ch_.height * s))), Image.BILINEAR)
        y = row * (rh + gap) + (rh - cs.height) // 2
        im.alpha_composite(cs, (int(x + (ch_.width - cs.width) / 2), int(y)))
    ay = top + drop
    alpha = clamp(kb * 3) * ko
    if ttl is not None:
        put(c, ttl, W / 2, top0 + ttl.height * fit / 2 + drop, fit, 0, alpha, mode='back')
    # S row glow after landing
    tf = clamp(e.d * 0.32, 1.1, max(1.1, e.d - 1.9))
    fly = 0.85
    tl = tf + fly
    if c.lt > tl:
        u = c.lt - tl
        fl = max(0.0, 1 - u / 0.6)
        if fl > 0:
            glow_ = aa_rounded(bw - lab, rh, 4, (255, 255, 255, int(110 * fl)))
            im.alpha_composite(glow_, (lab, 0))
    if c.lt > tl:
        u = c.lt - tl
        ay += math.sin(u * 45) * math.exp(-u * 9) * H * 0.006
    put(c, im, W / 2, ay + bh * fit / 2, fit, 0, alpha, mode='back')
    # hero chip
    hero = cached(e, 'hero', lambda: _chip(e.s('item', 'Claude'), int(rh * 0.8), W, ORANGE, (255, 255, 255), True))
    end = (W / 2 + (lab + int(W * 0.025) + hero.width / 2 - bw / 2) * fit, ay + rh * fit / 2)
    side = free_side(c)
    sx = W / 2 + side * W * 0.30
    start = (clamp(sx, hero.width * 0.7 + W * 0.05, W - hero.width * 0.7 - W * 0.05), H * 0.8)
    ctrl = (clamp(W / 2 + side * W * 0.62, -W * 0.1, W * 1.1), H * 0.3)
    ka = pop(c.lt, tf - 0.4, 0.3)
    if ka <= 0:
        return
    if c.lt < tf:
        hx, hy = start
        hy += math.sin(c.lt * 9) * H * 0.004
        s = 1.35 * (0.5 + 0.5 * ease_back(ka, 2.5))
        rot = 0.0
    elif c.lt < tl:
        u = ease_in_out((c.lt - tf) / fly)
        hx = (1 - u) ** 2 * start[0] + 2 * (1 - u) * u * ctrl[0] + u ** 2 * end[0]
        hy = (1 - u) ** 2 * start[1] + 2 * (1 - u) * u * ctrl[1] + u ** 2 * end[1]
        tx = 2 * (1 - u) * (ctrl[0] - start[0]) + 2 * u * (end[0] - ctrl[0])
        rot = clamp(-tx / W * 12, -18, 18) * math.sin(math.pi * u)
        s = lerp(1.35, fit * 1.12, u)
    else:
        u = c.lt - tl
        hx, hy = end
        bounce = abs(math.sin(u * 11)) * math.exp(-u * 5.5)
        hy -= bounce * rh * 0.6
        s = fit * (1.0 + 0.12 * math.exp(-u * 6) * math.cos(u * 20))
        rot = 0.0
        _sparks(c, hx, end[1], u, W, alpha)
    put(c, hero, hx, hy, s, rot, alpha, mode='front')


def _sparks(c, x, y, u, W, alpha):
    if u > 0.7:
        return
    from .core import place
    cols = [ORANGE, (255, 214, 10), (255, 255, 255), (52, 199, 89), (255, 95, 162)]
    k = u / 0.7
    rr = int(W * (0.05 + 0.25 * ease_out(k)))
    ring = Image.new('RGBA', (rr * 2 + 8, rr * 2 + 8), (0, 0, 0, 0))
    ImageDraw.Draw(ring).ellipse([4, 4, rr * 2 + 4, rr * 2 + 4], outline=(255, 255, 255, int(220 * (1 - k))),
                                 width=max(2, int(W * 0.012 * (1 - k))))
    place(c, ring, x, y, 1.0, 0, alpha, mode='front')
    for i in range(24):
        a = i * 2 * math.pi / 24 + 0.2
        dist = W * (0.06 + 0.3 * ease_out(k)) * (0.7 + 0.6 * ((i * 7) % 5) / 4)
        px, py = x + math.cos(a) * dist * 1.25, y + math.sin(a) * dist * 0.85 + u * u * W * 0.3
        r = max(2, int(W * 0.018 * (1 - k * 0.8)))
        dot = cached_dot(r, cols[i % len(cols)])
        place(c, dot, px, py, 1.0, 0, alpha * (1 - u / 0.7), mode='front')


_DOTS = {}


def cached_dot(r, col):
    key = (r, col)
    if key not in _DOTS:
        _DOTS[key] = aa_rounded(r * 2, r * 2, r, col + (255,))
    return _DOTS[key]


def _board(bw, rh, gap, W):
    bh = rh * 4 + gap * 3
    im = Image.new('RGBA', (bw, bh), (0, 0, 0, 0))
    bg = aa_rounded(bw, bh, int(W * 0.02), (20, 20, 22, 240))
    im.alpha_composite(bg)
    for i, (lt, col) in enumerate(TIERS):
        y = i * (rh + gap)
        cell = Image.new('RGBA', (rh, rh), col + (255,))
        if i == 0:
            mk = aa_rounded(rh, rh, int(W * 0.02), (255, 255, 255, 255))
            sq = Image.new('L', (rh, rh), 0)
            sq.paste(255, (int(W * 0.03), 0, rh, rh))
            sq.paste(255, (0, int(W * 0.03), rh, rh))
            cell.putalpha(ImageChops.lighter(mk.split()[3], sq))
        elif i == 3:
            mk = aa_rounded(rh, rh, int(W * 0.02), (255, 255, 255, 255))
            sq = Image.new('L', (rh, rh), 0)
            sq.paste(255, (int(W * 0.03), 0, rh, rh))
            sq.paste(255, (0, 0, rh, rh - int(W * 0.03)))
            cell.putalpha(ImageChops.lighter(mk.split()[3], sq))
        t = text_image(lt, 'inter-black', int(rh * 0.5), fill=(25, 25, 25))
        cell.alpha_composite(t, ((rh - t.width) // 2, (rh - t.height) // 2))
        im.alpha_composite(cell, (0, y))
        if i < 3:
            ImageDraw.Draw(im).line([(rh, y + rh + gap // 2), (bw - 6, y + rh + gap // 2)], fill=(60, 60, 64, 255),
                                    width=gap)
    return im
