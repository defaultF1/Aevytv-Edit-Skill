"""/effects: put video effects on a talking-head clip.

  One effect:    python effects.py orbit in.mp4 out.mp4 --start 2 --end 5 --text "WORD" --opt key=value
  Several:       python effects.py --plan plan.json in.mp4 out.mp4
  Check frames:  python effects.py --plan plan.json in.mp4 check.png --still 2.5,4.0
  All effects:   python effects.py --list

plan.json:  {"effects": [{"fx": "orbit", "start": 2, "end": 5}, {"fx": "backdrop-word", "start": 6, "end": 8, "text": "HI"}]}
Optional plan keys: "width" (output width, default 1080), "face": [x, y, width] in output pixels to override tracking.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import cv2  # noqa: E402
    import numpy as np  # noqa: E402
    from PIL import Image  # noqa: E402
except ImportError as _ex:      # run with the wrong python (not the one setup.py printed)
    sys.exit(f'A package is missing ({_ex}). Run  python scripts/setup.py  and use the python it prints (READY ...).')

from fxlib import core, track  # noqa: E402
from fxlib import fx_glass, fx_lists, fx_text, fx_text2, fx_cards, fx_screens, fx_looks  # noqa: E402,F401

# Friendly names people type, mapped to the effect they mean (only kept if that effect exists).
for _alias, _target in {
    'to-do': 'todo', 'checklist-card': 'todo', 'widgets': 'glass-widgets', 'glass': 'glass-widgets',
    'toggles': 'apple-toggles', 'ios-toggles': 'apple-toggles', 'matchcut': 'match-cut', 'word': 'backdrop-word',
    'text-behind': 'backdrop-word', 'comment': 'comment-box', 'confetti': 'confetti-slam', 'tasks': 'checklist',
    'countdown': 'countdown-flip', 'imessage': 'messages', 'notifications': 'messages', 'before-after': 'swipe',
    'follow': 'tap', 'doodle': 'scribble', 'doodles': 'scribble', 'collage': 'red-collage',
    'graph': 'liquid-glass-graph', 'lock-on': 'locked-on', 'headlines': 'headline-wall', 'phones': 'phone-fan',
    'magazine': 'cover-star', 'cover': 'cover-star', 'grid': 'profile-wall', 'carousel': 'carousel-spin',
    'led': 'led-sign', 'fire': 'fire-word', 'crayon': 'crayon-write', 'stamp': 'reject-stamp',
    'tiers': 'tier-list', 'knockout': 'knockout-text', 'spot': 'spotlight',
}.items():
    if _target in core.EFFECTS and _alias not in core.EFFECTS:
        core.ALIASES.setdefault(_alias, _target)

STILL_EXT = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
AUDIO_COPY = ('aac', 'mp3', 'ac3', 'eac3', 'alac')      # these go into an MP4 untouched; anything else becomes AAC
NAME_KEYS = ('fx', 'effect', 'name', 'type', 'code')
MIN_WIDTH, MAX_WIDTH = 320, 4096


def note(msg):
    """A line for whoever is driving the tool (Claude reads these and fixes the plan)."""
    print(f'note: {msg}', flush=True)


def guided(I, p, r=6, eps=1e-3):
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))  # noqa: E731
    mI, mp_ = box(I), box(p)
    a = (box(I * p) - mI * mp_) / (box(I * I) - mI * mI + eps)
    b = mp_ - a * mI
    return np.clip(box(a) * I + box(b), 0, 1)


def build_ctx(frame, i, t, data, W, H, fps, stills, shared, face_override):
    c = core.Ctx()
    c.img = frame.astype(np.float32) / 255.0
    n = len(data['masks'])
    k = min(max(i, 0), n - 1)
    m = cv2.resize(data['masks'][k].astype(np.float32) / 255.0, (W, H), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(c.img, cv2.COLOR_RGB2GRAY)
    m = guided(gray, m)
    c.m = np.clip((m - 0.5) * 1.2 + 0.5, 0, 1).astype(np.float32)
    if face_override:
        c.fx, c.fy, c.fw = [float(v) for v in face_override]
    else:
        fx, fy, fw = data['faces'][k]
        c.fx, c.fy, c.fw = fx * W, fy * H, fw * W
    c.fw = max(c.fw, 8.0)
    c.t, c.W, c.H, c.fps, c.i = t, W, H, fps, i
    c.stills = stills
    c.shared = shared
    return c


def apply_effects(c, fxs):
    for e in fxs:
        if e.start <= c.t < e.end:
            c.lt = c.t - e.start
            try:
                core.EFFECTS[e.name]['fn'](c, e)
            except Exception as ex:
                if os.environ.get('EFFECTS_DEBUG'):
                    raise
                raise SystemExit(f'The "{e.name}" effect failed at {c.t:.2f}s ({type(ex).__name__}: {ex}). '
                                 'Check its options against references/codes.md, or set EFFECTS_DEBUG=1 to see '
                                 'the full error.')
    return c


def to_bytes(img):
    """Float frame -> 8-bit, rounded (so a frame nothing was drawn on comes out exactly as it went in)."""
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


# ---------- reading what the user asked for ----------
def seconds(value, what):
    """'2.5', '2.5s', '1:02.5' or a number -> seconds. Raises SystemExit with a plain message otherwise."""
    if isinstance(value, bool):
        raise SystemExit(f'{what} should be a time in seconds, not {value}.')
    if isinstance(value, (int, float)):
        v = float(value)
    else:
        s = str(value).strip().lower().replace(',', '.')
        for suffix in ('seconds', 'second', 'secs', 'sec', 's'):
            if s.endswith(suffix):
                s = s[:-len(suffix)].strip()
                break
        try:
            parts = [float(x) for x in s.split(':')]
            if not 1 <= len(parts) <= 3:
                raise ValueError
            v = 0.0
            for part in parts:              # 1:02.5 -> 62.5, 0:01:02 -> 62
                v = v * 60 + part
        except ValueError:
            raise SystemExit(f'{what} should be a time in seconds (like 2.5 or 1:02), not "{value}".')
    if not math.isfinite(v):
        raise SystemExit(f'{what} should be a time in seconds, not "{value}".')
    return v


def _strip_json_extras(text):
    """Remove // and /* */ comments and trailing commas (outside strings), which people often leave in a plan."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if ch == '\\' and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
            out.append(ch)
        elif text.startswith('//', i):
            while i < n and text[i] not in '\r\n':
                i += 1
            continue
        elif text.startswith('/*', i):
            j = text.find('*/', i + 2)
            i = n if j < 0 else j + 2
            continue
        elif ch == ',':
            j = i + 1
            while j < n and text[j] in ' \t\r\n':
                j += 1
            if j < n and text[j] in ']}':
                i += 1
                continue
            out.append(ch)
        else:
            out.append(ch)
        i += 1
    return ''.join(out)


def load_plan(path):
    """Read a plan file -> (list of effect dicts, dict of top-level keys). Forgiving about how it was saved."""
    try:
        with open(path, 'rb') as fh:
            raw = fh.read()
    except OSError as ex:
        raise SystemExit(f'Plan file not found: {path} ({ex.strerror or ex})')
    if raw[:2] in (b'\xff\xfe', b'\xfe\xff'):
        text = raw.decode('utf-16', 'replace')              # saved by Notepad / PowerShell as "Unicode"
    else:
        text = raw.decode('utf-8-sig', 'replace')
    text = text.replace('\u201c', '"').replace('\u201d', '"') if '"' not in text else text
    if not text.strip():
        raise SystemExit(f'Plan file is empty: {path}')
    try:
        plan = json.loads(text)
    except ValueError:
        try:
            plan = json.loads(_strip_json_extras(text))
        except ValueError as ex:
            raise SystemExit(f'Plan file is not valid JSON: {path}\n  {ex}\n  It should look like '
                             '{"effects": [{"fx": "spotlight", "start": 1, "end": 4, "text": "HI"}]}')
    extra = {}
    if isinstance(plan, dict):
        if 'effects' in plan:
            extra = {k: v for k, v in plan.items() if k != 'effects'}
            plan = plan['effects']
        elif any(k in plan for k in NAME_KEYS):
            plan = [plan]                                   # a single effect written without the wrapper
        else:
            raise SystemExit(f'Plan file has no "effects" list: {path}\n  It should look like '
                             '{"effects": [{"fx": "spotlight", "start": 1, "end": 4}]}')
    if isinstance(plan, dict):
        plan = [plan]
    if isinstance(plan, str):
        plan = [{'fx': plan}]
    if not isinstance(plan, list):
        raise SystemExit(f'"effects" in the plan should be a list of effects, like [{{"fx": "spotlight"}}]: {path}')
    return plan, extra


def clean_effects(plan):
    """Check every effect entry and return plain dicts with a resolved 'fx' name."""
    out = []
    for n, d in enumerate(plan, start=1):
        if isinstance(d, str):
            d = {'fx': d}
        if not isinstance(d, dict):
            raise SystemExit(f'Effect #{n} in the plan should look like {{"fx": "spotlight", "start": 1, "end": 4}}, '
                             f'not {json.dumps(d)[:60]}.')
        d = {str(k).strip(): v for k, v in d.items()}
        key = next((k for k in NAME_KEYS if isinstance(d.get(k), str) and d[k].strip()), None)
        if key is None:
            raise SystemExit(f'Effect #{n} in the plan has no "fx" name (for example "fx": "spotlight").')
        name = core.resolve(d.pop(key))
        for k in NAME_KEYS[1:]:
            # "name"/"type" may be real options of an effect (glass-widgets has "name"): only drop stray name keys
            if k in d and k not in core.EFFECTS[name]['options'] and k != key:
                d.pop(k)
        d['fx'] = name
        known = core.EFFECTS[name]['options']
        for alt, real in (('colour', 'color'), ('texts', 'text'), ('word', 'text'), ('words', 'text'),
                          ('from_', 'from'), ('image', 'images'), ('folder', 'images')):
            if alt in d and alt not in known and real not in d and (real in known or real == 'text'):
                d[real] = d.pop(alt)
        unknown = [k for k in d if k not in known and k not in ('fx', 'start', 'end')]
        if unknown:
            note(f'{name} has no option {", ".join(repr(k) for k in unknown)} (ignored). '
                 f'It takes: {", ".join(known) or "no options"}.')
        out.append(d)
    return out


def set_windows(plan, dur, fps):
    """Turn start/end into sane numbers inside the clip. Returns the effects that will actually show."""
    keep = []
    frame = 1.0 / fps
    for d in plan:
        name = d['fx']
        start = seconds(d['start'], f'"start" of {name}') if d.get('start') not in (None, '') else 0.0
        end = seconds(d['end'], f'"end" of {name}') if d.get('end') not in (None, '') else None
        if start < 0:
            note(f'{name}: start {start:g}s is before the clip begins, using 0.')
            start = 0.0
        if end is not None and end < start:
            note(f'{name}: end {end:g}s is before start {start:g}s, swapped them.')
            start, end = max(0.0, end), start
        if end is None:
            end = dur if dur else 1e9
        if dur and start >= dur - frame * 0.5:
            note(f'{name}: starts at {start:g}s but the clip is only {dur:.2f}s long, so it will not show. Skipped.')
            continue
        if dur and end > dur:
            if end < 1e8 and end > dur + 0.25:
                note(f'{name}: end {end:g}s is past the end of the clip, using {dur:.2f}s.')
            end = dur
        if end - start < frame * 0.5:
            note(f'{name}: start and end are both {start:g}s, so it would last no time at all. Skipped.')
            continue
        d['start'], d['end'] = start, end
        keep.append(d)
    return keep


def read_face(value, W, H):
    """The plan's "face": [x, y, width] in output pixels (or 0..1 fractions) -> pixels, or None."""
    if value in (None, '', [], False):
        return None
    if isinstance(value, dict):
        value = [value.get(k) for k in ('x', 'y', 'width')] if 'width' in value else \
            [value.get(k) for k in ('x', 'y', 'w')]
    if isinstance(value, str):
        value = value.replace(',', ' ').split()
    try:
        vals = [float(v) for v in value]
        if len(vals) != 3 or not all(math.isfinite(v) for v in vals) or vals[2] <= 0:
            raise ValueError
    except (TypeError, ValueError):
        raise SystemExit('"face" in the plan should be three numbers: [x, y, width] of the head in output pixels, '
                         f'for example [{W // 2}, {int(H * 0.3)}, {int(W * 0.25)}].')
    if all(0 <= v <= 1 for v in vals):          # given as fractions of the frame
        vals = [vals[0] * W, vals[1] * H, vals[2] * W]
    return [min(max(vals[0], 0.0), float(W)), min(max(vals[1], 0.0), float(H)), min(max(vals[2], 8.0), W * 2.0)]


def out_width(arg, plan_value, info):
    width = arg
    if width is None and plan_value not in (None, ''):
        try:
            width = int(round(float(plan_value)))
        except (TypeError, ValueError):
            raise SystemExit(f'"width" in the plan should be a number of pixels like 1080, not {plan_value!r}.')
    if width is None:
        width = 1080
    if not MIN_WIDTH <= width <= MAX_WIDTH:
        fixed = min(max(width, MIN_WIDTH), MAX_WIDTH)
        note(f'width {width} is outside {MIN_WIDTH}-{MAX_WIDTH}, using {fixed}.')
        width = fixed
    W = track.even(min(width, info['w']) if info['w'] >= 640 else width)
    if info['w'] >= 640 and W > info['w']:      # odd source width: round down, never wider than the clip
        W -= 2
    H = track.even(info['h'] * W / info['w'])
    if H > 8192:                                # absurdly tall strip: keep the encoder happy
        H = 8192
        W = track.even(info['w'] * H / info['h'])
    return W, H


def still_times(text, last_t):
    out = []
    for part in str(text).replace(';', ',').split(','):
        if not part.strip():
            continue
        ts = seconds(part, '--still time')
        if ts < 0 or ts > last_t:
            fixed = min(max(ts, 0.0), last_t)
            note(f'--still {ts:g}s is outside the clip (0 to {last_t:.2f}s), using {fixed:.2f}s.')
            ts = fixed
        out.append(ts)
    if not out:
        raise SystemExit('--still needs one or more times in seconds, like --still 2.0,3.5')
    return out


def same_file(a, b):
    try:
        return os.path.exists(a) and os.path.exists(b) and os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def prepare_output(src, dst, still):
    dst = os.path.abspath(os.path.expanduser(dst))
    if os.path.isdir(dst):
        raise SystemExit(f'The output should be a file name, but this is a folder: {dst}')
    if same_file(src, dst):
        raise SystemExit('The output would overwrite your original clip. Give it a different name, '
                         'for example ' + os.path.splitext(os.path.basename(src))[0] + '_effects.mp4')
    folder = os.path.dirname(dst)
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as ex:
        raise SystemExit(f'Could not create the output folder {folder} ({ex.strerror or ex}).')
    return dst


def run_ffmpeg_encoder(cmd):
    """Start the encoder with its messages going to a temp file (a pipe could fill up and freeze the render)."""
    log = tempfile.TemporaryFile()
    try:
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=log), log
    except OSError as ex:
        log.close()
        raise SystemExit(f'Could not start ffmpeg ({ex}). Run  python scripts/setup.py  to check the install.')


def encoder_error(log):
    try:
        log.seek(0)
        lines = [ln.strip() for ln in log.read().decode('utf-8', 'replace').splitlines() if ln.strip()]
    except Exception:
        lines = []
    return ' | '.join(lines[-3:])[:400]


def main():
    for stream in (sys.stdout, sys.stderr):     # file names and text can hold any character: never crash printing
        try:
            if stream.isatty():
                stream.reconfigure(errors='replace')
            else:
                stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description='Put video effects on a talking-head clip.')
    ap.add_argument('args', nargs='*')
    ap.add_argument('--plan')
    ap.add_argument('--start')
    ap.add_argument('--end')
    ap.add_argument('--text')
    ap.add_argument('--opt', action='append', default=[], help='key=value, repeatable')
    ap.add_argument('--still', help='comma-separated times: save check PNGs instead of a video')
    ap.add_argument('--width', type=int)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--docs', action='store_true', help='print the effect reference as markdown')
    a = ap.parse_args()

    if a.list:
        for name in sorted(core.EFFECTS):
            print(f'{name:24s} {core.EFFECTS[name]["desc"]}')
        print(f'\n{len(core.EFFECTS)} effects')
        return
    if a.docs:
        aliases = {}
        for al, target in core.ALIASES.items():
            aliases.setdefault(target, []).append(al)
        print(f'# All {len(core.EFFECTS)} effects\n')
        print('Every effect also takes `start` and `end` (seconds). Options go in the plan next to `fx`, '
              'or on the command line as `--text` / `--opt key=value`.\n')
        print('| Code | What you get | Options |\n|---|---|---|')
        for name in sorted(core.EFFECTS):
            info = core.EFFECTS[name]
            esc = lambda x: str(x).replace('|', '\\|')  # noqa: E731  (keep markdown table cells intact)
            opts = '<br>'.join(f'`{k}`: {esc(v)}' for k, v in info['options'].items()) or '-'
            al = f' (also `{"`, `".join(sorted(aliases[name]))}`)' if name in aliases else ''
            print(f'| `{name}`{al} | {esc(info["desc"])} | {opts} |')
        return

    plan_extra = {}
    if a.plan:
        if len(a.args) < 2:
            sys.exit('usage: effects.py --plan plan.json in.mp4 out.mp4|check.png [--still t1,t2]')
        src, dst = a.args[0], a.args[1]
        plan, plan_extra = load_plan(a.plan)
    else:
        if len(a.args) < 3:
            sys.exit('usage: effects.py NAME in.mp4 out.mp4 [--start s --end s --text T --opt k=v]')
        name, src, dst = a.args[0], a.args[1], a.args[2]
        d = {'fx': name}
        if a.start is not None:
            d['start'] = a.start
        if a.end is not None:
            d['end'] = a.end
        if a.text is not None:
            d['text'] = a.text
        for kv in a.opt:
            k, _, v = kv.partition('=')
            if k.strip():
                d[k.strip()] = v
        plan = [d]

    plan = clean_effects(plan)                  # unknown effect names stop here, before any slow work
    if not plan:
        sys.exit('The plan has no effects in it. Add one, for example {"fx": "spotlight", "start": 1, "end": 4}.')
    src = os.path.abspath(os.path.expanduser(src))
    if os.path.splitext(src)[1].lower() in STILL_EXT + ('.heic', '.tif', '.tiff') and os.path.isfile(src):
        sys.exit(f'That is a picture, not a video: {os.path.basename(src)}. /effects needs a video clip.')
    info = track.probe(src)
    dst = prepare_output(src, dst, a.still)
    fps = info['fps']
    W, H = out_width(a.width, plan_extra.get('width'), info)
    dur = info['duration'] or 0
    vdur = info.get('vduration') or 0
    if vdur and (not dur or abs(dur - vdur) > 2.0 / fps):
        dur = vdur                              # the sound runs on after the picture: effects end with the picture
    for d in plan:                              # image folders may be given relative to the plan or the clip
        v = d.get('images')
        if isinstance(v, str) and v.strip() and not os.path.exists(os.path.expanduser(v.strip())):
            for base in ([os.path.dirname(os.path.abspath(a.plan))] if a.plan else []) + [os.path.dirname(src)]:
                if os.path.exists(os.path.join(base, v.strip())):
                    d['images'] = os.path.join(base, v.strip())
                    break
    wanted = len(plan)
    plan = set_windows(plan, dur, fps)
    if not plan:
        sys.exit(f'Nothing to render: {"the effect is" if wanted == 1 else "all the effects are"} outside the clip '
                 f'(it is {dur:.2f}s long). Fix the start and end times.')
    fxs = [core.Fx(d) for d in plan]
    face_override = read_face(plan_extra.get('face'), W, H)

    data = track.analyze(src, fps)
    n_frames = len(data['masks'])
    real_end = n_frames / fps
    for e in fxs:                               # the clip turned out shorter than its header said
        if e.end > real_end + 0.5 / fps:
            e.end = real_end
            e.d = max(0.05, e.end - e.start)
    stills = [Image.fromarray(s) for s in data['stills']]
    shared = {}

    if a.still:
        base, ext = os.path.splitext(dst)
        if ext.lower() not in STILL_EXT:
            ext = '.png'
        for ts in still_times(a.still, max(0.0, (n_frames - 1) / fps)):
            i = min(max(int(round(ts * fps)), 0), n_frames - 1)
            # ask for the moment just before frame i so ffmpeg hands back exactly that frame (and its mask matches)
            try:
                frame = track.read_frame_at(src, max(0.0, (i - 0.5) / fps), W, H)
            except RuntimeError as ex:
                sys.exit(f'Could not read the clip at {ts:.2f}s ({ex}).')
            c = build_ctx(frame, i, i / fps, data, W, H, fps, stills, shared, face_override)
            for e in fxs:                       # each still starts clean (nothing remembered from another time)
                e.cache = {}
            apply_effects(c, fxs)
            out = f'{base}_{ts:.2f}{ext}'
            try:
                img = Image.fromarray(to_bytes(c.img))
                img.save(out)
            except (OSError, ValueError) as ex:
                sys.exit(f'Could not save {out} ({ex}).')
            print('saved', out)
        return

    tmp = f'{dst}.{os.getpid()}.part.mp4'
    enc = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
           '-r', track.fps_arg(fps), '-i', '-']
    if info['audio']:
        enc += ['-i', src, '-map', '0:v:0', '-map', '1:a:0']
        if info.get('audio_codec') in AUDIO_COPY:
            enc += ['-c:a', 'copy']             # the original sound, bit for bit
        else:
            enc += ['-c:a', 'aac', '-b:a', '192k']
    # Colours: written as standard BT.709 and labelled as such, so players show them like the original.
    enc += ['-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p,'
                   'setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv',
            '-c:v', 'libx264', '-crf', '17', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
            '-f', 'mp4', tmp]
    p, log = run_ffmpeg_encoder(enc)
    total = max(1, n_frames)
    t0 = time.time()
    last = -1
    written = 0
    broken = None
    ok = False
    try:
        for i, frame in enumerate(track.read_frames(src, W, H, fps)):
            t = i / fps
            if any(e.start <= t < e.end for e in fxs):
                c = build_ctx(frame, i, t, data, W, H, fps, stills, shared, face_override)
                apply_effects(c, fxs)
                buf = to_bytes(c.img)
            else:
                buf = frame                     # no effect on screen: the frame goes through untouched
            try:
                p.stdin.write(memoryview(np.ascontiguousarray(buf)))
            except (BrokenPipeError, OSError) as ex:
                broken = ex                     # ffmpeg has stopped (bad output path, disk full...)
                break
            written += 1
            pct = min(9, int(i * 10 / total))
            if pct != last:
                last = pct
                print(f'rendering {pct * 10}%', flush=True)
        try:
            p.stdin.close()
        except (BrokenPipeError, OSError) as ex:
            broken = broken or ex
        p.wait()
        if broken is not None or p.returncode != 0:
            why = encoder_error(log)
            sys.exit('ffmpeg failed while encoding' + (f': {why}' if why else f' ({broken})' if broken else '') +
                     f'\n  (output: {dst})')
        if written == 0:
            sys.exit('Could not read any frames from the clip, so nothing was rendered.')
        try:
            os.replace(tmp, dst)
        except OSError:
            # the old output is open in a player (Windows locks it): keep the new render under another name
            alt = f'{os.path.splitext(dst)[0]}_{time.strftime("%H%M%S")}.mp4'
            try:
                os.replace(tmp, alt)
            except OSError as ex:
                sys.exit(f'Rendered, but could not save to {dst} ({ex.strerror or ex}). Close it if it is open '
                         'in a player and try again.')
            note(f'{os.path.basename(dst)} is open in another program, so the video was saved as {alt}')
            dst = alt
        ok = True
    finally:
        if not ok:
            try:
                if p.poll() is None:
                    try:
                        p.stdin.close()
                    except Exception:
                        pass
                    try:
                        p.wait(timeout=15)
                    except Exception:
                        p.kill()
                        p.wait()
            finally:
                try:
                    os.remove(tmp)              # never leave half a video behind
                except OSError:
                    pass
        log.close()
    print(f'done: {dst}  ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Stopped.')
    except MemoryError:
        sys.exit('Ran out of memory. Close other programs, or use a shorter clip or a smaller --width (e.g. 720).')
