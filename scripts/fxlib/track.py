"""Video reading/writing and person tracking for /effects.

analyze() runs once per clip and caches its result in .effects-cache next to the clip:
  masks  : (N, h, w) uint8 person mask at analysis size (0..255)
  faces  : (N, 3) float32 face centre x, centre y and face width, as fractions of the frame width/height/width
  stills : (S, h, w, 3) uint8 small frames sampled evenly from the clip (used by card effects)
"""
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ANALYSIS_W = 384
CACHE_VERSION = 14
MASK_BUDGET = 320e6         # bytes of person masks kept in memory before long clips are analysed at a smaller size
MIN_ANALYSIS_W = 160
MAX_FRAMES = 40000          # about 22 minutes at 30 fps: longer clips should be cut down first
RAW_FRAMES = 320            # small frames kept uncompressed (longer clips keep them as JPEG to save memory)

_PROBED = {}
_HAS_FILTER = {}


def _tool(name):
    if not shutil.which(name):
        raise SystemExit(f'{name} was not found. Run  python scripts/setup.py  (it says how to install ffmpeg).')
    return name


def _ratio(text):
    try:
        num, _, den = str(text or '').partition('/')
        v = float(num) / (float(den) if den else 1.0)
        return v if math.isfinite(v) and v > 0 else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def _float(text):
    try:
        v = float(text)
        return v if math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _pick_fps(r, avg):
    """A constant frame rate to work at. The clip's base rate is used when it is a normal one (frames a phone
    dropped are then simply repeated, so timing stays exact). Variable-rate recordings that report a huge base
    rate (90000, 240) while really running at about 30 use their average instead."""
    fps = r if 1 <= r <= 61 else 0.0
    if not fps and 1 <= avg <= 240:
        fps = avg
        for std in (24000 / 1001, 24, 25, 30000 / 1001, 30, 48, 50, 60000 / 1001, 60):
            if abs(fps - std) / std < 0.012:
                fps = std
    if not fps and 61 < r <= 240:
        fps = r
    if not fps:
        return 30.0
    while fps > 61:                 # 120 / 240 fps footage: every 2nd / 4th frame is plenty and renders in time
        fps /= 2
    if fps < 20:                    # very low rates: repeat frames so the effect itself still moves smoothly
        fps *= math.ceil(24 / fps - 1e-6)
    return float(fps)


def fps_arg(fps):
    """fps as an exact fraction for ffmpeg ('30000/1001' rather than 29.97002997)."""
    fr = Fraction(float(fps)).limit_denominator(1001)
    return f'{fr.numerator}/{fr.denominator}' if fr.denominator != 1 else str(fr.numerator)


def probe(path):
    """Size (as displayed: rotation and pixel shape applied), frame rate, duration and audio of a video file."""
    path = os.fspath(path)
    try:
        st = os.stat(path)
    except OSError:
        raise SystemExit(f'Video not found: {path}')
    if os.path.isdir(path):
        raise SystemExit(f'That is a folder, not a video: {path}')
    key = (os.path.abspath(path), st.st_size, st.st_mtime)
    if key in _PROBED:
        return dict(_PROBED[key])
    res = subprocess.run(
        [_tool('ffprobe'), '-v', 'error', '-show_entries',
         'stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,'
         'sample_aspect_ratio,color_space,color_transfer,pix_fmt:stream_disposition=attached_pic:'
         'stream_side_data=rotation:stream_tags=rotate:format=duration',
         '-of', 'json', path], capture_output=True, stdin=subprocess.DEVNULL)
    try:
        j = json.loads(res.stdout.decode('utf-8', 'replace') or '{}')
    except ValueError:
        j = {}
    streams = j.get('streams') or []
    vids = [s for s in streams if s.get('codec_type') == 'video' and int(s.get('width') or 0) > 0
            and int(s.get('height') or 0) > 0]
    real = [s for s in vids if not (s.get('disposition') or {}).get('attached_pic')]
    if not (real or vids):
        why = res.stderr.decode('utf-8', 'replace').strip().splitlines()[-1:] or ['no video stream in it']
        raise SystemExit(f'Could not read "{os.path.basename(path)}" as a video ({why[0][:160]}).')
    v = (real or vids)[0]
    w, h = int(v['width']), int(v['height'])
    sar = _ratio(str(v.get('sample_aspect_ratio') or '1:1').replace(':', '/'))
    if sar and abs(sar - 1) > 0.01:             # non-square pixels: ffmpeg scales to the displayed shape
        if sar > 1:
            w = int(round(w * sar))
        else:
            h = int(round(h / sar))
    rot = 0.0
    for sd in v.get('side_data_list') or []:
        if 'rotation' in sd:
            rot = _float(sd['rotation'])
    if not rot:
        rot = _float((v.get('tags') or {}).get('rotate'))
    if int(round(rot / 90.0)) % 2:              # phone video stored on its side: ffmpeg turns it upright
        w, h = h, w
    fps = _pick_fps(_ratio(v.get('r_frame_rate')), _ratio(v.get('avg_frame_rate')))
    auds = [s for s in streams if s.get('codec_type') == 'audio']
    dur = _float((j.get('format') or {}).get('duration'))
    vdur = _float(v.get('duration')) or dur
    matrix = str(v.get('color_space') or 'unknown').lower()
    info = {'w': w, 'h': h, 'fps': fps, 'duration': dur or vdur, 'audio': bool(auds),
            # extras (not used by effects)
            'vduration': vdur or dur, 'vindex': int(v.get('index') or 0),
            'audio_codec': str(auds[0].get('codec_name') or '') if auds else '',
            'frames': int(_float(v.get('nb_frames'))),
            'hdr': str(v.get('color_transfer') or '').lower() in ('smpte2084', 'arib-std-b67'),
            # untagged HD video is BT.709 to every player, but ffmpeg would convert it as BT.601
            'matrix': 'bt709' if matrix in ('unknown', 'unspecified', '', 'gbr', 'reserved') and max(w, h) >= 1280
            else ''}
    _PROBED[key] = dict(info)
    return info


def even(n):
    """The nearest even whole number (video sizes must be even)."""
    return max(2, 2 * int(float(n) / 2 + 0.5))


def _has_filter(name):
    if name not in _HAS_FILTER:
        try:
            out = subprocess.run([_tool('ffmpeg'), '-hide_banner', '-filters'], capture_output=True,
                                 stdin=subprocess.DEVNULL).stdout.decode('utf-8', 'replace')
            _HAS_FILTER[name] = any(line.split()[1:2] == [name] for line in out.splitlines())
        except Exception:
            _HAS_FILTER[name] = False
    return _HAS_FILTER[name]


def _to_rgb(path, w, h, exact=True):
    """The filter chain that turns the clip's video into w x h RGB the way a player shows it. exact=False is the
    quicker conversion the tracking has always been fed (about 2 levels darker); the person mask is sensitive to
    its input, so tracking keeps it while everything that reaches the output uses the exact one."""
    try:
        info = probe(path)
    except SystemExit:
        info = {}
    chain = []
    if info.get('hdr') and _has_filter('zscale') and _has_filter('tonemap'):
        # HDR phone video (HLG / PQ): tone-map to normal range, otherwise it comes out dark, grey and washed out.
        # 203 nits is where HDR puts ordinary white (BT.2408); brighter highlights are rolled off softly.
        chain += ['zscale=t=linear:npl=203', 'format=gbrpf32le', 'zscale=p=bt709', 'tonemap=tonemap=mobius:desat=0',
                  'zscale=t=bt709:m=bt709:r=tv', 'format=yuv420p']
        matrix = ''
    else:
        matrix = info.get('matrix') or ''
    scale = f'scale={int(w)}:{int(h)}:flags=bicubic'
    if exact:
        scale += '+accurate_rnd+full_chroma_int'
        if matrix:
            scale += f':in_color_matrix={matrix}'
    return ','.join(chain + [scale, 'setsar=1', 'format=rgb24']), info


def read_frames(path, w, h, fps, exact=True):
    """Yield RGB uint8 frames resized to w x h at a constant fps (frame i is the picture at i / fps seconds)."""
    vf, info = _to_rgb(path, w, h, exact)
    # start_time=0 keeps the frames lined up with the audio when the video track starts a little late
    cmd = [_tool('ffmpeg'), '-v', 'error', '-nostdin', '-i', path, '-map', f'0:{info.get("vindex", "v:0")}',
           '-vf', f'fps=fps={fps_arg(fps)}:start_time=0,{vf}', '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, bufsize=10 ** 8)
    size = w * h * 3
    done = False
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        done = True
    finally:
        if not done:
            p.kill()            # the caller stopped early: do not leave ffmpeg decoding the rest of the clip
        p.stdout.close()
        p.wait()
        if done and p.returncode not in (0, None):
            print('warning: ffmpeg stopped early while reading the clip (the file may be damaged); '
                  'the video ends where it stopped.', file=sys.stderr, flush=True)


def read_frame_at(path, t, w, h):
    """One RGB frame at (or just after) t seconds. Past the end of the clip it gives the last frame it can find."""
    vf, info = _to_rgb(path, w, h)
    t = max(0.0, _float(t))
    size = w * h * 3
    err = b''
    for back in (0.0, 0.08, 0.25, 1.0, 3.0, 1e9):
        ts = max(0.0, t - back)
        seek = ['-ss', f'{ts:.4f}'] if ts > 0 else []       # (seeking to 0 finds nothing in some one-frame files)
        cmd = [_tool('ffmpeg'), '-v', 'error', '-nostdin'] + seek + ['-i', path,
               '-map', f'0:{info.get("vindex", "v:0")}', '-frames:v', '1', '-vf', vf, '-f', 'rawvideo', '-']
        res = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL)
        if len(res.stdout) >= size:
            return np.frombuffer(res.stdout[:size], np.uint8).reshape(h, w, 3)
        err = res.stderr or err
        if ts <= 0:
            break
    why = err.decode('utf-8', 'replace').strip().splitlines()[-1:] or ['']
    raise RuntimeError(f'could not read a frame at {t:.2f}s {why[0][:160]}'.strip())


def _clean_mask(conf):
    """Keep the main person shape only: drops stray blobs (e.g. a patch of wall the model mistakes for a person)."""
    binary = (conf > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if n <= 1:
        return conf * 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = areas.max()
    keep = np.zeros(n, np.uint8)
    for i, a in enumerate(areas, start=1):
        # keep the biggest region and anything that is a real part of the body, not specks
        if a >= big * 0.18:
            keep[i] = 1
    region = keep[labels].astype(np.float32)
    region = cv2.dilate(region, np.ones((5, 5), np.uint8))
    return conf * region


def _stabilise(masks, radius=2, free=False):
    """Median over neighbouring frames removes shapes that flicker in for a moment (e.g. a wisp of 'person' above
    a cartoon head), then low-confidence grey is pushed towards background and stray blobs are dropped again.
    masks: list of (h, w) uint8. Works a few frames at a time so a long clip does not need gigabytes; with
    free=True the input list is emptied as it goes."""
    n = len(masks)
    out = np.empty((n,) + masks[0].shape, np.uint8)
    for i in range(n):
        lo, hi = max(0, i - radius), min(n, i + radius + 1)
        m = np.median(np.stack(masks[lo:hi]).astype(np.float32) / 255.0, axis=0)
        # top of the confidently-detected body: anything weak floating above it (a plume over a cartoon head,
        # a lamp, a plant) is removed; a small margin keeps soft hair edges
        core = (m > 0.9).astype(np.uint8)
        nc, lab, st, _ = cv2.connectedComponentsWithStats(core, 8)
        if nc > 1:
            big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            top = st[big, cv2.CC_STAT_TOP]
            cut = max(0, int(top - m.shape[0] * 0.015))
            m[:cut] = 0
            fade = np.linspace(0, 1, max(1, top - cut + 1))[:, None]
            m[cut:top + 1] *= np.maximum(fade, (m[cut:top + 1] > 0.9))
        m = np.clip((m - 0.3) / 0.5, 0, 1)
        out[i] = (_clean_mask(m) * 255).astype(np.uint8)
        if free and i - radius >= 0:
            masks[i - radius] = None            # no later frame looks back this far
    return out


def _top_row(m):
    rows = np.where((m > 127).sum(1) > m.shape[1] * 0.02)[0]
    return int(rows[0]) if len(rows) else None


def _trim_ghosts(masks, faces, frames):
    """Remove 'person' mask that is not a person: the plume the model sometimes invents above a cartoon head.
    Shape alone cannot tell such a plume from a raised hand, a hat, or a head that moves up, so the picture decides:
    a ghost shows nothing but the empty room. Mask is only dropped where all of this holds:
      - it is above the head (or in a narrow band under the head top, joined to a blob that is above the head),
      - the person is usually not there (mask present in under half of the clip), and
      - the frame there looks the same as the clip's still background (per-pixel median colour over the clip).
    With a moving camera or a changing background nothing matches the still background, so nothing is removed.
    masks: (N, h, w) uint8, changed in place. faces: per frame (centre x, centre y, width) in mask pixels, or None.
    frames: the N RGB frames at mask size (anything indexable)."""
    n, h, w = masks.shape
    rows = [_top_row(m) for m in masks]
    tops = [t for t in rows if t is not None]
    if n < 5 or not tops:
        return masks
    pick = np.unique(np.linspace(0, n - 1, min(n, 48)).astype(int))      # a sample keeps this fast on long clips
    rare = (masks[pick] > 25).mean(0) < 0.5
    plate = np.median(np.stack([frames[i] for i in pick]), axis=0).astype(np.float32)
    plate = cv2.GaussianBlur(plate, (0, 0), 1.0)
    # Head top per frame. Where a face is found it is predicted from the face (how far the head top sits above the
    # face is learned from this clip), so it follows a person who stands up or leans in. Without any face it is the
    # clip's usual top row.
    head = np.full(n, float(np.median(tops)))
    margin = np.full(n, h * 0.045)
    seen = [i for i, f in enumerate(faces) if f is not None]
    ratios = [(faces[i][1] - rows[i]) / max(1.0, faces[i][2]) for i in seen if rows[i] is not None]
    if ratios:
        k = float(np.median(ratios))
        idx = np.arange(n)
        head = np.interp(idx, seen, [faces[i][1] - k * faces[i][2] for i in seen])
        head = np.array([np.median(head[max(0, i - 3):i + 4]) for i in range(n)])    # ignore detector jitter
        margin = h * 0.015 + 0.08 * np.interp(idx, seen, [faces[i][2] for i in seen])
    kern = np.ones((3, 3), np.uint8)
    amin = max(40, int(h * w * 0.001))                # smaller than this is a sliver of soft edge, not a plume
    out = masks
    for i in range(n):
        line = int(head[i] - margin[i])               # rows above this are clearly above the head
        if line <= 0:
            continue
        end = int(min(h, head[i] + h * 0.06))         # the band under the head top that a ghost may reach into
        cand = (masks[i, :end] > 12) & rare[:end]
        n_above = int(cand[:line].sum())
        if n_above < amin:
            continue
        diff = np.abs(cv2.GaussianBlur(frames[i][:end], (0, 0), 1.0).astype(np.float32) - plate[:end]).max(2)
        ghost = cand & (diff < 12)
        n_ghost = int(ghost[:line].sum())
        # a real hand or hat above the head does not look like the empty room: leave the whole frame alone
        if n_ghost < amin or n_ghost < 0.7 * n_above:
            continue
        ghost = cv2.morphologyEx(ghost.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) & cand
        nc, lab, st, _ = cv2.connectedComponentsWithStats(ghost.astype(np.uint8), 8)
        kill = np.zeros(ghost.shape, np.uint8)
        for j in range(1, nc):
            if st[j, cv2.CC_STAT_TOP] < line and int((lab[:line] == j).sum()) >= amin:
                kill[lab == j] = 1
        if not kill.any():
            continue
        soft = cv2.GaussianBlur(cv2.dilate(kill, kern).astype(np.float32), (0, 0), max(1.0, h * 0.003))
        out[i, :end] = (masks[i, :end] * (1.0 - soft)).astype(np.uint8)
    return out


def _face_from_mask(m, near=None):
    """Estimate the head from the top of the person mask (used when no human face is detected, e.g. cartoons).
    near: x of the head in the previous frame, used to stay on the same person when two are in shot."""
    rows = np.where((m > 0.5).sum(1) > m.shape[1] * 0.02)[0]
    if not len(rows):
        return None
    top, bottom = rows[0], rows[-1]
    span = max(8, bottom - top)
    band = m[top + int(span * 0.08): top + int(span * 0.22)] > 0.5
    cols = np.where(band.any(0))[0]
    if not len(cols):
        return None
    gaps = np.where(np.diff(cols) > m.shape[1] * 0.06)[0]
    if len(gaps):
        # two heads side by side: take one person (the one followed so far, else the bigger), not the gap between
        groups = np.split(cols, gaps + 1)
        if near is not None:
            cols = min(groups, key=lambda g: abs((g[0] + g[-1]) / 2 - near))
        else:
            cols = max(groups, key=lambda g: int((m[:, g[0]:g[-1] + 1] > 0.5).sum()))
        own = np.where((m[:, cols[0]:cols[-1] + 1] > 0.5).sum(1) > max(2, len(cols) * 0.1))[0]
        if len(own):
            top = own[0]
    head_w = (cols.max() - cols.min()) * 0.78
    cx = float(cols.mean())
    fw = float(np.clip(head_w, m.shape[1] * 0.12, m.shape[1] * 0.55))
    return cx, top + fw * 0.72, fw


def _smooth(vals, fps, tau=0.2):
    idx = [i for i, v in enumerate(vals) if v is not None]
    if not idx:
        return None
    arr = np.array([v if v is not None else (np.nan, np.nan, np.nan) for v in vals], np.float64)
    for k in range(3):
        col = arr[:, k]
        good = ~np.isnan(col)
        col[~good] = np.interp(np.where(~good)[0], np.where(good)[0], col[good])
        arr[:, k] = col
    a = 1 - np.exp(-1 / (fps * tau))
    for i in range(1, len(arr)):
        arr[i] = arr[i - 1] + a * (arr[i] - arr[i - 1])
    for i in range(len(arr) - 2, -1, -1):
        arr[i] = arr[i + 1] + a * (arr[i] - arr[i + 1])
    return arr


class _FrameStore:
    """Every small frame of the clip. Short clips keep them as they are; past RAW_FRAMES they are held as JPEG,
    so a long clip costs megabytes instead of gigabytes."""

    def __init__(self, raw_limit=RAW_FRAMES):
        self.items, self.packed, self.raw_limit = [], False, raw_limit

    @staticmethod
    def _pack(fr):
        ok, buf = cv2.imencode('.jpg', np.ascontiguousarray(fr[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 95])
        return buf if ok else fr

    def add(self, fr):
        if not self.packed and len(self.items) >= self.raw_limit:
            self.items = [self._pack(f) for f in self.items]
            self.packed = True
        self.items.append(self._pack(fr) if self.packed else fr)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[int(i)]
        if it.ndim == 3:
            return it
        return np.ascontiguousarray(cv2.imdecode(it, cv2.IMREAD_COLOR)[..., ::-1])


def _cache_file(path, key):
    """Where this clip's tracking is cached: next to the clip, or the temp folder when that is read-only."""
    for folder in (os.path.join(os.path.dirname(os.path.abspath(path)), '.effects-cache'),
                   os.path.join(tempfile.gettempdir(), 'effects-cache')):
        try:
            os.makedirs(folder, exist_ok=True)
            probe_file = os.path.join(folder, f'.write-test-{os.getpid()}')
            with open(probe_file, 'w'):
                pass
            os.remove(probe_file)
        except OSError:
            continue
        try:        # sweep up: temp files of runs that were killed half-way, and tracking nobody has used in a month
            now = time.time()
            for name in os.listdir(folder):
                full = os.path.join(folder, name)
                age = now - os.path.getmtime(full)
                if (name.endswith('.tmp.npz') and age > 3600) or (name.endswith('.npz') and age > 30 * 86400):
                    os.remove(full)
        except OSError:
            pass
        return os.path.join(folder, key + '.npz')
    return None


def _load_cache(cache):
    if not cache or not os.path.exists(cache):
        return None
    try:
        with np.load(cache) as d:
            out = {'masks': d['masks'], 'faces': d['faces'], 'stills': d['stills']}
        ok = (out['masks'].ndim == 3 and len(out['masks']) > 0 and out['faces'].shape == (len(out['masks']), 3)
              and out['stills'].ndim == 4 and len(out['stills']) > 0 and np.isfinite(out['faces']).all())
        if ok:
            try:
                os.utime(cache)                 # mark as used, so the monthly sweep keeps it
            except OSError:
                pass
            return out
    except Exception:
        pass
    try:                # a half-written or damaged cache file: throw it away and track again
        os.remove(cache)
    except OSError:
        pass
    return None


def analyze(path, fps, n_stills=10, log=print):
    info = probe(path)
    st = os.stat(path)
    aw = ANALYSIS_W
    ah = even(info['h'] * aw / info['w'])
    n_est = int((info.get('vduration') or info['duration'] or 0) * fps) + 2
    if n_est > MAX_FRAMES:
        raise SystemExit(f'This clip is {n_est / fps / 60:.0f} minutes long, which is too long to track in one go. '
                         'Cut out the part you want the effect on (a minute or two) and run it on that.')
    if n_est * aw * ah > MASK_BUDGET:           # long clip: track at a smaller size so it fits in memory
        aw = max(MIN_ANALYSIS_W, even(aw * math.sqrt(MASK_BUDGET / (n_est * aw * ah))))
        ah = even(info['h'] * aw / info['w'])
    key = hashlib.sha1(f'{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}|{fps}|{aw}x{ah}|{CACHE_VERSION}'
                       .encode('utf-8', 'surrogatepass')).hexdigest()[:16]
    cache = _cache_file(path, key)
    hit = _load_cache(cache)
    if hit is not None:
        return hit

    seg_path = os.path.join(ROOT, 'models', 'selfie_segmenter.tflite')
    face_path = os.path.join(ROOT, 'models', 'blaze_face_short_range.tflite')
    if not (os.path.exists(seg_path) and os.path.exists(face_path)):
        raise SystemExit('Models missing: run  python scripts/setup.py  first.')
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
    except ImportError as ex:
        raise SystemExit(f'A package is missing ({ex}). Run  python scripts/setup.py  and use the python it prints.')
    try:
        # models are passed as bytes: MediaPipe cannot open files in folders with non-English names on Windows
        with open(seg_path, 'rb') as fh:
            seg_model = fh.read()
        with open(face_path, 'rb') as fh:
            face_model = fh.read()
        seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=seg_model), running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True, output_category_mask=False))
        det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_buffer=face_model), running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=0.55))
    except Exception as ex:
        raise SystemExit(f'Could not load the tracking models ({str(ex).strip().splitlines()[-1][:160]}). '
                         'Delete the models folder and run  python scripts/setup.py  again.')

    log('Reading the clip and finding you in every frame (first time only)...')
    masks, faces, frames_small = [], [], _FrameStore()
    last_ms = -1
    last_face = None
    for i, fr in enumerate(read_frames(path, aw, ah, fps, exact=False)):
        if i >= MAX_FRAMES:
            break
        ms = max(last_ms + 1, int(i * 1000 / fps))      # MediaPipe needs strictly rising timestamps
        last_ms = ms
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(fr))
        conf = seg.segment_for_video(img, ms).confidence_masks[-1].numpy_view().astype(np.float32)
        conf = conf.reshape(conf.shape[0], conf.shape[1])
        if conf.shape != (ah, aw):
            conf = cv2.resize(conf, (aw, ah))
        conf = _clean_mask(conf)
        masks.append((np.clip(conf, 0, 1) * 255).astype(np.uint8))
        res = det.detect_for_video(img, ms)
        face = None
        boxes = [d.bounding_box for d in res.detections or [] if d.bounding_box.width > 0 and d.bounding_box.height > 0]
        if boxes:
            b = max(boxes, key=lambda bb: bb.width * bb.height)
            if len(boxes) > 1 and last_face is not None:
                # two people in shot: stay on the one already being followed instead of hopping between faces
                near = min(boxes, key=lambda bb: (bb.origin_x + bb.width / 2 - last_face[0]) ** 2 +
                           (bb.origin_y + bb.height / 2 - last_face[1]) ** 2)
                off = math.hypot(near.origin_x + near.width / 2 - last_face[0],
                                 near.origin_y + near.height / 2 - last_face[1])
                if off < 0.75 * last_face[2] and near.width * near.height > 0.3 * b.width * b.height:
                    b = near
            face = (b.origin_x + b.width / 2, b.origin_y + b.height / 2, float(b.width))
            last_face = face
        faces.append(face)
        frames_small.add(fr)
        if i and i % 900 == 0:
            log(f'  ...{i} frames')
    seg.close()
    det.close()
    if not masks:
        raise SystemExit('Could not read any frames from the clip (is it a video file ffmpeg can open?).')

    masks = _stabilise(masks, free=True)
    masks = _trim_ghosts(masks, faces, frames_small)
    near = None
    for i, f in enumerate(faces):
        if f is None:
            f = faces[i] = _face_from_mask(masks[i].astype(np.float32) / 255.0, near)
        if f is not None:
            near = f[0]
    sm = _smooth(faces, fps)
    if sm is None:
        # nobody found anywhere in the clip: effects are laid out around where a presenter's head would be
        sm = np.array([[aw / 2, ah * 0.35, aw * 0.25]] * len(masks))
    faces_n = np.stack([sm[:, 0] / aw, sm[:, 1] / ah, sm[:, 2] / aw], 1).astype(np.float32)
    faces_n[:, 2] = np.clip(faces_n[:, 2], 0.03, 1.0)   # a face is never a dot: keeps layout maths away from zero
    pick = np.linspace(0, len(frames_small) - 1, min(n_stills, len(frames_small))).astype(int)
    stills = None
    if aw < ANALYSIS_W:         # tracked small: the card effects still get their pictures at the usual size
        try:
            sh = even(info['h'] * ANALYSIS_W / info['w'])
            stills = np.stack([read_frame_at(path, max(0.0, (i - 0.5) / fps), ANALYSIS_W, sh) for i in pick])
        except Exception:
            stills = None
    if stills is None:
        stills = np.stack([frames_small[i] for i in pick])
    if cache:
        tmp = cache + f'.{os.getpid()}.tmp.npz'
        try:
            np.savez_compressed(tmp, masks=masks, faces=faces_n, stills=stills)
            os.replace(tmp, cache)
        except OSError:
            # disk full, read-only folder, or another run saved the same file this instant: carry on without it
            try:
                os.remove(tmp)
            except OSError:
                pass
    return {'masks': masks, 'faces': faces_n, 'stills': stills}
