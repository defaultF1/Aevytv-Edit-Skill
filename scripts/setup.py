"""One-time setup for the /effects skill.

Run with any Python 3.10+:  python scripts/setup.py
It is safe to run again. The last line is either READY <path-to-python> or NEED_<THING>: <what to do>.

What it does:
  1. checks that ffmpeg and ffprobe are on PATH
  2. creates a private virtual environment in .venv (so nothing touches your system Python)
  3. installs the packages in requirements.txt into it
  4. downloads the two small MediaPipe models from Google's official model storage
"""
import os
import shutil
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Windows cannot load some package DLLs from very deep folders, so a skill that lives in a long path
# keeps its environment in a short folder in the user's home instead. Override with EFFECTS_VENV.
VENV = os.environ.get('EFFECTS_VENV') or (
    os.path.join(os.path.expanduser('~'), '.claude-effects-venv')
    if os.name == 'nt' and len(ROOT) > 90 else os.path.join(ROOT, '.venv'))
MODELS = {
    'selfie_segmenter.tflite':
        'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite',
    'blaze_face_short_range.tflite':
        'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite',
}


def venv_python():
    if os.name == 'nt':
        return os.path.join(VENV, 'Scripts', 'python.exe')
    return os.path.join(VENV, 'bin', 'python')


def say(msg):
    print(msg, flush=True)


def run(cmd):
    """Run a command quietly. Returns (ok, last lines of what it printed)."""
    try:
        res = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL)
    except OSError as ex:
        return False, str(ex)
    text = (res.stderr or res.stdout or b'').decode('utf-8', 'replace').strip()
    return res.returncode == 0, '\n'.join(text.splitlines()[-6:])[-800:]


def download(url, dst):
    """Fetch a model file. A stalled connection gives up after a minute instead of hanging forever."""
    tmp = dst + '.part'
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, 'wb') as fh:
            shutil.copyfileobj(resp, fh)
        if os.path.getsize(tmp) < 50000:        # an error page, not a model
            raise OSError('the download was incomplete')
        os.replace(tmp, dst)
        return None
    except Exception as ex:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return f'{type(ex).__name__}: {ex}'


def main():
    for stream in (sys.stdout, sys.stderr):     # the python path can hold any character: never crash printing it
        try:
            if not stream.isatty():
                stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    if sys.version_info[:2] < (3, 10):
        say('NEED_PYTHON: Python 3.10 or newer is required (python.org/downloads), then run this again')
        return 1
    for tool in ('ffmpeg', 'ffprobe'):
        if not shutil.which(tool):
            say('NEED_FFMPEG: install ffmpeg first (Windows: winget install ffmpeg, Mac: brew install ffmpeg, '
                'Linux: your package manager), then run this again')
            return 1

    try:
        encoders = subprocess.run(['ffmpeg', '-hide_banner', '-encoders'], capture_output=True,
                                  stdin=subprocess.DEVNULL).stdout.decode('utf-8', 'replace')
    except OSError:
        encoders = 'libx264'                    # cannot tell: do not block setup on this check
    if encoders.strip() and 'libx264' not in encoders:
        say('NEED_FFMPEG: this ffmpeg cannot write H.264 video (no libx264). Install a full build '
            '(Windows: winget install ffmpeg, Mac: brew install ffmpeg), then run this again')
        return 1

    py = venv_python()
    if os.path.exists(py) and not run([py, '-c', 'print(1)'])[0]:
        say('The private Python environment is broken (its Python was removed or updated). Rebuilding it ...')
        shutil.rmtree(VENV, ignore_errors=True)
    if not os.path.exists(py):
        say(f'Creating a private Python environment in {VENV} ...')
        ok, out = run([sys.executable, '-m', 'venv', VENV])
        if not ok or not os.path.exists(py):
            say('NEED_PYTHON: could not create the Python environment (on Linux install python3-venv; otherwise '
                'reinstall Python 3.12), then run this again:\n' + out)
            return 1

    ok = run([py, '-c', 'import mediapipe, cv2, PIL, numpy'])[0]
    if not ok:
        say('Installing packages (first time only, 1-3 minutes) ...')
        run([py, '-m', 'ensurepip', '--upgrade'])
        run([py, '-m', 'pip', 'install', '-q', '--upgrade', 'pip'])        # nice to have; an old pip still works
        ok, out = run([py, '-m', 'pip', 'install', '-q', '-r', os.path.join(ROOT, 'requirements.txt')])
        if not ok:
            say(f'NEED_PACKAGES: package install failed (Python {sys.version_info[0]}.{sys.version_info[1]}; '
                'no internet, or no mediapipe build for this Python: 3.10-3.12 is safest):\n' + out)
            return 1

    try:
        os.makedirs(os.path.join(ROOT, 'models'), exist_ok=True)
    except OSError as ex:
        say(f'NEED_MODELS: cannot write to {os.path.join(ROOT, "models")} ({ex})')
        return 1
    for name, url in MODELS.items():
        dst = os.path.join(ROOT, 'models', name)
        if os.path.exists(dst) and os.path.getsize(dst) > 50000:
            continue
        say(f'Downloading {name} ...')
        err = download(url, dst) or (None if os.path.exists(dst) else 'not saved')
        if err:
            say(f'NEED_MODELS: could not download {name} ({err}). Check the internet connection and run this '
                f'again, or save {url} into {os.path.join(ROOT, "models")} by hand')
            return 1

    ok, out = run([py, '-c', 'import mediapipe, cv2, PIL, numpy; print("ok")'])
    if not ok:
        say('NEED_PACKAGES: package install failed:\n' + out)
        return 1
    say('READY ' + py)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit('Stopped.')
