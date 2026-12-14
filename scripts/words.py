"""Print the words spoken in a clip with their times, so effects can be timed to speech.

  python words.py clip.mp4            -> one line per word:  12.34  13.01  word
  python words.py clip.mp4 --json     -> JSON list of {"word", "start", "end"}

Uses faster-whisper (installed into the skill's environment the first time). Set WHISPER_MODEL to
tiny / base / small / medium for speed vs accuracy (default: base).
"""
import json
import os
import subprocess
import sys


def audio_offset(clip):
    """Seconds between the start of the file and the start of its sound (usually 0). None if there is no sound."""
    try:
        res = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                              'stream=codec_type,start_time:format=start_time', '-of', 'json', clip],
                             capture_output=True, stdin=subprocess.DEVNULL)
        j = json.loads(res.stdout.decode('utf-8', 'replace') or '{}')
    except (OSError, ValueError):
        return 0.0                              # cannot tell: let the transcriber try

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0
    streams = j.get('streams')
    if streams is None:
        return 0.0
    audio = [s for s in streams if s.get('codec_type') == 'audio']
    if not audio:
        return None
    return max(0.0, num(audio[0].get('start_time')) - num((j.get('format') or {}).get('start_time')))


def main():
    for stream in (sys.stdout, sys.stderr):     # words can be in any language: never crash printing them
        try:
            if stream.isatty():
                stream.reconfigure(errors='replace')
            else:
                stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    args = [a for a in sys.argv[1:] if a != '--json']
    as_json = '--json' in sys.argv[1:]
    if len(args) != 1:
        sys.exit('usage: words.py clip.mp4 [--json]')
    clip = os.path.abspath(os.path.expanduser(args[0]))
    if not os.path.isfile(clip):
        sys.exit(f'Video not found: {clip}')
    offset = audio_offset(clip)
    if offset is None:
        sys.exit('This clip has no sound, so there are no words to find. Ask for the times in seconds instead.')
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print('Installing faster-whisper (first time only)...', file=sys.stderr, flush=True)
        res = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'faster-whisper'])
        if res.returncode != 0:
            sys.exit('Could not install faster-whisper (no internet?). Ask for the times in seconds instead, '
                     'or try again later.')
        try:
            from faster_whisper import WhisperModel
        except ImportError as ex:
            sys.exit(f'faster-whisper was installed but does not load ({ex}).')
    name = os.environ.get('WHISPER_MODEL', 'base')
    try:
        model = WhisperModel(name, device='cpu', compute_type='int8')
    except Exception as ex:
        sys.exit(f'Could not load the "{name}" speech model ({type(ex).__name__}: {str(ex)[:200]}). The first run '
                 'downloads it, so check the internet connection; WHISPER_MODEL must be tiny, base, small or medium.')
    words = []
    try:
        segments, _ = model.transcribe(clip, word_timestamps=True, vad_filter=True)
        for seg in segments:
            for w in seg.words or []:
                text = w.word.strip()
                if text:
                    words.append({'word': text, 'start': round(w.start + offset, 2), 'end': round(w.end + offset, 2)})
    except Exception as ex:
        sys.exit(f'Could not read the speech in this clip ({type(ex).__name__}: {str(ex)[:200]}).')
    if as_json:
        print(json.dumps(words, ensure_ascii=False))
    else:
        for w in words:
            print(f"{w['start']:7.2f} {w['end']:7.2f}  {w['word']}")
    if not words:
        print('No speech found in this clip.', file=sys.stderr)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Stopped.')
