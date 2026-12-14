---
name: effects
description: Put one of 30 video effects on the user's own talking-head clip and render a finished MP4 with their original sound (glass widgets, orbit, spotlight, to-do, apple toggles, match cut, backdrop word, comment box, confetti slam, checklist, countdown flip, timeline, messages, swipe, tap, scribble, red collage, liquid glass graph, locked on, headline wall, phone fan, cover star, profile wall, carousel spin, LED sign, fire word, crayon write, reject stamp, tier list, knockout text). Use when the user types /effects, names one of these effects, or asks to add an effect, overlay, sticker, glow, widget or animation to a video.
argument-hint: <effect> [notes, e.g. "from 2 to 5s", "word: CODES"]
---

# /effects

The user gives a clip (attached, dragged into the folder, or a path) and an effect name, plus optional notes
("from 3 to 6 seconds", "when I say 'watch'", "word: MONEY"). You plan it, check a few frames, render, and hand back
`<clip>_effects.mp4` next to their original. Their audio is kept as it is.

The user is usually not technical. Keep replies short, do the work for them, and never ask them to run commands.

`SKILL_DIR` below is the folder this SKILL.md is in. Use absolute paths in every command.

## 1. Setup (first time, or if a command fails with an import error)

```
python "SKILL_DIR/scripts/setup.py"
```

On Windows use `py` if `python` is not found. The first run takes a few minutes (it installs packages and downloads
two small models); later runs print READY in a second or two. The last line is `READY <path-to-python>`: use that
exact python for every command below (call it `PY`). It may be outside SKILL_DIR (on Windows, a skill in a long path
keeps its environment in `~/.claude-effects-venv`). Other last lines tell you what to fix:
- `NEED_FFMPEG`: install ffmpeg for them (Windows `winget install ffmpeg`, Mac `brew install ffmpeg`), then rerun.
- `NEED_PYTHON`: install Python 3.12 (Windows `winget install Python.Python.3.12`, Mac `brew install python@3.12`).
- `NEED_PACKAGES`: the package install failed (usually no internet, or no mediapipe build for this Python version;
  3.10-3.12 is safest). Fix and rerun.
- `NEED_MODELS`: the two model files could not be downloaded (usually no internet). Rerun once online.

## 2. Clip and effect

- Clip: the file they gave. If none, the only video in the folder; otherwise ask which one.
- Effect: match their words to a name in `references/codes.md` (aliases like `to-do`, `stamp`, `confetti` work).
  Not sure which they mean? Show 3 close matches and let them pick.
- Long clip? Effects look best over 2-6 seconds. Use the part they describe; if they name none and the clip is
  long, apply it to a strong 3-5 second moment and say which.

## 3. Timing to speech (when they say "when I say X", or for to-do / checklist / apple-toggles ticks)

```
PY "SKILL_DIR/scripts/words.py" "<clip>"
```

It prints every word with its start and end time (in video seconds). Use those times for `start`, `end` and
`ticks`. The first run installs faster-whisper and downloads a speech model, so give it a minute or two.

Ticks: `todo` ticks are video seconds; `apple-toggles` and `checklist` ticks are seconds from the effect's `start`
(subtract it).

## 4. Plan, check, render

1. Write the plan next to the clip as `<clip-name>_effects.json`:
   ```json
   {"effects": [
     {"fx": "spotlight", "start": 1.2, "end": 4.0, "text": "CODES"},
     {"fx": "confetti-slam", "start": 4.0, "end": 6.5, "text": "FREE"}
   ]}
   ```
   Options for each effect are in `references/codes.md`. Text on screen comes from what they say or what they
   type. Never invent numbers, reviews, handles or headlines: if an effect wants one (a follower count, their
   handle), ask once or leave that part out.
2. Check frames first (fast):
   ```
   PY "SKILL_DIR/scripts/effects.py" --plan "<plan.json>" "<clip>" "<folder>/check.png" --still 2.0,3.5
   ```
   It saves one PNG per time, named `check_2.00.png`, `check_3.50.png` (a time outside the clip is moved inside
   it and the file is named with that time). Pick times in the middle of each effect.
   Look at every PNG yourself. Fix the plan if text covers the face, is cut off, is hard to read, or the timing is
   off, then check again. Delete the check PNGs when you are done.
3. Render:
   ```
   PY "SKILL_DIR/scripts/effects.py" --plan "<plan.json>" "<clip>" "<clip-name>_effects.mp4"
   ```
   Output is 1080 px wide by default. For a 4K source add `--width 2160` (slower; a clip is never made wider than
   it already is). At 1080p, rendering takes roughly 10 seconds per second of video on a 6-core desktop (a 10 s
   clip is about 1.5-2 minutes; slower laptops take longer), plus a few seconds the first time to find the person.
   Tell the user roughly how long it will take before a long render.
4. Tell them where the file is, in one line, and remind them to watch it before posting.

Lines starting with `note:` mean the tool adjusted something (a window past the end of the clip, a misspelt or
unknown option, an images folder it could not read). Read them and fix the plan if the adjustment is not what the
user wanted. Errors are one plain line; set `EFFECTS_DEBUG=1` to see the full technical error if you need it.

One effect without a plan file:
```
PY "SKILL_DIR/scripts/effects.py" orbit "<clip>" "<out.mp4>" --start 2 --end 5 --text "WORD" --opt speed=0.5
```

## Rules

- Never cover the face. Effects already keep clear of it; if a check frame still shows something over the face,
  move it with its position option or shorten the text.
- Effects run in the order listed. Put camera effects (`locked-on`) first when they overlap others.
- Times can be seconds (`2.5`) or minutes:seconds (`"1:02"`). Rotated phone clips and HDR clips are handled.
  Clips longer than about 22 minutes must be cut first.
- Vertical phone videos with one person in frame work best. Cartoons and avatars work too: when no human face is
  found, the head is estimated from the body outline. If that guess is off (or the person is very small in frame),
  add `"face": [x, y, width]` at the top level of the plan, in output pixels or as fractions of the frame (0-1).
- The first run on a clip spends a few seconds finding the person; later runs reuse that from `.effects-cache`
  (a folder next to the clip; safe to delete).
- This skill adds visuals only. Sound effects and captions are up to the user.
