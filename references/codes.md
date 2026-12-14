# All 30 effects

## Plan files

A plan is a JSON file with a list of effects. They run in the order listed.

```json
{
  "width": 1080,
  "face": [540, 520, 260],
  "effects": [
    {"fx": "spotlight", "start": 0.5, "end": 3.0, "text": "CODES"},
    {"fx": "todo", "start": 3.0, "end": 7.5, "text": "Film it|Type one line|Post it", "ticks": "4.0|5.5|7.0"}
  ]
}
```

- `fx`: the effect code (or an alias) from the table below.
- `start`, `end`: seconds in the video (`2.5`) or minutes:seconds (`"1:02"`). Leave them out and the effect runs for the whole clip. Windows past the end of the clip are trimmed to fit, with a `note:`.
- Every other key is an option for that effect (see the table). Lists are joined with `|`, e.g. `"text": "One|Two|Three"`.
- `width` (top level, optional): output width in pixels. Default 1080, kept between 320 and 4096. A clip narrower than that keeps its own width (very small clips under 640 px are scaled up). `--width` on the command line wins.
- `face` (top level, optional): `[x, y, width]` of the head, in output pixels or as fractions of the frame (0-1). Only needed when the automatic face/head position is off (some cartoons, a very small person). It replaces tracking for the whole clip.

On the command line, one effect takes the same options: `--start`, `--end`, `--text`, and `--opt key=value` for the rest.

## Timing ticks

- `todo` ticks are **video seconds** (the same clock as `start` and `end`).
- `apple-toggles` and `checklist` ticks are **seconds from the effect's start**. An effect starting at 3.0 with `"ticks": "1|2"` ticks at 4.0 and 5.0 in the video.
- Leave `ticks` out and they are spread evenly across the effect.

## Effects

| Code | What you get | Options |
|---|---|---|
| `apple-toggles` (also `ios-toggles`, `toggles`) | an iOS settings card whose switches flip on one by one | `text`: rows joined by \| (Good lighting\|Main character\|Edited by Claude)<br>`ticks`: seconds from effect start when each switch flips, joined by \| (evenly spaced)<br>`pos`: above (over your head) or below (under your chin) (above) |
| `backdrop-word` (also `text-behind`, `word`) | a giant word drops in from above and sits behind your head | `text`: the word (WOW)<br>`font`: anton (bold, default), serif, or any font name<br>`color`: word colour (white) |
| `carousel-spin` (also `carousel`) | a 3D carousel of tall cards spins around you at chest height and eases to a stop | `images`: folder of images for the cards (frames from the clip)<br>`count`: number of cards (8)<br>`turns`: how far it spins before stopping (1.5) |
| `checklist` (also `tasks`) | a dark glass "Claude task list" under your chin: each step spins, then turns into a green tick | `title`: card title (Claude is editing)<br>`text`: rows as 'step::meta\|step::meta' (Found your face::tracking\|Cut you out::mask\|Added the effect::render)<br>`ticks`: seconds from effect start when each step finishes, joined by \| (evenly spaced) |
| `comment-box` (also `comment`) | a dark comment sheet slides in above your head, your comment types itself and gets posted | `text`: the comment that types itself (CODES)<br>`handle`: name on the comment and the avatar letter (you)<br>`reply`: optional reply that appears under it (none)<br>`reply_handle`: name on the reply (creator)<br>`color`: Post button colour (blue)<br>`x`: card centre x as a fraction (0.5)<br>`y`: card centre as a fraction of the height (auto, above the head) |
| `confetti-slam` (also `confetti`) | a big word slams in above your head and a burst of confetti explodes out | `text`: the word (WOW)<br>`count`: number of confetti pieces (140)<br>`color`: word colour (white)<br>`font`: word font (black) |
| `countdown-flip` (also `countdown`) | a split-flap flip-clock card above your head counts down 3, 2, 1 | `from`: number to count down from (3)<br>`text`: final card after 1, e.g. GO (none)<br>`color`: final card colour (coral) |
| `cover-star` (also `cover`, `magazine`) | the frame becomes a magazine cover: big masthead behind your head, cover lines and a barcode | `text`: masthead title (EDITS)<br>`issue`: issue line under the masthead (ISSUE 01)<br>`lines`: three cover lines separated by \| (The new way to edit\|One line of text\|No timeline)<br>`color`: masthead colour (white)<br>`accent`: cover-line accent colour (red) |
| `crayon-write` (also `crayon`) | a crayon hand-writes a word behind your head, then underlines it with a swoosh | `text`: the word (WOW)<br>`color`: crayon colour (red) |
| `fire-word` (also `fire`) | a huge word slams in behind your head with a burning, flickering flame | `text`: the word (FIRE)<br>`color`: word colour (white)<br>`flame`: end (flame after the word) or behind (end)<br>`font`: word font (anton) |
| `glass-widgets` (also `glass`, `widgets`) | frosted glass widgets float around your head: a big word, a render bar and an edited-by pill | `text`: big word on the main tile (/effects)<br>`label`: small label above the big word (Claude)<br>`name`: adds a profile card with this name (none)<br>`handle`: handle under the name on the profile card (none)<br>`pill`: pill under your chin (Edited by Claude)<br>`status`: title of the progress card (Rendering) |
| `headline-wall` (also `headlines`) | news headline cards pile up behind your head, then an optional total pops in front | `text`: cards as headline::meta joined by \| (placeholder headlines)<br>`total`: big number that pops in at the end, e.g. 1.2M views (none)<br>`label`: small label above the total (none)<br>`font`: serif or sans headlines (serif)<br>`color`: total box colour (red) |
| `knockout-text` (also `knockout`) | a solid colour block slides in with a bold word and a second word cut out of it | `text`: two words split by \| : the bold word \| the cut-out word (WATCH\|THIS)<br>`color`: block colour (yellow)<br>`ink`: colour of the bold word (near-black)<br>`pos`: bottom (below the chin, default) or top (above the head) |
| `led-sign` (also `led`) | the room dims and a glowing LED dot-matrix sign types out your text behind your head | `text`: sign text, lines joined by \| (ON AIR)<br>`color`: lit dot colour (warm amber)<br>`push`: slow camera push-in (1.05)<br>`dim`: how dark the room gets, 0-1 (0.72) |
| `liquid-glass-graph` (also `graph`) | a liquid glass card under your chin with a line graph that climbs and a number counting up | `text`: label on the card (Growth)<br>`from`: number to count from (0)<br>`to`: number to count up to, e.g. 59% or 197K (none: graph only)<br>`pos`: below (under chin) or top (below)<br>`color`: line colour (green) |
| `locked-on` (also `lock-on`) | corner brackets snap onto your face and the camera follows you | `text`: small tag under the brackets (none by default)<br>`zoom`: camera zoom (1.3)<br>`color`: bracket colour (white) |
| `match-cut` (also `matchcut`) | pages flash behind you in rapid cuts while one word stays locked in a red box behind your head | `text`: the locked word (CLAUDE)<br>`cut`: seconds per page (0.12)<br>`images`: folder of images to use as the pages (generated typographic pages) |
| `messages` (also `imessage`, `notifications`) | phone message notifications pop in one after another and stack, clear of your face | `text`: messages, separated by \| (New message\|You have 2 new messages)<br>`title`: sender / app name on each banner (Messages)<br>`pos`: top or bottom (top)<br>`y`: top of the stack as a fraction of the height (auto)<br>`dark`: 1 for dark glass banners (0)<br>`gap`: seconds between banners (auto) |
| `orbit` | photo cards circle your head on a tilted ring: in front below your chin, behind your head at the top | `images`: folder of images for the cards (frames from the clip)<br>`count`: number of cards, 6-10 (8)<br>`speed`: turns per second (0.35)<br>`tilt`: ring tilt in degrees (8) |
| `phone-fan` (also `phones`) | five phones deal one by one into a fan behind your head, with an optional bold headline | `images`: folder of images for the screens (frames from the clip)<br>`text`: headline above the fan, lines joined by \| (none)<br>`color`: headline colour (white) |
| `profile-wall` (also `grid`) | an Instagram-style grid of your images pops in tile by tile on the wall behind you | `images`: folder of images for the tiles (frames from the clip)<br>`rows`: grid rows, 3 or 4 (4)<br>`count`: a number to count up to in a pill at the bottom, e.g. 120000 or 1.2M (no counter)<br>`label`: word after the number (views)<br>`dark`: 1 for a black page instead of white (0) |
| `red-collage` (also `collage`) | black-and-white poster look: a giant red word behind you and white lines slamming in | `text`: giant red word behind your head (BOLD)<br>`lines`: lines that slam in, joined by \| (ONE CLIP\|ONE CODE\|DONE)<br>`tag`: small red tag at the top (none)<br>`color`: word colour (red) |
| `reject-stamp` (also `stamp`) | a rubber stamp slams down on your chest with a camera shake | `text`: stamp text (APPROVED)<br>`color`: ink colour (red)<br>`angle`: tilt in degrees (8)<br>`y`: centre height as a fraction of the frame (on the chest) |
| `scribble` (also `doodle`, `doodles`) | hand-drawn marker doodles draw themselves around you: circle, arrow, sparkles, underline | `text`: handwritten label by the arrow (none)<br>`color`: marker colour (bright yellow)<br>`side`: arrow side: left or right (the side with more room) |
| `spotlight` (also `spot`) | the room goes dark and you stay lit, with an optional glowing word behind you | `text`: a glowing word behind your head (none by default)<br>`color`: glow colour (coral)<br>`strength`: how dark the room gets, 0-1 (0.8) |
| `swipe` (also `before-after`) | a before-and-after slider sweeps across you, revealing a new look | `grade`: the "after" look: vivid, mono, warm, cool, moody, film (vivid)<br>`before`: label for the left side (BEFORE)<br>`after`: label for the right side (AFTER) |
| `tap` (also `follow`) | a Follow button pops up, a cursor taps it and it flips to Following with a tick | `text`: button label (Follow)<br>`done`: label after the tap (Following)<br>`x`: button centre x as a fraction (face x)<br>`y`: button centre y as a fraction (chest)<br>`at`: seconds from the effect start when the tap lands (40% through)<br>`color`: button colour (blue) |
| `tier-list` (also `tiers`) | a tier board drops in and the hero item flies into S tier with a bounce | `item`: the hero chip that lands in S (Claude)<br>`others`: chips in A/B/C joined by \| (Tool A\|Tool B\|Tool C)<br>`title`: heading above the board (none) |
| `timeline` | dark red cinematic grade with an editing-app UI: timeline, glowing playhead, REC and timecode | `text`: title (Edited in Claude)<br>`sub`: small line under the title (none)<br>`tc`: starting timecode mm:ss:ff (00:00:00)<br>`strength`: how red the grade is, 0-1 (0.85)<br>`color`: playhead colour (red) |
| `todo` (also `checklist-card`, `to-do`) | a paper to-do list beside your head whose items tick off and strike through one by one | `title`: heading (TO DO)<br>`text`: items joined by \| (Write the hook\|Film it\|Edit with Claude)<br>`ticks`: VIDEO seconds when each item ticks, joined by \| (evenly spaced) |
