# Capture guide: sit-to-stand tests (5xSTS, 30-second chair stand)

The setup below is the standard setup for these tests. It is filmed from the side, turned a
little toward the person's front, so the knee, hip and trunk angles are visible and so are both
knees (to see a knee caving inward).

**Camera**
- Phone in landscape on a tripod, lens about 0.8 m above the floor. Portrait also works (it is
  rotated on ingest) but leaves less room for the chair and feet.
- Phone level: not tilted up or down, not rotated (the camera app's level or a bubble level on the
  tripod shows it). Use the main 1× lens; the 0.5× ultra-wide makes the person small in the frame
  and exaggerates perspective.
- About 3 m from the chair, at the person's side, then turned about 30° toward their front
  (start square to their side and walk the tripod a few steps toward their front). Both knees
  should be visible all the way through. Either side is fine; the report says which side was
  analysed. Turned toward their back is not checked yet; avoid it.
- Whole body, both feet, and the chair seat in frame for the entire test. Nothing between the camera
  and the hips/knees (no table, no therapist).
- 30 fps or 60 fps, 1080p. Lock exposure and focus if the app allows. Avoid "auto frame rate" or
  "auto low light" modes (they produce variable frame rate; ptvision resamples but timing is slightly worse).
- Good, even light. A plain background helps. Only one person in frame if possible.

**Chair and patient**
- Standard armless chair, seat height 43–45 cm, against a wall so it cannot slide.
- Arms crossed over the chest. Feet flat, about shoulder width, side by side (neither foot
  further back than the other). From the oblique view, one foot set back makes that shin lean
  forward more than the other, which can look like the knees coming together.

**Procedure (5xSTS)**
1. Start recording. If you want an independent timing check, hold a running stopwatch in view for a
   moment, then keep it in a corner of the frame.
2. Patient sits, still, for at least 2 s.
3. "Ready, go": stand fully and sit back down five times as fast as is safe. The timed interval ends
   at the fifth full stand (protocol `end_rule = "fifth_stand"`; use `fifth_sit` if your clinic times to
   the final sit).
4. Keep recording for 2 s after the last movement, then stop.

**Procedure (30-second chair stand)**
Same setup. On "go", stand and sit as many times as possible in 30 s. ptvision counts full stands whose
top is inside the 30 s window starting at the first seat-off (or at `--t0` if you give the start time).

**What ptvision refuses or flags**
- Frontal view, subject leaving the frame, fewer/more than the expected repetitions: report marked `fail`.
- Camera turned toward the person's back: `warn`; timings are still usable, joint angles are less
  reliable. Another person in frame, camera moving, low resolution, variable frame rate: `warn`.
- Knees not assessed (`knee_alignment_view`, `warn`): the phone was too square to the side or behind
  it, a knee or ankle was hidden, or the feet were too close together in the picture. The report
  then says "not assessed", never "no caving". Timing and angles are unaffected.

Run: `ptv analyze clip.mov --protocol sts_5x --age 71 --height-m 1.68 --sex f`
