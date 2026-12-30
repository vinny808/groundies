# Building a labelled test set

The hit rules were tuned on one slow-motion clip of professional doubles, then scored on that same clip. That cannot tell you whether a change helped. A small set of labels from your own footage can.

The labelling page runs in the browser. The video stays on the phone.

- On the live site: [https://vinny808.github.io/groundies/label.html](https://vinny808.github.io/groundies/label.html)
- On this repo, after GitHub Pages updates from `main`

## What to film

Record several short clips, not one long match. Aim for variety the current tests do not have:

1. **Normal speed.** Not slow motion. Phone default frame rate is fine (usually 30).
2. **Amateur play.** Recreational rallies, including messy contacts, dinks, and balls that go out.
3. **Different courts.** Outdoor and indoor, blue and green, side-on and from behind the baseline.
4. **Different ball colours.** Yellow, white, orange, and whatever you actually play with.
5. **A few still paddle-angle shots.** Hold the paddle still for the camera at a known face angle, for example open 30 degrees, flat, and closed 20 degrees. A cheap angle finder or a phone inclinometer against the face is enough. Keep the paddle large in the picture.

Keep the phone still. Landscape is what the GPU pipeline expects. Ten to thirty seconds per rally clip is plenty. Do not put videos of real people in this repo.

## How to mark a clip

1. Open the labelling page and choose the video.
2. Set **Frames a second** to the clip's real rate (30 unless you know otherwise).
3. Step with **−1** and **+1** until the ball meets the paddle. Tap **Mark hit**. Say which player, forehand or backhand, and the shot type if you know it.
4. If the tracker might fire on something that is not a hit (a bounce, a ball in flight, a logo), tap **Not a hit**.
5. On a still calibration pose, tap **Mark paddle angle** and enter the known face angle.
6. Tap **Download labels**. The file is JSON in the same shape as `pipeline/labels/pro_doubles_33s.json`, with extra fields for player, wing, shot, and `paddle_angles`.

Marks are also saved on the phone for that video, so you can close the page and come back.

## How to add labels to the repo

1. Name the file after the clip, for example `backyard_yellow_30s.json`.
2. Put it in `pipeline/labels/`.
3. Do not add the video. `.gitignore` already skips `*.mp4` and `*.mov`.
4. Commit the JSON only.

Old label files still work. Extra fields are ignored by the original hit scorer.

## How to score

Hit candidates against one track, as before:

```
python pipeline/eval_hits.py pipeline/labels/pro_doubles_33s.json path/to/ball.npz
```

Every labels file, plus paddle face-angle error where those labels exist:

```
python pipeline/eval_labels.py
```

For each labels file `pipeline/labels/<name>.json`, put the matching pipeline output in `pipeline/eval_runs/<name>/`:

| File | Used for |
| --- | --- |
| `ball.npz` | Hit candidates, same as `eval_hits.py` |
| `shots.json` | Confirmed hits, recall, precision, contact-frame error, and `face_deg` when the pipeline wrote it |
| `shots_from_picture.json` | Face angle at hits (`face_deg`) |
| `shot.npz` | Face angle at still calibration frames |

`eval_runs/` is local output. Do not commit it.

A change is only interesting if recall, precision, contact-frame error, or paddle-angle error improves on clips that were **not** used to tune the rules.
