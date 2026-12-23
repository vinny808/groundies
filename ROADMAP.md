# Groundies roadmap

_Last updated December 23, 2026 (Claude's notes added). Review and plan for making Groundies the best pickleball analyzer. Update the status of each item here as work lands._

Review of vinny808/groundies at main 2c41a7e (after PRs #7 to #10). Goal: make Groundies the best pickleball analyzer on the market.

## How it works today

**Phone page** (`index.html`, vinny808.github.io/groundies). The video stays on the device. MediaPipe Pose finds one body. For pickleball it reads 20 seconds by seeking, 30 samples a second, from a chosen start. A hand-prior search finds the paddle. `analysis.js` finds strokes from hand speed and guesses the shot name. Output: 3D figure, joint angles, coaching tips, and a vertical 1080x1920 teaching export. Golf is still on the same page.

**GPU page** (Modal, v0.3.0). A shared access code, a landscape clip upload, and up to 12 seconds selected. A CPU web function stores the file. A GPU function finds people with Mask R-CNN, keeps up to four players holding a racket, fits SAM 3D Body meshes, and outlines paddles with SAM 2. CPU code tracks a yellow ball, finds hits and bounces, fits a side-on service box, and estimates ball speed. Output: breakdown video and shot table. One job runs at a time.

**Hits-first** (`hits_first.py`) already tracks the ball over a whole video and runs 3D only around each hit, but the upload page doesn't use it yet.

## Test results

- All 4 Node tests pass.
- The browser app renders the golf and pickleball examples, 3D views, teaching overlays, and the 1080x1920 WebM export.
- The paddle-pose browser check FAILS. Shaft and face are 0 degrees on the side poses, but the mesh wrist is 7 to 8 cm off and the grip sits 14 to 15 cm off the hand.
- On synthetic clips, a yellow ball was found in 90/90 frames. White, red and green balls were found in 0/90. A side-on blue court fits; a behind-baseline view and a grey indoor court don't.
- The GPU pipeline and Modal were not run (no GPU, and those calls cost money). Opening `pipeline/page.html` locally shows `__VERSION__` placeholders, because only the Modal server fills them in.

## Competitors

| Product | What you get | Price / platform |
| --- | --- | --- |
| Groundies | 20 s mechanics, or a 12 s GPU clip with a shot table | Phone page free; GPU page behind a private access code |
| PB Vision (pb.vision) | Full-game shot stats, six skill ratings, AI Coach, highlights. Claims 95%+ shot detection with good framing. Its own help pages say in/out calls aren't reliable | First game free; $99.99/yr Starter. iPhone, Android, web |
| SwingVision (swing.vision) | Speed, depth, highlights, line calls on the right setup. Claims speed within 10% at 60 fps | Free tier; Plus $14.99 / Pro $24.99 / Max $39.99 monthly |
| PlaySight | Club-camera stats, heatmaps, PSR rating. No AI analysis of your own uploaded video | Price on request |
| Coach Pickle | Technique rating on drill clips, plus a chat coach | $49.99/yr |
| Coach Dink | Full-game coaching report, no shot counts or speeds | $39.99/yr |

Our edge: real 3D bodies and paddles, which no competitor shows.

## Top bugs and risks

1. The 3D paddle isn't seated in the hand, so teaching clips look wrong.
2. Ball tracking is yellow-only, and court fitting only handles one side-on service box.
3. The upload page still analyzes all frames of a 12-second window and rejects portrait video.
4. One shared access code unlocks jobs. Clips and results stay on the Volume, and job status can include a Python traceback.
5. Player identity is based on box overlap, so two similar-looking players can swap. Face angle on wide shots is still unreliable.
6. There are no pipeline tests and no labelled accuracy set. One smash was measured at 42 mph with no radar check.

## Notes from Claude (December 23, 2026)

Corrections and context for the review above. The review did not run the GPU pipeline, so these come from the runs that did.

- **Bug 1 is the phone page's paddle, not the GPU pipeline's.** The paddle that sits 14 to 15 cm off the hand is `paddle.js` on the phone page, which guesses the paddle from the hand. The GPU pipeline places the grip at the finger joints of the body mesh and fits the paddle to the real paddle's outline (SAM 2), so it has a different failure: the face angle, below.
- **"No competitor shows 3D" is too strong.** Kitra (playkitra.com/review) lists a 3D explorer. The narrower claim that holds up so far: a paddle face fitted to the real paddle's outline, read at the contact frame found from the ball.
- **Competitor prices need rechecking.** App Store listings seen on December 22 showed PB Vision selling minute packs ($9.99 to $99.99) and a $399 Premium tier, and SwingVision at Plus $14.99 and Max $39.99 a month with no Pro tier. Check before quoting the table.
- **Ball and court findings above are from synthetic clips.** On real footage: a yellow ball was tracked in 358 of 360 frames of a wide broadcast rally, and tennis-trained WASB and TrackNetV2 models agreed with it on every frame they fired (107 and 96 of 135). Those models are not colour-keyed, so they are the first thing to try for other ball colours. Untested on anything but yellow.
- **Face angle.** Believable on a close-up (9 degrees open on a low flat return, against 58 without the ball-direction rule). Not reliable on wide shots, where the paddle is about 40 pixels long and the reading swings 20 degrees or more around contact.
- **Everything measured so far is from a few slow-motion clips of professional doubles.** No normal-speed footage, no amateur footage, no other courts.
- **The phone page stays as the free, instant body-mechanics tool and the home for golf.** It should stop showing a paddle face angle, since it cannot measure one. Accuracy work goes into the GPU pipeline.
- **The live app reads its code from the Modal Volume, not from GitHub.** A change merged here does nothing to the running app until the `pipeline/` files are copied to `/data/code` on the `groundies-data` Volume. Worth automating.

Suggested order, differing from the list below in two places: trustworthy face angle moves up to second because it is the owner's stated top priority, and a labelled test set is added as real work because without it nobody can tell whether a change helped.

1. Hits-first on the upload page. **In progress**: see `pipeline/serve_app.py` (whole-video mode).
2. Trustworthy face angle, hidden when it is not: re-analyse a tight full-resolution crop around the hitter at contact.
3. A small labelled test set from the owner's own footage, including known paddle angles held still for the camera. **Started**: `label.html` marks hits and paddle angles on a phone; `eval_labels.py` scores every labels file.
4. Lock down the upload endpoint. **Started**: job status no longer carries a traceback; details stay in `error.txt` on the Volume.
5. Any ball colour, then any court angle.
6. Player identities through a rally.

## Roadmap: top 5 first

1. **Put hits-first on the upload page** (M). Whole videos at lower GPU cost. Needs steadier ball tracking and a real job queue.
2. **Track any ball colour, then fit any court angle** (M). Speed, landing spots and shot maps all depend on this.
3. **Seat the paddle in the hand and hide unreliable face angles** (M). This 3D paddle view is the feature competitors don't have.
4. **Lock down the upload endpoint** (S). Per-user codes or signed jobs, expiring clips, rate limits, and no tracebacks sent to the client.
5. **Keep player identities through a doubles rally** (M). Use appearance cues plus a tap to name each player.

Then: rally and error stats; a handoff to PickleClip (vinny808/pickleclip) that stamps hit times and speeds onto the slow-mo reels; share links; and last, a skill rating once there's a labelled accuracy set to back it.
