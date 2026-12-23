# Groundies roadmap

_Last updated December 23, 2026 (Claude's notes added; competitor section rechecked and rewritten with sources). Review and plan for making Groundies the best pickleball analyzer. Update the status of each item here as work lands._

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

_Checked December 23, 2026 on official sites and US App Store listings. Prices are US dollars. "Unknown" means no public price was found._

| Product | Price | What it analyses | Camera / platform |
| --- | --- | --- | --- |
| Groundies | Phone page free; GPU page behind a private access code | Phone page: 20 s body mechanics. GPU page: per-hit 3D body and paddle, shot table, ball speed | Phone page runs in the browser. GPU page takes uploaded clips |
| PB Vision (pb.vision) | First game (up to 25 min) free. Starter $19.99/mo or $99.99/yr (100 min/mo or 1,200 min/yr). Premium $49.99/mo; $396/yr on the web, $399/yr on the App Store (400 min/mo or 4,800 min/yr, 4K 60 fps uploads, API). Minute packs $9.99 (60), $39.99 (300), $99.99 (1,200). AI coaching credits $9.99 (200), $39.99 (1,000) | Full-game shot-by-shot stats, six skill ratings, AI Coach, highlights, 3D shot chart of ball trajectories. Its scoring help says line calls are used "with less confidence" | Full game on a phone, whole court in frame, landscape, at least 5 ft high, stationary, 30 min or less. iPhone, Android, web |
| SwingVision (swing.vision) | App Store: Plus $14.99/mo or $95.99/yr; Pro $24.99/mo or $179.99/yr; Max $39.99/mo or $299.99/yr. Website shows only Free (8 recording h/mo), Pro (30 h) and Max (60 h). Holiday sale to Dec 31: Pro 12 mo for $119.99 with a free Swing Stick, renewing at $179.99 | Shot speed, depth and heatmaps, shot-by-shot review, scoring and match stats, estimated rating, full-court line calls, trimmed highlights. Strategy insights and 4K on Max | iPhone/iPad records in the app (Swing Stick recommended, or Ground Mode with the phone propped up); Android imports filmed video |
| Kitra (playkitra.com) | Unknown. Early-access waitlist; top 100 by referrals get a free match breakdown | One player's problem shot across a match: dead-time cutups, filtered reels, ball track and stats, best-practices audit, "Pro Ghost" reference overlay, and a "Holodeck 3D Explorer" (level 5). Its own notes say the 3D player figures are illustrations and heights are single-camera estimates (about ±10 in) | Any phone behind the baseline |
| PlaySight | Price on request (clubs) | Club-camera match stats, stroke/serve/return/third-shot accuracy, heatmaps, AI coaching insights, PSR rating (beta), highlights, streaming. No AI analysis of your own uploaded video | Fixed AI cameras per court, or portable event systems |
| Coach Pickle | App Store lists Monthly Dink $4.99, Monthly Drive $8.99, Monthly Lob $12.99, Drive Plan $49.99, plus Basic $4.99 and Pro $9.99 (period not shown). 7-day trial | AI video review of drills and matches with technique ratings, fixes and drills; chat coach; practice plans. Since Dec 2 it grades every shot in filmed pickleball | Phone on a fence or similar. iPhone, iPad, Android, web |
| Coach Dink | Pro $4.99/week or $39.99/yr (yearly offer $24.99); yearly starts with a free trial | Coaching report on one game: overall score, shot selection, ready position, patience, serve/return depth, drills. Says itself it does not count every shot | Phone in a court corner about 5 ft up, all four corners in frame, up to 20 min. iPhone only |
| Dinklix | Monthly $14.99; yearly membership listed at $49.99 in the App Store purchase list, but $69.99 in the listing text | Pose skeleton drawn on your clip, written form feedback, and a "3D shot" that turns one shot into a 3D body you can spin, with AR. Says it does not read paddle face angle | One shot filmed from the side, about 10 s. iPhone |
| PickleVision: Pickleball Coach (OmnivexLabs) | App Store lists Pro $4.99/week, Pro Annual $49.99 (offer $29.99), Plus $9.99 and $99.99, Max $19.99 and $199.99 (Plus/Max periods not shown) | Uploaded clips scored on technique, positioning and decisions, with drills; AI coach; mentions AI body tracking | Uploaded match, drill or practice clip. iPhone, iPad |
| PickleVision AI Pickleball (speed radar) | $2.99 one-time, no subscription | On-device real-time ball speed, trajectory trails, player tracking with overlays burned into the recording | Live camera view. iPhone |

Sources: [PB Vision pricing](https://pb.vision/subscribe), [PB Vision plans and minute packs](https://help.pb.vision/articles/9743996-subscriptions-minutes-and-ai-coaching-credits), [PB Vision App Store](https://apps.apple.com/us/app/pb-vision/id6467020610), [PB Vision framing guide](https://help.pb.vision/articles/1108176-framing-and-court-alignment-guidelines), [PB Vision scoring help](https://help.pb.vision/articles/9614176-how-does-the-scoring-algorithm-work-and-what-should-i), [PB Vision terminology (3D shot chart)](https://help.pb.vision/articles/5987232-ultimate-terminology-and-definitions-guide), [SwingVision pricing](https://swing.vision/subscribe), [SwingVision App Store](https://apps.apple.com/us/app/swingvision-tennis-pickleball/id989461317), [Kitra](https://playkitra.com/), [Kitra review console](https://playkitra.com/review), [Kitra 3D preview and measurement notes](https://playkitra.com/preview), [PlaySight pickleball](https://playsight.com/our-sports/pickleball/), [Coach Pickle App Store](https://apps.apple.com/us/app/coach-pickle/id6761891829), [Coach Pickle site](https://coachpickle.ai/), [Coach Dink App Store](https://apps.apple.com/us/app/coach-dink-pickleball-ai/id6815895984), [Dinklix App Store](https://apps.apple.com/us/app/dinklix-pickleball-form/id6794711478), [PickleVision Coach App Store](https://apps.apple.com/us/app/picklevision-pickleball-coach/id6806878155), [PickleVision AI speed radar App Store](https://apps.apple.com/us/app/picklevision-ai-pickleball/id6786178393).

Changes from the earlier table: PB Vision Starter $99.99/yr was right, and the $399 Premium and minute packs are confirmed (Premium is $396/yr on the web). SwingVision still sells a Pro tier on the App Store ($24.99/mo, $179.99/yr), so the earlier Plus / Pro / Max list was right; its website now presents Free, Pro and Max.

### Where Groundies can win

Most competitors measure the ball and the game: shot counts, speed, placement, line calls, ratings and highlights (PB Vision, SwingVision, PlaySight). The coaching apps (Coach Pickle, Coach Dink, PickleVision Coach) return written feedback and ratings. 3D is no longer unique. Kitra has a 3D explorer, but says its 3D player figures are illustrations. Dinklix turns a single shot into a 3D body, but says it does not read the paddle face. PB Vision's 3D is a chart of ball trajectories.

The gap still open is the paddle at contact. Groundies' edge is a per-hit 3D body plus a paddle face fitted to the real paddle's outline, read at the contact frame found from the ball. That only counts if the face angle is trustworthy, and on wide shots it currently swings 20 degrees or more (see Claude's notes). So the win depends on the face-angle work and on a labelled test set that proves the angle is right.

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
- **Competitor prices need rechecking.** _(Rechecked December 23, 2026; see Competitors above.)_ App Store listings seen on December 22 showed PB Vision selling minute packs ($9.99 to $99.99) and a $399 Premium tier, and SwingVision at Plus $14.99 and Max $39.99 a month with no Pro tier. Check before quoting the table.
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


## Notes from Claude (December 28, 2026): version 0.7.1

Measured on the staging copy with the 33-second slow-motion game (7 likely hits, 4 real):

| | 0.6.0 | 0.7.1 |
|---|---|---|
| Finding hits (CPU) | about 5 min | 4.6 min |
| 3D body and paddle (GPU) | about 10 min, one GPU | 2.5 min, six GPUs |
| Shots, ball speed, drawing (CPU) | about 2.5 to 6 min | 2.2 min |
| Upload to finished reel | 21 min | 9.4 min |

- **Face angle is now honest, and on this footage that means blank.** An independent review drew the fitted paddle over
  the picture at each of the four hits: none sat on the paddle (hand, shorts, ball, or hidden behind the body), and one
  was read four frames late. All four now say "face angle not clear on this shot" with the reason. No real clip has
  yet produced a face angle that was confirmed by eye. Numbers shown before 0.7.0 on wide shots should not be trusted.
- **What a trustworthy face angle needs next**, in order: (1) a paddle outline that is the paddle at contact: a second,
  zoomed pass at full resolution around the hand, and a paddle-specific detector instead of "tennis racket";
  (2) a better "up" than one player's feet (use the court lines); (3) footage of a paddle held at known angles to
  check against. Until then the gates stay strict.
- **Next for speed:** finding hits is now half the wait and runs on one CPU core.
- Not run for real: a worker GPU that fails mid-job, a job deleted mid-run, two jobs at once. These are covered by
  stand-in tests only (`test_fanout.py`).
