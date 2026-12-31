# Per-hit mechanics

A coach's short list: stay stable, move into the ball, and meet it in a useful contact zone. `mechanics.py` reads those from the SAM 3D Body joints already stored in `shot.npz`, in a window around each detected contact frame. The numbers land on each hit in `shots.json` and in the shot table.

Joints are metres in the camera frame (x right, y down, z away). Speeds use the real frame rate when it is known; otherwise they are as played in the 30 fps clip, the same rule as paddle-hand speed.

Forward means toward the target: the way the chest faces, flipped if the ball leaves the other way after contact.

## Stability

**Feet set / feet moving.** Mean speed of the ankle, heel and toe joints over the last 150 ms before contact, in m/s. Under 0.35 m/s is `feet set`. This is about whether the player is still sliding or stepping at contact.

**Head still / head moving.** Nose speed through contact, and how far the head moves relative to the pelvis in a 100 ms window either side of contact. Under 4 cm and 0.45 m/s is `head still`.

**Knee flexion.** Interior angle at each knee (hip–knee–ankle), reported as flexion from straight: 0° is a locked leg. The average of the two knees is `knee_flexion_deg`. 15° or more is `knees bent`. A typical athletic bend is about 15–30°.

**COM inside the base.** Centre of mass is approximated as 60% pelvis (mid-hips) and 40% torso (mid-shoulders), then dropped onto the ground plane fitted from the heels and toes. The base of support is the convex hull of both feet. `com_base_margin_cm` is positive when the COM sits inside that hull.

## Moving into the ball

**COM forward speed.** Hip/COM velocity at contact, along the forward direction, in m/s. Above 0.25 m/s is `moving forward`, below −0.25 m/s is `falling back`, otherwise `flat`.

**Weight transfer.** Where the COM sits between the back foot and the front foot, from 0 (on the back foot) to 1 (on the front foot). `weight_shift` is the change over the last 150 ms. Labels: `weight on front foot`, `weight centered`, `weight on back foot`, plus `shifting forward` or `shifting back` when the share moves by more than 0.06.

## Contact zone

Contact is the centre of the paddle-hand joints at the contact frame (the same hand centre used for the paddle-hand path).

- **In front of the front hip**, centimetres along forward. 8 cm or more is `in front`, −5 cm or less is `behind`, otherwise `beside`.
- **Height** above the feet, and a band: `below knee`, `knee to waist`, `waist to shoulder`, `above shoulder`.
- **Lateral distance** from the torso, centimetres to the player's right.

## Confidence

One camera sees depth (toward or away from the lens) less well than left-right or up-down. Each metric carries `*_confidence`: `ok` or `low`. A metric is `low` when the axis it depends on lies mostly along camera depth.

- Side-on camera: moving forward, contact in front/behind, and weight transfer are usually `ok`. Lateral contact distance is usually `low`.
- Camera behind the baseline or facing the player: those forward-axis metrics are usually `low`. Lateral distance is usually `ok`.
- Height, knee angle, and whether the COM is inside the feet use more than one axis, so they stay `ok` unless the joints themselves are missing.

The content-pack caption quotes a mechanics label only when that metric is `ok`. The shot table still shows the label, and marks `low confidence` next to it.

From 0.15.0 each hit also stores `angles` (curves through the swing), `chain` (order of peak segment turn) and `footwork` (steps, ready, paddle-back against the bounce). The same honesty rule applies: a weak reading is left blank or marked low.

## Limits

- These are coaching cues from a single-camera 3D body, not lab force-plate numbers.
- Hits-first clips are re-encoded at 30 fps. If the source is slow motion and the real rate is unknown, speeds and the 150 ms window are as played.
- The COM is a joint average, not a true mass centre.
- Square stances make the front/back foot split less clear; the share is then read along forward over a nominal 30 cm base.
- A missed contact frame moves every window with it.
- No labelled mechanics set exists yet, so the thresholds above are starting coaching cut-offs, not measured accuracy.

```
python pipeline/mechanics.py <clip folder> [real frames per second]
python pipeline/test_mechanics.py
```
