"""Coach report for one swing: a score for each phase, a technique score, a coach's take and the three fixes that
would help most, each with a drill. Everything here is worked out by fixed rules from the numbers the analysis has
already measured (shots.json); nothing is invented, and a number the analysis marked unsure is not judged.

The thresholds are coaching rules of thumb, not validated against coaches: scores are for comparing one of your swings
with another, not a grade. An AI writer can later reword `take` and the fixes; the scores stay from these rules.
"""
VERSION = 1

PHASES = [("ready", "Ready position"), ("prep", "Preparation"), ("swing", "Forward swing"), ("contact", "Contact point"), ("finish", "Finish")]
SHOTS = {"serve": "Serve", "forehand": "Forehand", "backhand": "Backhand", "soft": "Soft shot", "volley": "Volley", "overhead": "Overhead"}
# checks that do not apply to a kind of shot (a dink is not swung low to high at speed; an overhead is not hit low)
SKIP = {"soft": {"speed_timing", "low_to_high", "weight_forward"}, "volley": {"low_to_high", "knee_contact"},
        "overhead": {"low_to_high", "knee_contact", "knee_ready"}, "serve": {"knee_ready"}}
PEAK_NEAR_MS = 400   # the hand's fastest moment is judged only when it is this close to contact
LEAST = 4            # checks that must be judged before a technique score is given
LOW, HIGH = 3.0, 9.5  # the range a phase score is spread over: no swing is a 0 or a 10 by these rules


def ramp(x, bad, good):
    """0 at `bad`, 1 at `good`, straight between (either order), None for a missing number."""
    if x is None or x != x:
        return None
    t = (float(x) - bad) / (good - bad) if good != bad else 1.0
    return max(0.0, min(1.0, t))


def band(x, lo0, lo1, hi1, hi0):
    """1 inside [lo1, hi1], falling to 0 at lo0 and hi0."""
    if x is None or x != x:
        return None
    x = float(x)
    if x < lo1:
        return ramp(x, lo0, lo1)
    if x > hi1:
        return ramp(x, hi0, hi1)
    return 1.0


def _at(e, curve, key):
    """A joint-angle curve read at one of the swing's moments (setup, backswing_top, contact, finish)."""
    a = e.get("angles") or {}
    fr, cv, f = a.get("frames") or [], (a.get("curves") or {}).get(curve) or [], a.get(key)
    if f is None or f not in fr:
        return None
    v = cv[fr.index(f)] if fr.index(f) < len(cv) else None
    return None if v is None else float(v)


def _sure(e, curve):
    return ((e.get("angles") or {}).get("confidence") or {}).get(curve) == "ok"


def _mean(*xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def checks(e):
    """Every rule that can be judged on this swing: dict(id, phase, weight, s in 0..1, value, unit, said). A rule
    is left out when its number is missing or the analysis marked it unsure."""
    out = []; confirmed = not e.get("unconfirmed")

    def add(cid, phase, weight, s, value, unit, said):
        if s is not None and value is not None:
            out.append(dict(id=cid, phase=phase, weight=weight, s=round(float(s), 3), value=round(float(value), 1), unit=unit, said=said))

    # READY: knees bent before the swing starts
    if _sure(e, "knee_left_deg") and _sure(e, "knee_right_deg"):
        k = _mean(_at(e, "knee_left_deg", "setup"), _at(e, "knee_right_deg", "setup"))
        add("knee_ready", "ready", 1.0, band(k, 5, 25, 70, 110), k, "deg", "knee bend as the swing starts")
    # PREPARATION: a compact backswing (the hand does not travel far or take long), elbow not locked straight
    if e.get("hand_speed_is_real") and (e.get("swing_time_s") or 0) >= 0.1:      # under 0.1 s is a swing whose start was not found, not a fast one
        add("backswing_time", "prep", 1.0, band(e["swing_time_s"], 0.1, 0.25, 0.7, 1.3), e["swing_time_s"], "s", "time from the paddle going back to contact")
    if _sure(e, "elbow_bend_deg"):
        el = _at(e, "elbow_bend_deg", "backswing_top")
        add("elbow_back", "prep", 0.8, band(el, 5, 30, 110, 150), el, "deg", "elbow bend at the top of the backswing")
    # FORWARD SWING: fastest at the ball, swinging low to high, legs still bent
    if confirmed and e.get("hand_speed_is_real") and e.get("peak_frames_before_contact") is not None:
        ms = 1000.0 * e["peak_frames_before_contact"] / float(e.get("mechanics_fps") or 30.0)
        if abs(ms) <= PEAK_NEAR_MS:                      # a peak further off than this belongs to running or another movement, not this swing
            add("speed_timing", "swing", 1.2, band(ms, -120, -40, 70, 200), ms, "ms", "the hand's fastest moment, before contact")
    if confirmed and e.get("swing_up_cm") is not None and e.get("hand_speed_is_real"):
        add("low_to_high", "swing", 0.8, ramp(e["swing_up_cm"], -25, 15), e["swing_up_cm"], "cm", "how far the hand rose through the swing")
    if e.get("knee_confidence") == "ok" and e.get("knee_flexion_deg") is not None:
        add("knee_contact", "swing", 1.0, band(e["knee_flexion_deg"], 5, 20, 80, 120), e["knee_flexion_deg"], "deg", "knee bend at contact")
    # CONTACT: out in front, head still, balanced over the feet
    if confirmed and e.get("contact_zone_confidence") == "ok" and e.get("contact_in_front_cm") is not None:
        add("contact_front", "contact", 1.5, band(e["contact_in_front_cm"], -10, 15, 65, 110), e["contact_in_front_cm"], "cm", "contact in front of the body")
    if e.get("head_confidence") == "ok" and e.get("head_displacement_cm") is not None:
        add("head_still", "contact", 1.0, ramp(e["head_displacement_cm"], 12, 3), e["head_displacement_cm"], "cm", "how far the head moved through contact")
    if e.get("base_confidence") == "ok" and e.get("com_base_margin_cm") is not None:
        add("balance", "contact", 1.2, ramp(e["com_base_margin_cm"], -12, 6), e["com_base_margin_cm"], "cm", "body weight inside the feet at contact")
    # FINISH: weight going forward, legs not locked out at the end
    if e.get("weight_confidence") == "ok" and e.get("weight_shift") is not None:
        add("weight_forward", "finish", 1.0, ramp(e["weight_shift"], 0.6, 1.1), e["weight_shift"], "x", "weight moving onto the front foot")
    if _sure(e, "knee_left_deg") and _sure(e, "knee_right_deg"):
        kf = _mean(_at(e, "knee_left_deg", "finish"), _at(e, "knee_right_deg", "finish"))
        add("knee_finish", "finish", 0.8, band(kf, 0, 12, 70, 110), kf, "deg", "knee bend at the finish")
    return out


# For each rule: what going well looks like, and the fix when it is not. {v} is the measured number.
TEXT = {
    "knee_ready": dict(good="a low, bent-knee base before the ball arrives", title="Get lower in your ready position",
                       benefit="A bent-knee base lets you move to the ball and push up through it.",
                       detail="Your knees were bent about {v} deg as the swing started. Aim for a clear athletic bend, roughly 25 to 70 deg, before the ball arrives.",
                       drill=("Split-step and sit", "Have a partner feed balls. Split-step as they hit, land with knees bent and weight on the balls of your feet, then play the ball.", "3 sets of 10", "Land low, then move.")),
    "backswing_time": dict(good="a compact backswing", title="Shorten the backswing",
                           benefit="A shorter take-back gives you more time and a more repeatable contact.",
                           detail="From the paddle going back to contact took about {v} s. On most shots 0.25 to 0.7 s is plenty: turn the shoulders and keep the paddle close.",
                           drill=("Wall-behind shadow swings", "Stand a paddle length in front of a wall or fence and shadow the swing without the paddle touching it.", "3 sets of 12", "Turn, don't reach back.")),
    "elbow_back": dict(good="a relaxed, bent arm on the take-back", title="Keep a relaxed bend in the arm as you take it back",
                       benefit="A bent, connected arm swings with the body instead of on its own.",
                       detail="Your elbow was bent about {v} deg at the top of the backswing. Very straight reaches the paddle away from you; very bent cramps the swing.",
                       drill=("Towel under the arm", "Hold a small towel between your upper arm and ribs and hit gentle drives without dropping it until after contact.", "3 sets of 8", "Arm and body go back together.")),
    "speed_timing": dict(good="paddle speed that peaks right at the ball", title="Accelerate through the ball",
                         benefit="Speed that peaks at contact gives pace and control for the same effort.",
                         detail="Your hand was fastest about {v} ms before contact, so it was slowing as it met the ball. Start smoothly and let the speed build to the ball.",
                         drill=("Slow-to-fast drives", "Hit drives at half pace saying 'slow' on the take-back and 'fast' at contact. Speed up only at the ball.", "4 sets of 8 balls", "Fastest at the ball, not before.")),
    "low_to_high": dict(good="a swing that climbs through the ball", title="Swing from low to high",
                        benefit="A rising swing lifts the ball over the net with shape instead of a flat push.",
                        detail="Your hand finished about {v} cm from where it started in height. Start the paddle below the ball and finish above it.",
                        drill=("Below-the-ball starts", "Drop-feed yourself. Before each swing touch the paddle tip towards the ground beside your back knee, then swing up through the ball.", "3 sets of 10", "Start under, finish over.")),
    "knee_contact": dict(good="legs that stay bent through the hit", title="Stay down through contact",
                         benefit="Bent legs keep the paddle path level and stop balls going into the net or sailing.",
                         detail="Your knees were bent about {v} deg at contact. Keep the bend you set up with until the ball has gone.",
                         drill=("Low-ball sit drill", "Have a partner feed low balls. Sink your hips as if sitting on a low chair before each swing and hold the height until after contact.", "4 sets of 8 balls", "Lower your hips, not your head.")),
    "contact_front": dict(good="contact out in front of your body", title="Meet the ball out in front",
                          benefit="Contact in front lets you see the ball and use your body weight.",
                          detail="You met the ball about {v} cm in front of your body. Roughly 15 to 65 cm in front is the strong zone: closer is jammed, further is a reach.",
                          drill=("Catch-point drill", "Without a paddle, have a partner toss balls and catch each one with your hitting hand out in front of your lead hip. Then hit from that same spot.", "3 sets of 10", "Meet it where you'd catch it.")),
    "head_still": dict(good="a quiet head through contact", title="Keep your head still through the hit",
                       benefit="A still head keeps your eyes on the ball and your balance centred.",
                       detail="Your head moved about {v} cm through contact. Keep your eyes on the contact point for a beat after the ball leaves.",
                       drill=("Eyes-on-contact", "Hit easy drives and keep looking at the contact point until you hear the ball bounce on the other side.", "3 sets of 10", "Watch the hit, not the result.")),
    "balance": dict(good="good balance over your feet at contact", title="Hit from a balanced base",
                    benefit="Balanced contact is repeatable and leaves you ready for the next ball.",
                    detail="At contact your body weight was about {v} cm from the edge of your base (negative is outside your feet). Get your feet set under you before you swing.",
                    drill=("Set-then-swing", "Have a partner feed to your forehand and backhand. Say 'set' out loud when both feet are planted, and only then swing.", "3 sets of 10", "Feet first, then the paddle.")),
    "weight_forward": dict(good="weight moving forward into the shot", title="Move your weight into the shot",
                           benefit="Weight going forward adds easy pace and carries you towards the kitchen.",
                           detail="Your weight shift read about {v} (1.0 or more is moving onto the front foot). Step or lean into the ball instead of falling back.",
                           drill=("Step-and-hit", "Drop-feed yourself. Step forward with the front foot as the ball drops and hit as that foot lands.", "3 sets of 10", "Finish on the front foot.")),
    "knee_finish": dict(good="a balanced, bent-knee finish", title="Finish balanced, knees soft",
                        benefit="A balanced finish gets you back to ready sooner for the next ball.",
                        detail="Your knees were bent about {v} deg at the finish. Hold a soft, balanced finish instead of standing straight up or collapsing.",
                        drill=("Hold-and-recover drives", "Hit a fed drive, freeze your finish in balance for one second, then shuffle back to ready with the paddle in front.", "3 sets of 10", "Balanced freeze, then quick reset.")),
}
CUE = {"ready": "Set a low, balanced base before the ball arrives.", "prep": "Turn your shoulders and keep the paddle close as you take it back.",
       "swing": "Let your legs and body start the swing, then the arm follows.", "contact": "Meet the ball out in front with a quiet head.",
       "finish": "Finish balanced and get back to ready."}


def _status(score):
    return "good" if score >= 7.5 else ("work" if score >= 5.5 else "fix")


def level(score):
    return "Advanced" if score >= 8.5 else ("Strong intermediate" if score >= 7.0 else ("Intermediate" if score >= 5.5 else "Developing"))


def report(e, shot=None):
    """The coach report for one hit event from shots.json. shot: the kind of shot the player said it was (a key of
    SHOTS), or None. Returns a plain dict that is safe to store as JSON."""
    shot = shot if shot in SHOTS else None
    cs = [c for c in checks(e) if c["id"] not in SKIP.get(shot, ())]
    phases = []
    for key, name in PHASES:
        mine = [c for c in cs if c["phase"] == key]
        if mine:
            m = sum(c["s"] * c["weight"] for c in mine) / sum(c["weight"] for c in mine)
            sc = round(LOW + (HIGH - LOW) * m, 1); worst = min(mine, key=lambda c: c["s"])
            cue = TEXT[worst["id"]]["title"] + "." if _status(sc) != "good" and worst["s"] < 0.85 else "Keep this: " + TEXT[max(mine, key=lambda c: c["s"])["id"]]["good"] + "."
            phases.append(dict(key=key, name=name, score=sc, status=_status(sc), cue=cue, checks=[c["id"] for c in mine]))
        else:
            phases.append(dict(key=key, name=name, score=None, status="unjudged", cue=CUE[key], checks=[]))
    judged = [p for p in phases if p["score"] is not None]
    score = round(sum(c["s"] * c["weight"] for c in cs) / sum(c["weight"] for c in cs) * (HIGH - LOW) + LOW, 1) if len(cs) >= LEAST else None
    weak = sorted([c for c in cs if c["s"] < 0.7], key=lambda c: -c["weight"] * (1 - c["s"]))[:3]
    fixes = []
    for k, c in enumerate(weak):
        t = TEXT[c["id"]]; name, how, sets, focus = t["drill"]
        fixes.append(dict(rank=k + 1, id=c["id"], phase=c["phase"], title=t["title"], benefit=t["benefit"], detail=t["detail"].format(v=_num(c["value"])),
                          drill=dict(name=name, how=how, sets=sets, focus=focus),
                          why="This is ranked " + ("first" if k == 0 else "here") + " because it is the furthest from its target of the things measured on this swing, weighted by how much it matters."))
    strong = [TEXT[c["id"]]["good"] for c in sorted(cs, key=lambda c: -c["s"]) if c["s"] >= 0.8][:2]
    label = SHOTS.get(shot) or ("Swing" if e.get("unconfirmed") else str(e.get("wing") or e.get("shot") or "Shot").capitalize())
    if score is None:
        take = "Not enough of this swing could be measured with confidence to score it. " + ("The ball was not seen at the paddle, so contact could not be judged. " if e.get("unconfirmed") else "") + "A clearer view of the whole body, from the side, helps."
    else:
        take = ("You show " + " and ".join(strong) + ". " if strong else "") + ("Your biggest gain will come from this: " + fixes[0]["title"][0].lower() + fixes[0]["title"][1:] + ". " + fixes[0]["benefit"] if fixes else "Nothing measured on this swing was far from its target: keep repeating it.")
    notes = ["Scores come from fixed rules applied to what one camera measured. Use them to compare your own swings, not as a grade."]
    if e.get("unconfirmed"):
        notes.append("The ball was not seen at the paddle on this swing, so the contact point and swing timing were not judged.")
    left = [n for k, n in PHASES if not any(c["phase"] == k for c in cs)]
    if left:
        notes.append("Not judged on this swing (too unsure to measure): " + ", ".join(left).lower() + ".")
    return dict(version=VERSION, source="rules", shot=shot, label=label, frame=e.get("frame"), t=e.get("t"), confirmed=not e.get("unconfirmed"),
                score=score, level=level(score) if score is not None else None, take=take.strip(), phases=phases, fixes=fixes,
                measured=[dict(id=c["id"], phase=c["phase"], said=c["said"], value=c["value"], unit=c["unit"], s=c["s"]) for c in cs], notes=notes)


def _num(v):
    return str(int(round(v))) if abs(v) >= 10 else (f"{v:.1f}".rstrip("0").rstrip(".") or "0")


def reports(shots, shot=None):
    """A report for every hit in a shots.json dict, in order. The first is the one to lead with: the first swing with
    a confirmed contact and a score, else the first with a score, else the first."""
    rs = [report(e, shot) for e in (shots.get("events") or []) if e.get("event") == "hit"]
    lead = next((k for k, r in enumerate(rs) if r["confirmed"] and r["score"] is not None), next((k for k, r in enumerate(rs) if r["score"] is not None), 0 if rs else None))
    return dict(version=VERSION, shot=shot if shot in SHOTS else None, lead=lead, score=rs[lead]["score"] if rs else None, swings=rs)
