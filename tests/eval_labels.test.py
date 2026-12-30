"""Scoring helpers: recall, precision, contact-frame error, paddle face error. No GPU, no OpenCV."""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import label_score as LS

labels = json.load(open(os.path.join(ROOT, "pipeline/labels/pro_doubles_33s.json")))
true = LS.hit_frames(labels)
assert true == [317, 500, 708, 860]

m = LS.match_hits(true, [318, 501, 710, 859, 64], tol=6)
assert m["matched"] == 4, m
assert m["recall"] == 1.0
assert m["precision"] == 0.8
assert m["contact_frame_error_mean"] == 1.25
assert 64 in m["false_alarms"]

m2 = LS.match_hits(true, [317, 500], tol=6)
assert m2["recall"] == 0.5
assert m2["missed"] == [708, 860]
assert m2["contact_frame_error_max"] == 0

# Old labels file has no paddle_angles; scoring reports zero labelled angles.
assert LS.paddle_from_labels(labels) == []
empty = LS.score_paddle(labels, [])
assert empty["labelled"] == 0 and empty["compared"] == 0

ext = dict(labels)
ext["paddle_angles"] = [
    {"frame": 40, "face_deg": 30, "open_closed": "open", "degrees": 30},
    {"frame": 80, "open_closed": "closed", "degrees": 15},
]
pad = LS.score_paddle(ext, [{"frame": 40, "face_deg": 27}, {"frame": 81, "face_deg": -10}])
assert pad["compared"] == 2
assert pad["mean_abs_error_deg"] == 4.0
assert pad["rows"][1]["labelled"] == -15

# shots.json confirmed hits
shots = {"events": [{"frame": 317, "event": "hit"}, {"frame": 64, "event": "bounce"}, {"frame": 500, "event": "hit"}]}
assert LS.hits_from_shots(shots) == [317, 500]

# eval_labels walks every labels file
import eval_labels
with tempfile.TemporaryDirectory() as d:
    labels_dir = os.path.join(d, "labels")
    runs = os.path.join(d, "runs")
    os.makedirs(labels_dir)
    os.makedirs(os.path.join(runs, "clip_a"))
    json.dump({"hits": [{"frame": 10}, {"frame": 40}], "tolerance_frames": 3,
               "paddle_angles": [{"frame": 12, "face_deg": 20}]},
              open(os.path.join(labels_dir, "clip_a.json"), "w"))
    json.dump({"hits": [{"frame": 5}], "tolerance_frames": 2},
              open(os.path.join(labels_dir, "clip_b.json"), "w"))
    json.dump({"events": [{"frame": 11, "event": "hit"}, {"frame": 90, "event": "hit"},
                          {"frame": 12, "event": "hit", "face_deg": 18}]},
              open(os.path.join(runs, "clip_a", "shots.json"), "w"))
    json.dump({"shots": [{"frame": 12, "face_deg": 18}]},
              open(os.path.join(runs, "clip_a", "shots_from_picture.json"), "w"))
    row_a = eval_labels.score_one(os.path.join(labels_dir, "clip_a.json"), os.path.join(runs, "clip_a"))
    assert row_a["confirmed_hits"]["recall"] == 0.5
    assert row_a["confirmed_hits"]["precision"] == round(1 / 3, 4)
    assert row_a["confirmed_hits"]["contact_frame_error_mean"] == 1.0
    assert row_a["paddle"]["mean_abs_error_deg"] == 2.0
    row_b = eval_labels.score_one(os.path.join(labels_dir, "clip_b.json"), os.path.join(runs, "clip_b"))
    assert "no pipeline output" in row_b["status"]
    summary = eval_labels.summarise([row_a, row_b])
    assert summary["files"] == 2 and summary["scored"] == 1
    assert summary["mean_recall"] == 0.5
    assert summary["mean_precision"] == round(1 / 3, 4)

print("eval_labels.test.py ok")
