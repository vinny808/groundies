"""Checks for sharing a whole-video job's hits between GPUs (serve_app._share_out, serve_app._window).
Run: python3 -m unittest test_fanout -v
Modal itself is not involved: the other GPUs are stand-in functions that answer, fail, hang or report the job gone.
What this cannot check is Modal's own behaviour (Volume commits between containers, the 150-second redirect)."""
import json, os, sys, tempfile, threading, time, unittest
from unittest import mock

with mock.patch.dict(sys.modules, {"modal": mock.MagicMock()}):
    import serve_app as SA


def run(todo, remote, local=None, stopped=lambda: False, extra=5, patience=240.0):
    reports = []
    local = local or (lambda k: 1.0)
    done, gone = SA._share_out(todo, local, remote, stopped, extra, lambda c, s, g: reports.append((c, s, g)), patience=patience, poll=0.01)
    return done, gone, reports


class ShareOut(unittest.TestCase):
    def test_every_hit_once_when_all_answer(self):
        seen = []; lk = threading.Lock()
        def remote(k):
            with lk: seen.append(("far", k))
            time.sleep(0.01); return {"state": "ok" if k % 2 else "skip", "seconds": 2.0}
        def local(k):
            with lk: seen.append(("here", k))
            time.sleep(0.01); return 1.0
        done, gone, reports = run(range(12), remote, local)
        self.assertEqual(sorted(done), list(range(12))); self.assertFalse(gone)
        self.assertEqual(sorted(k for _, k in seen), list(range(12)))            # nothing analysed twice
        self.assertEqual([c for c, _, _ in reports], list(range(1, 13)))         # progress counts up by one
        self.assertAlmostEqual(reports[-1][1], sum(done.values()))
        self.assertGreater(reports[-1][2], 1)

    def test_no_helper_for_a_single_hit(self):
        calls = []
        done, _, reports = run([7], lambda k: calls.append(k) or {"state": "ok"})
        self.assertEqual((calls, sorted(done), reports[-1][2]), ([], [7], 1))

    def test_helpers_that_never_answer_properly_cost_nothing_but_their_first_try(self):
        for bad in (lambda k: None, lambda k: {"state": "error"}, lambda k: {"state": "late"}, lambda k: 1 / 0):
            tried = []
            def remote(k, bad=bad):
                tried.append(k); return bad(k)
            here = []
            done, gone, reports = run(range(8), remote, lambda k: here.append(k) or 1.0)
            self.assertEqual(sorted(here), list(range(8))); self.assertEqual(sorted(done), list(range(8)))
            self.assertLessEqual(len(tried), 5); self.assertFalse(gone)
            self.assertEqual(reports[-1][2], 1)                                  # never claims GPUs that delivered nothing

    def test_a_gpu_that_never_starts_does_not_hold_the_job_up(self):
        hang = threading.Event(); here = []
        def remote(k):
            hang.wait(5); return {"state": "ok", "seconds": 9.0}
        t0 = time.time()
        done, gone, reports = run(range(4), remote, lambda k: here.append(k) or 1.0, extra=2, patience=0.05)
        took = time.time() - t0; n = len(reports)
        self.assertEqual(sorted(done), [0, 1, 2, 3]); self.assertEqual(sorted(here), [0, 1, 2, 3]); self.assertLess(took, 2)
        hang.set(); time.sleep(0.1)
        self.assertEqual(len(reports), n)                                        # the late answers change nothing

    def test_patience_is_respected(self):
        """A helper that is merely slow is waited for, not duplicated."""
        here = []
        def remote(k):
            time.sleep(0.3); return {"state": "ok", "seconds": 5.0}
        done, _, _ = run(range(3), remote, lambda k: here.append(k) or 1.0, extra=2, patience=30)
        self.assertEqual(len(here), 1); self.assertEqual(sorted(done), [0, 1, 2])

    def test_hit_done_by_both_is_counted_once(self):
        go = threading.Event()
        def remote(k):
            go.wait(5); return {"state": "ok", "seconds": 7.0}
        def local(k):
            if k == 1: go.set(); time.sleep(0.05)                                # the helper's answer lands while we redo its hit
            return 1.0
        done, _, reports = run([0, 1], remote, local, extra=1, patience=0.0)
        self.assertEqual(sorted(done), [0, 1]); self.assertEqual(len(reports), 2)

    def test_job_reported_gone_stops_everything(self):
        here = []
        def local(k):
            here.append(k); time.sleep(0.05); return 1.0
        done, gone, _ = run(range(10), lambda k: {"state": "gone"}, local)
        self.assertTrue(gone); self.assertLessEqual(len(here), 1)

    def test_stop_ends_it(self):
        flag = []; here = []
        def local(k):
            here.append(k); flag.append(1); return 1.0
        done, gone, _ = run(range(10), lambda k: None, local, stopped=lambda: bool(flag))
        self.assertEqual(len(here), 1); self.assertFalse(gone)

    def test_local_fault_closes_the_books(self):
        reports = []
        def local(k): raise ValueError("boom")
        with self.assertRaises(ValueError):
            SA._share_out([0, 1, 2], local, lambda k: (time.sleep(0.05), {"state": "ok"})[1], lambda: False, 2, lambda *a: reports.append(a), poll=0.01)
        n = len(reports); time.sleep(0.15)
        self.assertEqual(len(reports), n)


class JoinStudies(unittest.TestCase):
    """The hits' 3D studies joined into one video; anything wrong and the page is told there is no study."""
    def setUp(self):
        import tempfile
        self.d = tempfile.mkdtemp(prefix="join_test_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.d, ignore_errors=True)

    def clip(self, name, seconds):
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=size=160x120:rate=30:duration={seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "20", "-g", "6", "-movflags", "+faststart", f"{self.d}/{name}"], check=True)
        return f"{self.d}/{name}"

    def frames(self, path):
        import cv2
        cap = cv2.VideoCapture(path); n = 0
        while cap.read()[0]:
            n += 1
        return n

    def test_joined_in_order_and_whole(self):
        a, b = self.clip("a.mp4", 1), self.clip("it's b.mp4", 2)
        self.assertTrue(SA._join_studies(self.d, [a, f"{self.d}/missing.mp4", b])); self.assertEqual(self.frames(f"{self.d}/study.mp4"), 90)
        self.assertFalse(os.path.exists(f"{self.d}/study_all.mp4"))

    def test_none_made_means_no_study(self):
        open(f"{self.d}/study.mp4", "w").write("left over from before")
        self.assertFalse(SA._join_studies(self.d, [f"{self.d}/missing.mp4"])); self.assertFalse(os.path.exists(f"{self.d}/study.mp4"))

    def test_a_part_that_does_not_play_is_left_out(self):
        a = self.clip("a.mp4", 1); open(f"{self.d}/bad.mp4", "wb").write(b"not a video" * 200)
        self.assertTrue(SA._join_studies(self.d, [f"{self.d}/bad.mp4", a])); self.assertEqual(self.frames(f"{self.d}/study.mp4"), 30)
        os.remove(a); self.assertFalse(SA._join_studies(self.d, [f"{self.d}/bad.mp4"])); self.assertFalse(os.path.exists(f"{self.d}/study.mp4"))


class Window(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.jobs = mock.patch.object(SA, "JOBS", self.tmp.name); self.jobs.start()
        self.d = f"{self.tmp.name}/job"; os.makedirs(f"{self.d}/w00/out")
        json.dump(dict(windows=[dict(dir="w00", focus=[22, 1.0, 2.0])]), open(f"{self.d}/plan.json", "w"))

    def tearDown(self):
        self.jobs.stop(); self.tmp.cleanup()

    def core(self, err=None):
        def run_core(wd, players, focus=None):
            if err: raise err
            open(f"{wd}/out/shot.npz", "w").write("x")
        return mock.Mock(run_core=run_core)

    def test_the_tapped_player_is_passed_on_only_when_there_is_one(self):
        seen = {}

        class Core:
            def run_core(self, wd, n, focus=None, **more):
                seen.update(more); os.makedirs(f"{wd}/out", exist_ok=True); open(f"{wd}/out/shot.npz", "w").write("x")
        SA._window("job", 0, Core()); self.assertEqual(seen, {})
        os.remove(f"{self.d}/w00/shot.npz")
        json.dump(dict(who=[0.25, 0.6, 3.0]), open(f"{self.d}/params.json", "w")); open(f"{self.d}/who.png", "w").write("x")
        SA._window("job", 0, Core())
        self.assertEqual(seen["pick"], dict(img=f"{self.d}/who.png", x=0.25, y=0.6))

    def test_result_is_moved_into_place(self):
        SA._window("job", 0, self.core()); self.assertTrue(os.path.exists(f"{self.d}/w00/shot.npz"))

    def test_no_player_means_not_a_hit_on_any_gpu(self):
        for strict in (False, True):
            SA._window("job", 0, self.core(RuntimeError("no player near the ball")), strict=strict)
            self.assertTrue(os.path.exists(f"{self.d}/w00/skip.txt")); os.remove(f"{self.d}/w00/skip.txt")

    def test_a_fault_on_an_extra_gpu_is_not_recorded_as_not_a_hit(self):
        with self.assertRaises(MemoryError):
            SA._window("job", 0, self.core(MemoryError("CUDA out of memory")), strict=True)
        self.assertFalse(os.path.exists(f"{self.d}/w00/skip.txt"))

    def test_scouting_skips_the_paddle_outlines_and_clips_do_not(self):
        seen = []

        class Core:
            def run_core(self, wd, n, focus=None, **more):
                seen.append((n, more)); os.makedirs(f"{wd}/out", exist_ok=True); open(f"{wd}/out/shot.npz", "w").write("x")
                return dict(frames=60, total_secs=41.5)
        SA._window("job", 0, Core()); self.assertEqual(seen[-1], (1, {}))
        self.assertEqual(json.load(open(f"{self.d}/w00/timing.json"))["frames"], 60)
        for everyone, want in ((False, (1, dict(scout=True))), (True, (4, dict(scout=True, anyone=True)))):
            os.remove(f"{self.d}/w00/shot.npz")
            json.dump(dict(scout=True, everyone=everyone, windows=[dict(dir="w00", focus=None)]), open(f"{self.d}/plan.json", "w"))
            SA._window("job", 0, Core()); self.assertEqual(seen[-1], want)

    def test_a_timing_note_that_cannot_be_written_does_not_cost_the_clip(self):
        class Core:
            def run_core(self, wd, n, focus=None, **more):
                os.makedirs(f"{wd}/out", exist_ok=True); open(f"{wd}/out/shot.npz", "w").write("x"); return dict(frames=60)
        for strict in (False, True):
            with mock.patch("json.dump", side_effect=TypeError("not JSON")):
                SA._window("job", 0, Core(), strict=strict)
            self.assertTrue(os.path.exists(f"{self.d}/w00/shot.npz")); self.assertFalse(os.path.exists(f"{self.d}/w00/skip.txt"))
            os.remove(f"{self.d}/w00/shot.npz")

    def test_a_fault_on_the_first_gpu_is_skipped_and_logged(self):
        SA._window("job", 0, self.core(MemoryError("CUDA out of memory")))
        self.assertTrue(os.path.exists(f"{self.d}/w00/skip.txt")); self.assertIn("CUDA out of memory", open(f"{self.d}/error.txt").read())


class HowManyGpus(unittest.TestCase):
    """An extra GPU costs its start and its idle end whatever it does: add one per FRAMES_PER_GPU frames of work."""
    def test_counts_frames_of_work_not_clips(self):
        scout = [dict(f0=a, f1=a + 119, step=2) for a in range(0, 1320, 120)]            # 43 s followed: 11 pieces of 60 frames
        self.assertEqual(SA._extra_gpus(scout, range(11)), 2)                              # 660 frames: three GPUs in all
        clips = [dict(f0=0, f1=100)] * 8                                                   # eight swings' clips, 808 frames
        self.assertEqual(SA._extra_gpus(clips, range(8)), 2)
        self.assertEqual(SA._extra_gpus(clips, [0, 1]), 0)                                 # 202 frames: not worth a second GPU
        self.assertEqual(SA._extra_gpus([dict(f0=0, f1=59)] * 4, range(4)), 0)             # four short clips
        self.assertEqual(SA._extra_gpus([dict(f0=0, f1=199)] * 3, range(3)), 1)            # three long ones

    def test_never_more_than_the_limit_or_one_per_clip(self):
        self.assertEqual(SA._extra_gpus([dict(f0=0, f1=119, step=2)] * 45, range(45)), SA.EXTRA_GPUS)
        self.assertEqual(SA._extra_gpus([dict(f0=0, f1=2999)] * 2, range(2)), 1)
        self.assertEqual(SA._extra_gpus([dict(f0=0, f1=2999)], [0]), 0)
        self.assertEqual(SA._extra_gpus([], []), 0)

    def test_only_what_is_left_to_do_counts(self):
        clips = [dict(f0=0, f1=199)] * 6
        self.assertEqual(SA._extra_gpus(clips, range(6)), 3); self.assertEqual(SA._extra_gpus(clips, [4, 5]), 1); self.assertEqual(SA._extra_gpus(clips, [5]), 0)

    def test_a_plan_without_lengths_still_gets_a_number(self):
        self.assertEqual(SA._extra_gpus([dict(dir="w00")] * 7, range(7)), 2)               # 90 frames each assumed


class BetweenRounds(unittest.TestCase):
    """A followed player: the hand-over from the scouting round to the swings' clips (serve_app helpers; Modal's
    Volume is a stand-in whose reload is what makes the other GPUs' files appear)."""
    def setUp(self):
        self.d = tempfile.mkdtemp(); self.p = dict(scout=True, windows=[dict(dir=f"s{k:02d}") for k in range(4)])
        for w in self.p["windows"]:
            os.makedirs(f"{self.d}/{w['dir']}")
        open(f"{self.d}/s00/shot.npz", "w").write("x")                     # done on this GPU

    def volume(self, appear, refuse=0):
        calls = dict(commit=0, reload=0, order=[])
        def commit():
            calls["commit"] += 1; calls["order"].append("commit")
        def reload():
            calls["reload"] += 1; calls["order"].append("reload")
            if calls["reload"] <= refuse:
                raise RuntimeError("there are open files")
            for name in appear:
                open(f"{self.d}/{name}", "w").write("x")
        return mock.patch.object(SA, "data", mock.Mock(commit=commit, reload=reload)), calls

    def test_other_gpus_results_are_taken_in_saving_first(self):
        vol, calls = self.volume(["s01/shot.npz", "s02/skip.txt", "s03/shot.npz"])
        with vol:
            self.assertEqual(SA._take_in_others(self.p, self.d, wait=0), [])
        self.assertEqual(calls["order"], ["commit", "reload"])

    def test_a_refused_reload_is_tried_again(self):
        vol, calls = self.volume(["s01/shot.npz", "s02/skip.txt", "s03/shot.npz"], refuse=2)
        with vol:
            self.assertEqual(SA._take_in_others(self.p, self.d, wait=0), [])
        self.assertEqual(calls["reload"], 3); self.assertIn("open files", open(f"{self.d}/error.txt").read())

    def test_pieces_that_never_arrive_are_handed_back_to_be_done_here(self):
        vol, calls = self.volume(["s01/shot.npz"])
        with vol:
            self.assertEqual(SA._take_in_others(self.p, self.d, tries=3, wait=0), [2, 3])
        self.assertEqual(calls["reload"], 3)

    def test_the_locks_are_free_again_afterwards(self):
        vol, _ = self.volume([], refuse=9)
        with vol:
            SA._take_in_others(self.p, self.d, tries=2, wait=0)
        self.assertTrue(SA._GPU.acquire(blocking=False)); SA._GPU.release()
        self.assertTrue(SA._LOCK.acquire(blocking=False)); SA._LOCK.release()

    def test_the_bar_never_runs_backwards_between_the_rounds(self):
        seen = [SA._hits_progress(dict(scout=True), 0, c, 11, 1)[1] for c in range(12)]
        seen += [SA._hits_progress(dict(scouted=True), 0, c, 6, 1)[1] for c in range(7)]
        self.assertEqual(seen, sorted(seen)); self.assertEqual((seen[0], seen[11], seen[12], seen[-1]), (25, 45, 45, 75))
        self.assertEqual(SA._hits_progress(dict(scout=True), 2, 3, 11, 4)[0], "Following your player: 5 of 11 pieces of the video on 4 GPUs")
        self.assertEqual(SA._hits_progress(dict(scouted=True), 0, 1, 6, 1)[0], "Analysed 1 of 6 clips of your player's swings")
        self.assertEqual(SA._hits_progress(dict(), 0, 1, 6, 1), ("Analysed 1 of 6 possible hits", 33))


class Tapped(unittest.TestCase):
    def test_the_tapped_frame(self):
        self.assertEqual(SA._who_frame(0.0, 900), 0); self.assertEqual(SA._who_frame(2.5, 900), 75)
        self.assertEqual(SA._who_frame(-3, 900), 0)
        self.assertEqual(SA._who_frame(29.97, 900), 899)               # the very end
        self.assertEqual(SA._who_frame(30.3, 900), 899)                # a frame or two past it: the last frame

    def test_a_tap_from_outside_the_stretch_is_refused(self):
        self.assertIsNone(SA._who_frame(31.0, 900)); self.assertIsNone(SA._who_frame(120.0, 900))


class Counts(unittest.TestCase):
    def test_hits_are_counted_from_the_table_not_from_clips(self):
        d = tempfile.mkdtemp(); p = dict(windows=[dict(hits=[10, 60, 110]), dict(hits=[300])])
        json.dump(dict(events=[dict(event="hit"), dict(event="hit"), dict(event="bounce"), dict(event="hit")]), open(f"{d}/shots.json", "w"))
        self.assertEqual(SA._result_counts(d, p), dict(hits=3, candidates=4))           # three hits, though only two clips

    def test_a_followed_player_gets_the_swing_counts(self):
        d = tempfile.mkdtemp(); p = dict(scouted=True, windows=[dict(hits=[10, 60]), dict(hits=[300])])
        json.dump(dict(events=[dict(event="hit")], swings=[dict(hit=True), dict(hit=False, why="ball not seen at the paddle"), dict(hit=False)],
                       followed=dict(pieces=11, with_player=10, missed={"no player: the player you chose is not in this stretch": 1})), open(f"{d}/shots.json", "w"))
        c = SA._result_counts(d, p)
        self.assertEqual((c["hits"], c["candidates"], c["swings"], c["swing_hits"], c["followed_pieces"], c["pieces"]), (1, 3, 3, 1, 10, 11))

    def test_nothing_to_read_is_nothing_found(self):
        self.assertEqual(SA._result_counts(tempfile.mkdtemp(), dict(windows=[])), dict(hits=0, candidates=0))


if __name__ == "__main__":
    unittest.main()
