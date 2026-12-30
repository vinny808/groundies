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
        json.dump(dict(who=[0.25, 0.6, 3.0]), open(f"{self.d}/params.json", "w")); open(f"{self.d}/who.jpg", "w").write("x")
        SA._window("job", 0, Core())
        self.assertEqual(seen["pick"], dict(img=f"{self.d}/who.jpg", x=0.25, y=0.6))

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

    def test_a_fault_on_the_first_gpu_is_skipped_and_logged(self):
        SA._window("job", 0, self.core(MemoryError("CUDA out of memory")))
        self.assertTrue(os.path.exists(f"{self.d}/w00/skip.txt")); self.assertIn("CUDA out of memory", open(f"{self.d}/error.txt").read())


if __name__ == "__main__":
    unittest.main()
