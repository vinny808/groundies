#!/usr/bin/env python3
"""Smoke test: run one real job through a deployed Groundies app, the way the page does.

It uploads a short clip, starts each stage when the one before has finished, pings the GPU function while it
works, restarts a stage that goes quiet, and then checks what came back. It exits non-zero if anything is wrong,
so the deploy workflow can stop before production is touched.

Environment:
  GROUNDIES_WEB_URL   the web function's URL (staging)
  SMOKE_CODE          the access code of that deployment
  SMOKE_CLIP          path to a short video known to contain at least one hit (default smoke.mp4)
  SMOKE_SECONDS       how much of it to analyse (default 4)
  SMOKE_SLOWMO        1 if the clip is slow motion (default 0)
  SMOKE_MIN_HITS      hits the clip must yield (default 1)
  SMOKE_TIMEOUT       seconds to wait for the job (default 1200)
"""
import json, os, re, sys, threading, time, urllib.error, urllib.request

WEB = os.environ["GROUNDIES_WEB_URL"].rstrip("/")
CODE = os.environ["SMOKE_CODE"]
CLIP = os.environ.get("SMOKE_CLIP", "smoke.mp4")
SECONDS = float(os.environ.get("SMOKE_SECONDS", "4"))
SLOWMO = int(os.environ.get("SMOKE_SLOWMO", "0"))
MIN_HITS = int(os.environ.get("SMOKE_MIN_HITS", "1"))
TIMEOUT = float(os.environ.get("SMOKE_TIMEOUT", "1200"))


def req(url, method="GET", body=None, code=CODE, timeout=60):
    r = urllib.request.Request(url, method=method, data=body, headers=({"X-Access-Code": code} if code else {}))
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f:
            return f.status, f.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:                      # timeouts and dropped connections
        return -1, repr(e).encode()


def fire(url):
    """Start a stage without waiting for it, as the page does: these calls can run for minutes."""
    threading.Thread(target=req, args=(url, "POST", b"", CODE, 20), daemon=True).start()


def fail(msg):
    print(f"SMOKE TEST FAILED: {msg}")
    sys.exit(1)


def main():
    s, b = req(WEB + "/", code=None)
    if s != 200:
        fail(f"the page did not load (HTTP {s})")
    html = b.decode("utf8", "ignore")
    if "__" in re.sub(r"<script.*?</script>", "", html, flags=re.S):
        fail("the page still has unfilled placeholders")
    m = re.search(r'const ANALYZE_URL = "([^"]+)"', html)
    if not m:
        fail("the page has no GPU function address (is the serve_config file on the Volume?)")
    gpu = m.group(1).rstrip("/")
    foot = re.search(r"<footer>(.*?)</footer>", html, re.S)
    print("page:", foot.group(1).strip() if foot else "?", "| GPU function:", gpu)

    for name, (st, _) in {"check": req(WEB + "/api/check", "POST", b"", None), "jobs": req(WEB + "/api/jobs", code=None),
                          "upload": req(WEB + "/api/upload?seconds=4&name=a.mp4", "POST", b"x" * 2000, None),
                          "alive": req(gpu + "/alive", code=None), "run": req(gpu + "/run/0123456789abcdef", "POST", b"", None)}.items():
        if st != 401:
            fail(f"{name} answered HTTP {st} without an access code; it must refuse with 401")
    print("every endpoint refuses a missing access code")

    data = open(CLIP, "rb").read()
    s, b = req(f"{WEB}/api/upload?start=0&seconds={SECONDS}&slowmo={SLOWMO}&mode=hits&name=smoke.mp4", "POST", data, timeout=300)
    if s != 200:
        fail(f"upload was refused (HTTP {s}): {b[:200]!r}")
    job = json.loads(b)["job"]
    print(f"uploaded {len(data) / 1e6:.1f} MB as job {job}")

    nxt = {"uploaded": f"{WEB}/api/plan/{job}", "planned": f"{gpu}/run/{job}", "gpu_done": f"{WEB}/api/finish/{job}"}
    again = {"planning": nxt["uploaded"], "gpu_running": nxt["planned"], "finishing": nxt["gpu_done"]}
    t0 = time.time(); asked = {}; last = None; st = {}
    while time.time() - t0 < TIMEOUT:
        s, b = req(f"{WEB}/api/status/{job}")
        if s == 200:
            st = json.loads(b)
            key = (st.get("state"), st.get("step"))
            if key != last:
                print(f"  {time.time() - t0:5.0f} s  {st.get('state')}: {st.get('step')}")
                last = key
            if st.get("state") in ("done", "error"):
                break
            if st.get("state") == "gpu_running":
                req(gpu + "/alive", timeout=15)
            quiet = time.time() - st.get("updated", 0)
            u = nxt.get(st.get("state"))
            if u and time.time() - asked.get(st["state"], 0) > 45:
                asked[st["state"]] = time.time(); fire(u)
            elif not u and st.get("state") in again and quiet > 200 and time.time() - asked.get("r" + st["state"], 0) > 60:
                asked["r" + st["state"]] = time.time(); fire(again[st["state"]])
                print("  a stage went quiet; asked it to resume")
        time.sleep(5)
    else:
        fail(f"the job did not finish in {TIMEOUT:.0f} s (last state: {st.get('state')}, {st.get('step')}). Job {job} is kept for inspection.")

    if st.get("state") != "done":
        fail(f"the job ended with: {st.get('step')}. Details are in error.txt in job {job} on the Volume.")
    if "Traceback" in json.dumps(st):
        fail("the job status leaks a traceback")
    sm = st.get("summary") or {}
    print(f"done in {time.time() - t0:.0f} s: {sm.get('hits')} hit(s) from {sm.get('candidates')} candidate(s), {sm.get('gpu_seconds')} GPU-seconds")
    if (sm.get("hits") or 0) < MIN_HITS:
        fail(f"found {sm.get('hits')} hit(s) in a clip known to have at least {MIN_HITS}. Job {job} is kept for inspection.")

    s, v = req(f"{WEB}/api/video/{job}", timeout=180)
    if s != 200 or len(v) < 100_000 or v[4:8] != b"ftyp":
        fail(f"the breakdown video is missing or not a video (HTTP {s}, {len(v)} bytes)")
    if req(f"{WEB}/api/video/{job}", code=None)[0] != 401:
        fail("the video is served without an access code")
    s, j = req(f"{WEB}/api/shots/{job}")
    hits = [e for e in json.loads(j).get("events", []) if e.get("event") == "hit"] if s == 200 else []
    if len(hits) < MIN_HITS:
        fail(f"the shot table has {len(hits)} hit(s)")
    print(f"video {len(v) / 1e6:.1f} MB; shot table: " + "; ".join(f"{e.get('t')} s {e.get('shot')}" for e in hits))

    s, _ = req(f"{WEB}/api/delete/{job}", "POST", b"")
    print("test job deleted" if s == 200 else f"note: could not delete the test job (HTTP {s})")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
