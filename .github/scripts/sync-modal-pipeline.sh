#!/usr/bin/env bash
# Sync pipeline/ to the Groundies Modal Volume code folder and refresh the app.
# Only /code (production) or /code-test (staging) is replaced. Job data is never deleted.
set -euo pipefail

VOLUME="groundies-data"
TARGET="${TARGET:-}"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "missing required command: $1"
}

root_names() {
  # Print top-level Volume entry names, one per line.
  modal volume ls --json "$VOLUME" / | python3 -c '
import json, sys
rows = json.load(sys.stdin)
names = []
for row in rows:
    raw = str(row.get("filename") or row.get("Filename") or "")
    name = raw.strip("/").split("/")[0]
    if name:
        names.append(name)
for name in sorted(set(names)):
    print(name)
'
}

protected_still_present() {
  local before="$1"
  local after="$2"
  python3 - "$before" "$after" "$REMOTE" <<'PY'
import sys
before = set(open(sys.argv[1]).read().split())
after = set(open(sys.argv[2]).read().split())
remote = sys.argv[3]
missing = sorted(name for name in before if name != remote and name not in after)
if missing:
    raise SystemExit("Volume entries disappeared after the code sync: " + ", ".join(missing))
for required in ("jobs", "jobs-test"):
    if required in before and required not in after:
        raise SystemExit(f"protected folder {required} is missing after the code sync")
print("Protected Volume entries are still present.")
PY
}

read_version_field() {
  local file="$1"
  local field="$2"
  python3 - "$file" "$field" <<'PY'
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
field = sys.argv[2]
match = re.search(rf'^{field} = "([^"]+)"', text, re.M)
if not match:
    raise SystemExit(f"{sys.argv[1]} is missing {field}")
print(match.group(1))
PY
}

verify_volume_version() {
  local expected_version="$1"
  local expected_updated="$2"
  local tmp
  tmp="$(mktemp)"
  local attempt
  for attempt in 1 2 3 4 5 6 7 8; do
    if modal volume get --force "$VOLUME" "/${REMOTE}/version.py" "$tmp"; then
      if cmp -s pipeline/version.py "$tmp"; then
        local got_version got_updated
        got_version="$(read_version_field "$tmp" VERSION)"
        got_updated="$(read_version_field "$tmp" UPDATED)"
        if [ "$got_version" = "$expected_version" ] && [ "$got_updated" = "$expected_updated" ]; then
          echo "Volume /${REMOTE}/version.py matches the repo: ${got_version} (${got_updated})"
          rm -f "$tmp"
          return 0
        fi
      fi
      echo "Volume version.py is not the repo copy yet (attempt ${attempt})."
    else
      echo "Could not download /${REMOTE}/version.py yet (attempt ${attempt})."
    fi
    sleep 5
  done
  rm -f "$tmp"
  die "Volume /${REMOTE}/version.py does not match pipeline/version.py"
}

lookup_web_url() {
  python3 - "$APP" <<'PY'
import modal, sys
url = modal.Function.from_name(sys.argv[1], "web").get_web_url()
if not url:
    raise SystemExit("deployed web function has no URL")
print(url)
PY
}

verify_live_page() {
  local expected_version="$1"
  local expected_updated="$2"
  local url html attempt
  url="$(lookup_web_url)"
  echo "Checking live page ${url}"
  for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18; do
    html="$(curl -fsSL --max-time 60 "$url" || true)"
    # Here-strings, not pipes: with pipefail, grep -q leaving early on a match made printf fail with "Broken pipe"
    # once the page grew past the pipe's buffer, and a good deploy was reported as failed.
    if grep -Fq "Groundies v${expected_version}" <<<"$html" \
      && grep -Fq "updated ${expected_updated}" <<<"$html"; then
      echo "Live page shows Groundies v${expected_version}, updated ${expected_updated}."
      return 0
    fi
    echo "Live page does not show v${expected_version} yet (attempt ${attempt})."
    sleep 10
  done
  die "live page at ${url} did not show version ${expected_version} (${expected_updated})"
}

# The page and most of the pipeline are read from the Volume, so they can look new while the app itself still runs an
# older serve_app.py (it happened: 0.12.0 to 0.12.2 were "deployed" but the live app kept an older copy, without the new
# routes). The server reports a fingerprint of the serve_app.py it is running; it must match the file just deployed.
serve_code_is_live() {
  local want url got attempt
  want="$(sha256sum pipeline/serve_app.py | cut -c1-12)"
  url="$(lookup_web_url)"
  for attempt in 1 2 3 4 5 6; do
    got="$(curl -fsSL --max-time 60 "${url}/api/version" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin).get("serve",""))' 2>/dev/null || true)"
    if [ "$got" = "$want" ]; then
      echo "The app is running the deployed serve_app.py (${want})."
      return 0
    fi
    echo "The app is running serve_app.py '${got}', expected '${want}' (attempt ${attempt})."
    sleep 10
  done
  return 1
}

need_cmd modal
need_cmd python3
need_cmd curl
need_cmd cmp

[ -n "${MODAL_TOKEN_ID:-}" ] || die "MODAL_TOKEN_ID is not set"
[ -n "${MODAL_TOKEN_SECRET:-}" ] || die "MODAL_TOKEN_SECRET is not set"
[ -f pipeline/version.py ] || die "pipeline/version.py is missing"
[ -f pipeline/serve_app.py ] || die "pipeline/serve_app.py is missing"
[ -f pipeline/page.html ] || die "pipeline/page.html is missing"

case "$TARGET" in
  production)
    REMOTE="code"
    APP="groundies-serve"
    STAGE=""
    ;;
  staging)
    REMOTE="code-test"
    APP="groundies-serve-test"
    STAGE="test"
    ;;
  *)
    die "TARGET must be production or staging"
    ;;
esac

# Hard allow-list: never pass any other path to modal volume rm.
case "$REMOTE" in
  code|code-test) ;;
  *) die "refusing to modify Volume path '${REMOTE}'" ;;
esac

echo "Target: ${TARGET}"
echo "Volume folder: /${REMOTE}"
echo "Modal app: ${APP}"

echo "Checking Modal credentials..."
modal token info >/dev/null

echo "Compiling pipeline Python files..."
python3 -m compileall -q pipeline

EXPECTED_VERSION="$(read_version_field pipeline/version.py VERSION)"
EXPECTED_UPDATED="$(read_version_field pipeline/version.py UPDATED)"
echo "Repo version stamp: ${EXPECTED_VERSION} (${EXPECTED_UPDATED})"

BEFORE="$(mktemp)"
AFTER="$(mktemp)"
trap 'rm -f "$BEFORE" "$AFTER"' EXIT

echo "Listing Volume root before the sync..."
root_names > "$BEFORE"
echo "Volume root before:"
cat "$BEFORE"

echo "Replacing only /${REMOTE} on ${VOLUME}..."
if modal volume ls "$VOLUME" "/${REMOTE}" >/dev/null 2>&1; then
  modal volume rm --recursive "$VOLUME" "/${REMOTE}"
else
  echo "/${REMOTE} is not on the Volume yet; it will be created by the upload."
fi

# No trailing slash: upload pipeline/ contents into /code or /code-test, not /code/pipeline.
modal volume put --force "$VOLUME" pipeline "$REMOTE"

verify_volume_version "$EXPECTED_VERSION" "$EXPECTED_UPDATED"

for required_file in serve_app.py page.html gpu_core.py hits_first.py; do
  modal volume ls "$VOLUME" "/${REMOTE}/${required_file}" >/dev/null \
    || die "/${REMOTE}/${required_file} is missing after upload"
done

echo "Listing Volume root after the sync..."
root_names > "$AFTER"
echo "Volume root after:"
cat "$AFTER"
protected_still_present "$BEFORE" "$AFTER"

echo "Deploying ${APP}..."
if [ -n "$STAGE" ]; then
  GROUNDIES_STAGE="$STAGE" modal deploy pipeline/serve_app.py --strategy rolling
else
  env -u GROUNDIES_STAGE modal deploy pipeline/serve_app.py --strategy rolling
fi

# A no-op deploy does not restart containers. Rollover so they remount the Volume
# and re-import pipeline modules that were loaded from /data/code.
echo "Rolling over ${APP} so containers pick up the Volume code..."
modal app rollover "$APP" --strategy rolling

if [ "$TARGET" = production ]; then
  if modal app info groundies-pipeline >/dev/null 2>&1; then
    echo "Rolling over groundies-pipeline so the batch GPU app remounts /data/code..."
    modal app rollover groundies-pipeline --strategy rolling
  else
    echo "groundies-pipeline is not deployed; skipping its rollover."
  fi
fi

verify_volume_version "$EXPECTED_VERSION" "$EXPECTED_UPDATED"
verify_live_page "$EXPECTED_VERSION" "$EXPECTED_UPDATED"

if ! serve_code_is_live; then
  echo "Rolling deploy left an older serve_app.py running. Stopping ${APP} and deploying afresh (a running job resumes when the page asks again)..."
  modal app stop -y "$APP" || true
  if [ -n "$STAGE" ]; then
    GROUNDIES_STAGE="$STAGE" modal deploy pipeline/serve_app.py
  else
    env -u GROUNDIES_STAGE modal deploy pipeline/serve_app.py
  fi
  serve_code_is_live || die "${APP} is still not running the deployed serve_app.py"
fi

echo "Deploy finished: ${TARGET} is serving ${EXPECTED_VERSION} (${EXPECTED_UPDATED})."
