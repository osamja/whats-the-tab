#!/usr/bin/env bash
# Run on the production Linode with the component name (frontend or backend).
set -euo pipefail
component=${1:?expected frontend or backend}
state="$HOME/.local/state/pyaar-deploy"
site="$HOME/workspace/pyaar-ai-website"
backend="$HOME/workspace/whats-the-tab"
mkdir -p "$state"
exec 9>"$state/$component.lock"
flock -n 9 || exit 0
case "$component" in
  frontend) repo="$site" ;;
  backend) repo="$backend" ;;
  *) exit 2 ;;
esac
git -C "$repo" fetch -q origin refs/heads/main:refs/remotes/origin/main
rev=$(git -C "$repo" rev-parse refs/remotes/origin/main)
previous=$(cat "$state/$component.rev")
[[ "$rev" != "$previous" ]] || exit 0
release=$(mktemp -d "$state/$component-release.XXXXXX")
trap 'rm -rf -- "$release"' EXIT
git -C "$repo" archive "$rev" | tar -x -C "$release"
cd "$release"

changed() { ! git -C "$repo" diff --quiet "$previous" "$rev" -- "$@"; }

if [[ "$component" == frontend ]]; then
  # Only promote a revision whose frontend CI build-test job passed.
  run=$(gh run list -R zubyj/pyaar-ai-website --workflow ci.yml --commit "$rev" --event push --limit 1 --json databaseId --jq '.[0].databaseId // empty')
  [[ -n "$run" ]] || exit 0
  result=$(gh api "repos/zubyj/pyaar-ai-website/actions/runs/$run/jobs" --jq '.jobs[] | select(.name=="build-test") | .conclusion')
  [[ "$result" == success ]] || exit 0
  if ! changed . ':(exclude).github/**' ':(exclude)scripts/**' ':(exclude)*.md'; then
    printf '%s\n' "$rev" > "$state/frontend.rev.next"
    mv "$state/frontend.rev.next" "$state/frontend.rev"
    exit 0
  fi
  ln -s "$site/.env.local" .env.local
  npm ci --no-audit --no-fund
  CI=true npm run build
  exec 8>"$site/.frontend-deploy.lock"
  flock 8
  root="$site/build"
  cp "$root/index.html" previous.html
  cp "$root/asset-manifest.json" previous.json
  rsync -a --exclude=/index.html --exclude=/asset-manifest.json build/ "$root/"
  publish() {
    install -m644 "$1" "$root/.$2.next"
    mv -f "$root/.$2.next" "$root/$2"
  }
  publish build/asset-manifest.json asset-manifest.json
  publish build/index.html index.html
  if ! curl -fsS --max-time 20 https://pyaar.ai/ | cmp -s build/index.html -; then
    publish previous.json asset-manifest.json
    publish previous.html index.html
    exit 1
  fi
else
  # Only promote a revision whose backend test job passed.
  run=$(gh run list -R osamja/whats-the-tab --workflow ci.yml --commit "$rev" --event push --limit 1 --json databaseId --jq '.[0].databaseId // empty')
  [[ -n "$run" ]] || exit 0
  result=$(gh api "repos/osamja/whats-the-tab/actions/runs/$run/jobs" --jq '.jobs[] | select(.name=="test") | .conclusion')
  [[ "$result" == success ]] || exit 0
  compose=(docker compose -p whatsthetab-linode --env-file "$backend/.env"
    --env-file "$HOME/.config/whatsthetab-linode/database.env" -f docker-compose.yml -f docker-compose.linode.yml)
  if ! changed . ':(exclude)docs/**' ':(exclude)scripts/**' ':(exclude).github/**' ':(exclude)*.md'; then
    printf '%s\n' "$rev" > "$state/backend.rev.next"
    mv "$state/backend.rev.next" "$state/backend.rev"
    exit 0
  fi
  # Keep the deployed Compose definition available after this run for diagnostics.
  prior_release=$(readlink "$state/backend-current" || true)
  worker_image_inputs=(Dockerfile pyproject.toml uv.lock pytorch_mt3 transcribeapp/tasks.py transcribeapp/ml_pytorch.py)
  if changed "${worker_image_inputs[@]}" deploy/vast/deployment.py deploy/vast/requirements.txt; then
    # Track the GPU pool that the dispatchers actually use after a cutover.
    endpoint_name=$(docker exec whatsthetab-linode-dispatcher-1 printenv VAST_ENDPOINT_NAME)
    endpoint_id=$(docker exec whatsthetab-linode-dispatcher-1 vastai show endpoints --raw |
      python3 -c 'import json,sys; print(next(x["id"] for x in json.load(sys.stdin) if x["endpoint_name"]==sys.argv[1]))' "$endpoint_name")
    deployment=$(docker exec whatsthetab-linode-dispatcher-1 vastai show deployments --raw |
      python3 -c 'import json,sys; x=next(x for x in json.load(sys.stdin) if x["endpoint_id"]==int(sys.argv[1])); print(x["id"],x["tag"])' "$endpoint_id")
    read -r deployment_id deployment_tag <<< "$deployment"
    current_image=$(docker exec whatsthetab-linode-dispatcher-1 vastai show deployment "$deployment_id" --raw | python3 -c 'import json,sys; print(json.load(sys.stdin)["image"])')
    if changed "${worker_image_inputs[@]}"; then
      worker_image="ghcr.io/osamja/whats-the-tab-worker:$rev"
      if ! docker manifest inspect "$worker_image" >/dev/null 2>&1; then
        existing=$(gh run list -R osamja/whats-the-tab --workflow worker-image.yml --commit "$rev" --limit 1 --json databaseId --jq '.[0].databaseId')
        if [[ -z "$existing" ]]; then
          gh workflow run worker-image.yml -R osamja/whats-the-tab --ref main
        fi
        exit 0
      fi
    else
      worker_image="$current_image"
    fi
  fi
  "${compose[@]}" build web dispatcher dispatcher_secondary
  "${compose[@]}" up --no-build --no-deps -d --wait web
  if [[ -n "${worker_image:-}" ]]; then
    docker run --rm --env-file <(grep '^VAST_API_KEY=' "$backend/.env") \
      -v "$release/deploy:/provision/deploy:ro" -w /provision \
      -e VAST_DEPLOYMENT_NAME=whats-the-tab -e VAST_DEPLOYMENT_TAG="$deployment_tag" \
      -e VAST_WORKER_IMAGE="$worker_image" -e 'VAST_GPU_NAME=RTX 3060,GTX 1080 Ti' \
      -e VAST_MAX_WORKERS=4 -e VAST_MIN_LOAD=500 -e VAST_COLD_WORKERS=2 \
      -e VAST_AUDIO_HOST=whats-the-tab-media.us-lax-4.linodeobjects.com \
      -e VAST_PROGRESS_URL=https://pyaar.ai/transcribe/progress/ \
      --entrypoint uv whatsthetab-linode-dispatcher run --no-project --python 3.12 \
      --with-requirements deploy/vast/requirements.txt python -m deploy.vast.deployment
  fi
  if [[ -n "${worker_image:-}" ]]; then
    # A registration is asynchronous and Vast does not reliably populate
    # last_healthy_version_id. Keep compatible dispatchers serving until the
    # endpoint has ready non-outdated workers on the target image, no rollout
    # transitions remain in flight, and a benchmark inference probe returns MIDI.
    sleep 10
    ready=false
    for ((attempt=0; attempt<90; attempt++)); do
      if ! dep_json=$(docker exec whatsthetab-linode-dispatcher-1 vastai show deployment "$deployment_id" --raw); then
        sleep 20
        continue
      fi
      if ! workers_json=$(docker exec whatsthetab-linode-dispatcher-1 vastai get endpt-workers "$endpoint_id" --raw); then
        sleep 20
        continue
      fi
      if ! instances_json=$(docker exec whatsthetab-linode-dispatcher-1 vastai show instances --raw); then
        sleep 20
        continue
      fi
      if python3 - "$dep_json" "$workers_json" "$instances_json" "$worker_image" <<'PY'
import json, sys

dep = json.loads(sys.argv[1])
workers = json.loads(sys.argv[2])
instances = {x["id"]: x for x in json.loads(sys.argv[3])}
expected_image = sys.argv[4]

if dep.get("endpoint_state") != "active":
    sys.exit(1)
if dep.get("image") != expected_image:
    sys.exit(1)

active_ready = [
    w for w in workers
    if w.get("status") in ("idle", "running")
    and w.get("ready_ever")
    and not w.get("outdated")
]
if not active_ready:
    sys.exit(1)

transitional_states = {"pending", "creating", "created", "loading", "model_loading", "destroying"}
for w in workers:
    status = w.get("status")
    if status in transitional_states or w.get("replaces_worker_id"):
        sys.exit(1)
    if w.get("outdated") and status not in ("stopped", "exited", "unavail"):
        sys.exit(1)

for w in active_ready:
    inst = instances.get(w["id"])
    if inst and inst.get("actual_status") == "running" and inst.get("image_uuid") != expected_image:
        sys.exit(1)
PY
      then
        if docker exec -i -e "VAST_ENDPOINT_NAME=$endpoint_name" whatsthetab-linode-dispatcher-1 python - <<'PY'
import asyncio, base64, os, sys
from vastai import Serverless

async def probe():
    async with Serverless(api_key=os.environ["VAST_API_KEY"]) as client:
        endpoint = await client.get_endpoint(os.environ["VAST_ENDPOINT_NAME"])
        result = await asyncio.wait_for(
            endpoint.request(
                "/remote/transcribe",
                {"kwargs": {"audio_url": None, "progress_token": None}},
                retry=False,
            ),
            60,
        )
        if result.get("status") != 200:
            return False
        ok = ((result.get("response") or {}).get("result") or {}).get("ok")
        return isinstance(ok, str) and base64.b64decode(ok).startswith(b"MThd")

try:
    sys.exit(0 if asyncio.run(probe()) else 1)
except Exception as exc:
    print(f"Vast probe attempt failed: {type(exc).__name__}", file=sys.stderr)
    sys.exit(1)
PY
        then
          ready=true
          break
        fi
      fi
      sleep 20
    done
    [[ "$ready" == true ]] || exit 1
  fi
  for service in dispatcher dispatcher_secondary; do
    "${compose[@]}" up --no-build --no-deps -d "$service"
  done
  curl -fsS --retry 4 --max-time 10 https://pyaar.ai/transcribe/ready/ >/dev/null
  ln -sfn "$release" "$state/backend-current"
  trap - EXIT
  if [[ "$prior_release" == "$state"/backend-release.* && "$prior_release" != "$release" ]]; then
    rm -rf -- "$prior_release"
  fi
fi
printf '%s\n' "$rev" > "$state/$component.rev.next"
mv "$state/$component.rev.next" "$state/$component.rev"
echo "Deployed $component $rev"
