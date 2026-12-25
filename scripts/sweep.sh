#!/usr/bin/env bash
set -uo pipefail

OUT=${OUT:-/workspace/out}
MODEL=${MODEL:-stabilityai/stable-diffusion-3.5-medium}
SIZE=${SIZE:-512}
STEPS=${STEPS:-20}
BATCH=${BATCH:-8}
PORT=${PORT:-8000}
CODE=${CODE:-/root/code}
SETTINGS=${SETTINGS:-/root/settings.txt}
MAX_HOURS=${MAX_HOURS:-2}
GRACE_MINUTES=${GRACE_MINUTES:-20}

mkdir -p "$OUT"
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$OUT/status.txt"; }
fail() { log "FAILED: $*"; touch "$OUT/FAILED"; exit 1; }

(cd "$OUT" && exec python3 -m http.server "$PORT" >/dev/null 2>&1) &
stop_query() {
  printf '{"query":"mutation { podStop(input: {podId: \\"%s\\"}) { id desiredStatus } }"}' "$1"
}
stop_pod() {
  [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ] || return 0
  curl -s -m 30 "https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY" -H 'content-type: application/json' \
    -d "$(stop_query "$RUNPOD_POD_ID")" >>"$OUT/stop.log" 2>&1
}
(sleep $((MAX_HOURS * 3600)); stop_pod) &

cd "$CODE" || fail "no code in $CODE"
if [ -z "${SKIP_SETUP:-}" ]; then
  log "setup: install"
  pip install -q "diffusers==0.43.0" "transformers==5.26.0" "accelerate==1.16.0" "peft==0.22.0" sentencepiece \
    protobuf "numpy<2" "paddlepaddle==2.6.2" "paddleocr==2.9.1" "easyocr==1.7.2" || fail "pip install"
  pip install -q --no-deps -e . || fail "pip install code"
fi
python3 -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() or sys.argv[1] else 1)' "${ALLOW_CPU:-}" \
  || fail "no working GPU"
log "$(python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")') | $(nproc) cpu"

t0=$SECONDS
python3 -c "from diffusers import DiffusionPipeline; DiffusionPipeline.download('$MODEL')" >/dev/null 2>"$OUT/download.log" \
  || fail "no access to $MODEL"
log "model downloaded in $((SECONDS - t0))s"

generate() {
  local name=$1 limit=$2 t0=$SECONDS
  shift 2
  python3 -W ignore -m sd3_speller.generate --model "$MODEL" --prompts data/test_prompts.jsonl \
    --limit "$limit" --steps "$STEPS" --guidance 4.5 --size "$SIZE" --batch-size "$BATCH" \
    --out "$OUT/$name" "$@" >>"$OUT/$name.log" 2>&1
  local code=$?
  log "$name: $limit prompts, exit $code in $((SECONDS - t0))s"
  return $code
}

while read -r name limit args; do
  [ -n "$name" ] || continue
  generate "$name" "$limit" $args || log "$name failed: $(tail -n 1 "$OUT/$name.log" | cut -c1-300)"
done <"$SETTINGS"
