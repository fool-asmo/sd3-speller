#!/usr/bin/env bash
set -uo pipefail

OUT=${OUT:-/workspace/out}
MODEL=${MODEL:-stabilityai/stable-diffusion-3.5-medium}
SIZE=${SIZE:-512}
PORT=${PORT:-8000}
REPO=${REPO:-/root/sd3-speller}
MAX_HOURS=${MAX_HOURS:-8}
GRACE_MINUTES=${GRACE_MINUTES:-30}
BATCH=${BATCH:-2}
PROMPTS=${PROMPTS:-8}
PER_PROMPT=${PER_PROMPT:-8}
EPOCHS=${EPOCHS:-120}
EVAL_EVERY=${EVAL_EVERY:-30}
EVAL_LIMIT=${EVAL_LIMIT:-120}
EMPTY_SHARE=${EMPTY_SHARE:-0.5}
MARGIN=${MARGIN:-0.03}
AUDIT_LIMIT=${AUDIT_LIMIT:-600}
AUDIT_STEPS=${AUDIT_STEPS:-20}
BASE_HASHES=${BASE_HASHES:-}
EXTRA=${EXTRA:---sde-window 2 --train-steps 5 --shared-start --noise-level 0.8 --beta 0 --updates-per-epoch 1 --learning-rate 1.1e-4 --reward cased --seed 1000}
POLL=${POLL:-60}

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
log "watchdog: pod stops itself after ${MAX_HOURS}h, files stay on the volume"

if [ -z "${SKIP_SETUP:-}" ]; then
  log "setup: clone and install"
  git clone -q --depth 1 https://github.com/fool-asmo/sd3-speller "$REPO" || fail "git clone"
  pip install -q "diffusers==0.43.0" "transformers==5.26.0" "accelerate==1.16.0" "peft==0.22.0" sentencepiece \
    protobuf "numpy<2" "paddlepaddle==2.6.2" "paddleocr==2.9.1" "easyocr==1.7.2" || fail "pip install"
  pip install -q --no-deps -e "$REPO" || fail "pip install repo"
fi
if [ -f /root/overlay.tgz ]; then
  tar -xzf /root/overlay.tgz -C "$REPO" || fail "overlay"
  log "overlay of uncommitted files applied: $(sha256sum /root/overlay.tgz | cut -c1-16)"
fi
cd "$REPO" || fail "no repo"
grep -q "adapter_size" src/sd3_speller/train.py || fail "train.py is older than this script"
python3 -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() or sys.argv[1] else 1)' "${ALLOW_CPU:-}" \
  || fail "no working GPU"
log "commit $(git rev-parse --short HEAD) | $(python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")') | $(nproc) cpu"

python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download('$MODEL', 'model_index.json')" \
  || fail "no access to $MODEL"
t0=$SECONDS
python3 -c "from diffusers import DiffusionPipeline; DiffusionPipeline.download('$MODEL')" >/dev/null 2>&1 \
  || fail "model download"
log "model downloaded in $((SECONDS - t0))s"

run() {
  local name=$1
  shift
  local t0=$SECONDS
  python3 -W ignore -m sd3_speller.train --model "$MODEL" --eval-prompts data/test_prompts.jsonl --size "$SIZE" \
    --out "$OUT/$name" "$@" >"$OUT/$name.log" 2>&1
  local code=$?
  log "$name: exit $code in $((SECONDS - t0))s"
  grep -E "Error|error:|Killed" "$OUT/$name.log" | tail -n 2 | cut -c1-300 >>"$OUT/status.txt"
  return $code
}

collapsed() {
  python3 - "$1" "$EMPTY_SHARE" <<'EOF'
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
shares = [
    sum(value == 0 for group in row["rewards"] for value in group) / row["images"]
    for row in rows
    if "rewards" in row
]
sys.exit(0 if len(shares) >= 2 and min(shares[-2:]) >= float(sys.argv[2]) else 1)
EOF
}

watch_collapse() {
  local file="$OUT/main/train_log.jsonl"
  while pgrep -f '[s]d3_speller.train' >/dev/null; do
    if [ -f "$file" ] && collapsed "$file" 2>/dev/null; then
      log "two epochs in a row with reward 0 on $EMPTY_SHARE of the images: stopping the training"
      touch "$OUT/STOPPED_EARLY"
      pkill -f '[s]d3_speller.train'
      return
    fi
    sleep "$POLL"
  done
}

run smoke --groups 1 --group-size "$BATCH" --batch-size "$BATCH" --epochs 1 --eval-every 1 --eval-limit 2 \
  $EXTRA || fail "smoke run"
cut -c1-600 "$OUT/smoke/train_log.jsonl" >>"$OUT/status.txt"

(sleep "$POLL"; watch_collapse) &
run main --groups "$PROMPTS" --group-size "$PER_PROMPT" --batch-size "$BATCH" --epochs "$EPOCHS" \
  --eval-every "$EVAL_EVERY" --eval-limit "$EVAL_LIMIT" $EXTRA

pick_adapter() {
  python3 - "$1" "$MARGIN" <<'EOF'
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
scored = [
    (sum(judge["reward"] for judge in row["eval"].values()) / len(row["eval"]), row["epoch"])
    for row in rows
    if "eval" in row and row["epoch"] > 0
]
for score, epoch in scored:
    print(f"epoch {epoch}: {score:.4f}", file=sys.stderr)
best = max((score for score, _ in scored), default=0.0)
close = [epoch for score, epoch in scored if score >= best - float(sys.argv[2])]
print(f"{max(close):04d}" if close else "")
EOF
}

generate() {
  local name=$1 limit=$2
  shift 2
  python3 -W ignore -m sd3_speller.generate --model "$MODEL" --prompts data/test_prompts.jsonl \
    --limit "$limit" --steps "$AUDIT_STEPS" --guidance 4.5 --size "$SIZE" --batch-size 8 \
    --out "$OUT/audit/$name" "$@" >>"$OUT/audit_$name.log" 2>&1
}

audit() {
  local name=$1 t0=$SECONDS
  shift
  generate "$name" "$AUDIT_LIMIT" "$@" \
    && python3 -W ignore -m sd3_speller.evaluate --run "$OUT/audit/$name" ${GPU_FLAG---gpu} \
      >>"$OUT/audit_$name.log" 2>&1
  log "audit $name: exit $? in $((SECONDS - t0))s"
}

same_base() {
  python3 - "$OUT/audit/base/images" "$BASE_HASHES" <<'EOF'
import hashlib
import sys
from pathlib import Path

from PIL import Image

wanted = dict(line.split() for line in open(sys.argv[2]) if line.strip())
for name, digest in wanted.items():
    pixels = Image.open(Path(sys.argv[1]) / f"{name}.png").convert("RGB").tobytes()
    if hashlib.sha256(pixels).hexdigest() != digest:
        sys.exit(1)
EOF
}

picked=$(pick_adapter "$OUT/main/train_log.jsonl" 2>>"$OUT/status.txt")
log "adapter for the audit, the latest one within $MARGIN of the best evaluation: ${picked:-none}"
if [ -n "$picked" ] && [ -f "$OUT/main/lora/$picked/pytorch_lora_weights.safetensors" ] && [ "$AUDIT_LIMIT" -gt 0 ]; then
  audit "lora$picked" --lora "$OUT/main/lora/$picked/pytorch_lora_weights.safetensors"
  if [ -f "$BASE_HASHES" ] && generate base "$(grep -c . "$BASE_HASHES")" && same_base; then
    log "audit base: the first $(grep -c . "$BASE_HASHES") images are the same as in the earlier audit, not repeated"
  else
    audit base
  fi
fi

cd "$OUT" || fail "no out"
mkdir -p audit
tar -czf results.tgz --exclude='lora' --exclude='images' --exclude='*.tgz' --exclude='*.tar' \
  smoke main audit ./*.log status.txt
tar -cf eval_images.tar main/eval/*/images
tar -cf audit_images.tar --ignore-failed-read audit/*/images 2>/dev/null
find main/lora -name '*.safetensors' | sort >lora_files.txt
sha256sum results.tgz eval_images.tar audit_images.tar $(cat lora_files.txt) >SHA256SUMS
log "packed: results $(du -h results.tgz | cut -f1), adapters $(wc -l <lora_files.txt)"
touch DONE
sleep $((GRACE_MINUTES * 60))
log "stopping the pod"
stop_pod
