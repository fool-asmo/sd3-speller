#!/usr/bin/env bash
set -uo pipefail

OUT=${OUT:-/workspace/out}
MODEL=${MODEL:-stabilityai/stable-diffusion-3.5-medium}
SIZE=${SIZE:-512}
PORT=${PORT:-8000}
CODE=${CODE:-/root/code}
MAX_MINUTES=${MAX_MINUTES:-215}
GRACE_MINUTES=${GRACE_MINUTES:-10}
STALL_MINUTES=${STALL_MINUTES:-15}
EPOCHS=${EPOCHS:-120}
EVAL_EVERY=${EVAL_EVERY:-30}
EVAL_LIMIT=${EVAL_LIMIT:-120}
GATE=${GATE:--0.05 0.05 0.07}
PROMPTS=${PROMPTS:-8}
REST_MINUTES=${REST_MINUTES:-60}
PACE=${PACE:-5.9}
BASE_SCORES=${BASE_SCORES:-results/train_sd35m/run3/audit/base/scores.jsonl results/train_sd35m/run4/eval/0000/scores.jsonl}
BASE_HASHES=${BASE_HASHES:-results/train_sd35m/run4/audit/base16/pixel_sha256.txt}
AUDIT_LIMIT=${AUDIT_LIMIT:-600}
TRAIN=${TRAIN:---credit word --lengths medium long --group-size 8 --batch-size 4 --train-steps 5 --learning-rate 1.1e-4 --temperature 0.005 --hold 0.03}
POLL=${POLL:-20}
TIMER=${TIMER:-/tmp/train_words.timer}
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}

mkdir -p "$OUT"
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$OUT/status.txt"; }

stop_pod() {
  [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ] || return 0
  local answer
  while true; do
    answer=$(curl -s -m 30 -w ' %{http_code}' "https://api.runpod.io/graphql?api_key=$RUNPOD_API_KEY" \
      -H 'content-type: application/json' \
      -d "$(printf '{"query":"mutation { podStop(input: {podId: \\"%s\\"}) { id } }"}' "$RUNPOD_POD_ID")" 2>&1)
    (echo "stop: ${answer:0:300}" >>"$OUT/stop.log") 2>/dev/null &
    sleep 60
  done
}
finish() {
  (touch "$OUT/${result:-FAILED}"; log "${result:-FAILED}, the pod stops in $GRACE_MINUTES min") 9>&- &
  sleep $((GRACE_MINUTES * 60)) 9>&-
  stop_pod
}
exec 9>"$OUT/.lock" || { finish; exit 1; }
flock -n 9 || { echo "already running"; exit 1; }
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/STOPPED"
trap finish EXIT
fail() { log "error: $*"; exit 1; }

[[ $MAX_MINUTES =~ ^[1-9][0-9]*$ && $GRACE_MINUTES =~ ^(0|[1-9][0-9]*)$ ]] \
  || { GRACE_MINUTES=0; fail "minutes must be whole numbers"; }
(cd "$OUT" && exec python3 -m http.server "$PORT" >/dev/null 2>&1) 9>&- &
kill "$(cat "$TIMER" 2>/dev/null)" 2>/dev/null
(sleep $((MAX_MINUTES * 60)); log "time is up" & stop_pod) 9>&- &
echo $! >"$TIMER"
deadline=$(((MAX_MINUTES - GRACE_MINUTES - 5) * 60))
left() { echo $((deadline > SECONDS ? deadline - SECONDS : 1)); }
if [ -z "${LOCAL:-}" ]; then
  [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ] || fail "no key or pod id, the pod cannot stop itself"
  mountpoint -q /workspace || fail "/workspace is not a volume, the results would not survive a stop"
fi

if [ -e "$OUT/smoke" ]; then
  old="$OUT/old_$(date +%s)"
  mkdir "$old" && find "$OUT" -mindepth 1 -maxdepth 1 ! -name .lock ! -name 'old_*' -exec mv -t "$old" {} + \
    || fail "cannot move the earlier run away"
fi

cd "$CODE" || fail "no code in $CODE"
for file in $BASE_SCORES "$BASE_HASHES"; do
  [ -s "$file" ] || fail "no $file in $CODE"
done
[[ $GATE =~ ^-?[0-9]*\.?[0-9]+(\ -?[0-9]*\.?[0-9]+)*$ ]] || fail "GATE=$GATE is not a list of numbers"
if [ -z "${LOCAL:-}" ]; then
  log "install"
  timeout 900 pip install -q "diffusers==0.43.0" "transformers==5.26.0" "accelerate==1.16.0" "peft==0.22.0" \
    sentencepiece protobuf "numpy<2" "paddlepaddle==2.6.2" "paddleocr==2.9.1" "easyocr==1.7.2" || fail "pip install"
  pip install -q --no-deps -e . || fail "pip install code"
  timeout -k 10 180 python3 -c \
    'import torch; x = torch.ones(8, 8, device="cuda", dtype=torch.float16); assert (x @ x).sum() == 512' \
    || fail "no working GPU"
fi
log "code $(find src scripts -name '*.py' -o -name '*.sh' | sort | xargs cat | sha256sum | cut -c1-16)"
log "$(python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")') | $(nproc) cpu"

for try in 1 2 3; do
  timeout -s INT -k 30 900 python3 -c "from diffusers import DiffusionPipeline; DiffusionPipeline.download('$MODEL')" \
    >/dev/null 2>"$OUT/download.log" && break
  log "download attempt $try failed: $(tail -n 1 "$OUT/download.log" | cut -c1-200)"
  [ "$try" -lt 3 ] || fail "no access to $MODEL"
  sleep 10
done
log "model downloaded"
export HF_HUB_OFFLINE=1

train() {
  local name=$1 limit=$2
  shift 2
  exec timeout -k 60 "$limit" python3 -W ignore -m sd3_speller.train --model "$MODEL" --size "$SIZE" \
    --eval-prompts data/test_prompts.jsonl --out "$OUT/$name" $TRAIN "$@" >"$OUT/$name.log" 2>&1 </dev/null
}

check() {
  python3 - "$@" <<'EOF'
import json
import math
import sys
from pathlib import Path


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


mode, run = sys.argv[1], Path(sys.argv[2])
log = run / "train_log.jsonl"
rows = read(log) if log.exists() else []
trained = [row for row in rows if "readings" in row]
if mode == "smoke":
    row = trained[-1]
    spread = max(
        max(word) - min(word) for group in row["readings"] for word in zip(*group["scores"])
    )
    seconds = (row["sample_seconds"] + row["update_seconds"]) / len(row["readings"])
    rest = float(sys.argv[5]) * max(1, seconds / float(sys.argv[6]))
    needed, left = seconds * int(sys.argv[3]) / 60 + rest, int(sys.argv[4]) / 60
    print(
        f"reward {row['reward']:.2f}, spread {spread:.2f}, gradient {row['grad_norm']:.3g}, "
        f"{seconds:.1f} s per prompt, {needed:.0f} min needed, {left:.0f} min left"
    )
    learned = math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0 and spread > 0
    sys.exit(0 if learned and needed < left else 1)

rewards = [row["reward"] for row in trained]
if any(not math.isfinite(row["loss"]) for row in trained[-3:]):
    print("the loss is not finite")
elif len(rewards) >= 13 and sum(rewards[-3:]) / 3 < sum(rewards[:10]) / 20:
    print("the reward fell to less than half of the start")
else:
    base = {}
    for path in sys.argv[3].split():
        for row in read(path):
            base.setdefault((row["judge"], row["id"]), []).append(row["official"])
    base = {key: sum(scores) / len(scores) for key, scores in base.items()}
    gates = [float(gate) for gate in sys.argv[4].split()]
    for index, folder in enumerate(sorted((run / "eval").glob("*"))):
        if not (folder / "summary.json").exists():
            continue
        scores = read(folder / "scores.jsonl")
        gain = sum(row["official"] - base[row["judge"], row["id"]] for row in scores) / len(scores)
        if gain < gates[min(index, len(gates) - 1)]:
            print(f"epoch {folder.name}: gain {gain:+.3f}, not enough to go on")
            break
EOF
}

train smoke 900 --groups 3 --epochs 3 --eval-every 1 --eval-limit 4 --skip-first-eval --skip-last-eval &
wait $! || fail "smoke run: $(tail -n 1 "$OUT/smoke.log" | cut -c1-300)"
said=$(check smoke "$OUT/smoke" $((PROMPTS * EPOCHS)) "$(left)" "$REST_MINUTES" "$PACE") \
  || fail "the smoke run learned nothing or is too slow: $said"
log "smoke: $said"

draw() {
  local name=$1 limit=$2
  shift 2
  timeout -k 60 "${brief:-$(left)}" python3 -W ignore -m sd3_speller.generate --model "$MODEL" --size "$SIZE" \
    --prompts data/test_prompts.jsonl --limit "$limit" --steps 20 --guidance 4.5 --batch-size 8 \
    --out "$OUT/audit/$name" "$@" >>"$OUT/audit.log" 2>&1 </dev/null
}
judge() {
  timeout -k 60 "${brief:-$(left)}" python3 -W ignore -m sd3_speller.evaluate --run "$OUT/audit/$1" ${GPU_FLAG---gpu} \
    >>"$OUT/audit.log" 2>&1 </dev/null
}

same_base() {
  python3 - "$OUT/audit/base/images" "$BASE_HASHES" <<'EOF'
import hashlib
import sys
from pathlib import Path

from PIL import Image

for line in Path(sys.argv[2]).read_text().splitlines():
    name, digest = line.split()
    pixels = Image.open(Path(sys.argv[1]) / f"{name}.png").convert("RGB").tobytes()
    if hashlib.sha256(pixels).hexdigest() != digest:
        sys.exit(1)
EOF
}

mkdir -p "$OUT/audit"
trial=$(ls "$OUT"/smoke/lora/*/*.safetensors | tail -n 1)
brief=600
draw trial 4 --lora "$trial" && judge trial && draw base "$(grep -c . "$BASE_HASHES")" \
  || fail "the audit does not work: $(tail -n 1 "$OUT/audit.log" | cut -c1-300)"
brief=''
if same_base; then
  log "audit tried, the base images are the same as in the earlier audit"
else
  log "warning: the base images differ from the earlier audit"
fi

train main "$(left)" --groups "$PROMPTS" --epochs "$EPOCHS" --eval-every "$EVAL_EVERY" --eval-limit "$EVAL_LIMIT" \
  --skip-first-eval --skip-last-eval &
main=$!
stopped='' warned=''
while kill -0 "$main" 2>/dev/null; do
  sleep "$POLL"
  kill -0 "$main" 2>/dev/null || break
  if [ -z "$(find "$OUT/main" "$OUT/main.log" -mmin "-$STALL_MINUTES" -print -quit 2>/dev/null)" ]; then
    log "nothing new for $STALL_MINUTES minutes, stopping the training"
    kill "$main"
    break
  fi
  if ! stopped=$(check main "$OUT/main" "$BASE_SCORES" "$GATE" 2>"$OUT/check.log") && [ -z "$warned" ]; then
    warned=yes
    log "warning: the check fails: $(tail -n 1 "$OUT/check.log")"
  fi
  if [ -n "$stopped" ]; then
    log "stopping the training: $stopped"
    kill "$main"
    break
  fi
done
wait "$main"
code=$?
log "main: exit $code, $(grep -sc readings "$OUT/main/train_log.jsonl") epochs"
mark=DONE
if [ -n "$stopped" ]; then
  mark=STOPPED
elif [ "$code" -ne 0 ]; then
  mark=FAILED
  log "error: $(tail -n 1 "$OUT/main.log" | cut -c1-300)"
fi

last=$(ls "$OUT/main/lora" 2>/dev/null | tail -n 1)
if [ "$mark" = DONE ] && [ -n "$last" ] && [ "$AUDIT_LIMIT" -gt 0 ]; then
  t0=$SECONDS
  draw "lora$last" "$AUDIT_LIMIT" --lora "$OUT/main/lora/$last/pytorch_lora_weights.safetensors" && judge "lora$last"
  code=$?
  [ "$code" -eq 0 ] || mark=FAILED
  log "audit of epoch $last: exit $code in $((SECONDS - t0))s"
fi

cd "$OUT" || fail "no $OUT"
tar -czf results.tgz --exclude=lora --exclude=images smoke main audit ./*.log status.txt || mark=FAILED
find main audit -type d -name images | tar -cf images.tar -T - || mark=FAILED
find main/lora -name '*.safetensors' | sort >lora_files.txt
sha256sum results.tgz images.tar $(cat lora_files.txt) >SHA256SUMS && sha256sum --quiet -c SHA256SUMS || mark=FAILED
log "packed: $(du -h results.tgz | cut -f1) of results, $(wc -l <lora_files.txt) adapters"
result=$mark
