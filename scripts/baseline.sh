set -uo pipefail

OUT=${OUT:-/root/out}
MODEL=${MODEL:-stabilityai/stable-diffusion-3.5-medium}
SIZE=${SIZE:-512}
BATCH=${BATCH:-8}
LIMIT=${LIMIT:-600}
CONFIGS=${CONFIGS:-"40 4.5;20 4.5;10 4.5;40 1.0;20 1.0;10 1.0"}
PRICE=${PRICE:-0.59}
PORT=${PORT:-8000}
REPO=${REPO:-/root/sd3-speller}
MAX_HOURS=${MAX_HOURS:-5}

mkdir -p "$OUT"
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$OUT/status.txt"; }
fail() { log "FAILED: $*"; touch "$OUT/FAILED"; exit 1; }

(cd "$OUT" && exec python3 -m http.server "$PORT" >/dev/null 2>&1) &
if command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
  (sleep $((MAX_HOURS * 3600)); runpodctl remove pod "$RUNPOD_POD_ID") &
  log "watchdog: pod removes itself after ${MAX_HOURS}h"
fi

if [ -z "${SKIP_SETUP:-}" ]; then
  log "setup: clone and install"
  git clone -q --depth 1 https://github.com/fool-asmo/sd3-speller "$REPO" || fail "git clone"
  pip install -q "diffusers==0.43.0" "transformers==5.26.0" "accelerate==1.16.0" sentencepiece protobuf \
    "numpy<2" "paddlepaddle==2.6.2" "paddleocr==2.9.1" "easyocr==1.7.2" || fail "pip install"
  pip install -q --no-deps -e "$REPO" || fail "pip install repo"
fi
cd "$REPO" || fail "no repo"
log "commit $(git rev-parse --short HEAD) | $(python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))')"

python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download('$MODEL', 'model_index.json')" \
  || fail "no access to $MODEL"
log "access to model: ok"

python3 -W ignore - <<'PY' >>"$OUT/status.txt" 2>"$OUT/judges.err" || fail "judges"
from PIL import Image, ImageDraw, ImageFont
from sd3_speller.judges import load_judges
image = Image.new("RGB", (512, 512), "white")
ImageDraw.Draw(image).text((256, 256), "Fresh Bread", font=ImageFont.load_default(size=48), fill="black", anchor="mm")
for name, read in load_judges(gpu=True).items():
    text = read(image)
    assert "fresh" in text.lower(), (name, text)
    print(f"judge {name}: {text!r}")
PY

t0=$SECONDS
python3 -c "from diffusers import DiffusionPipeline; DiffusionPipeline.download('$MODEL')" >/dev/null 2>&1 \
  || fail "model download"
log "model downloaded in $((SECONDS - t0))s, $(du -sh "${HF_HOME:-$HOME/.cache/huggingface}" | cut -f1)"

(while [ ! -e "$OUT/DONE" ] && [ ! -e "$OUT/FAILED" ]; do
   for d in "$OUT"/s*_g*/images; do [ -d "$d" ] && echo "$(basename "$(dirname "$d")") $(ls "$d" | wc -l)"; done >"$OUT/progress.tmp"
   mv "$OUT/progress.tmp" "$OUT/progress.txt"; sleep 20
 done) &

IFS=';' read -ra LIST <<<"$CONFIGS"
for config in "${LIST[@]}"; do
  read -r steps guidance <<<"$config"
  run="$OUT/s${steps}_g${guidance}"
  t0=$SECONDS
  python3 -W ignore -m sd3_speller.generate --model "$MODEL" --prompts data/test_prompts.jsonl --limit "$LIMIT" \
    --steps "$steps" --guidance "$guidance" --size "$SIZE" --batch-size "$BATCH" --out "$run" \
    >"$run.gen.log" 2>&1 || fail "generate $config: $(tail -n 3 "$run.gen.log")"
  log "generated s${steps} g${guidance}: $(ls "$run/images" | wc -l) images in $((SECONDS - t0))s, peak VRAM $(python3 -c "import json; print(json.load(open('$run/run.json'))['last_run']['peak_vram_gb'])") GB"
  (python3 -W ignore -m sd3_speller.evaluate --run "$run" --gpu --gpu-price "$PRICE" >"$run.eval.log" 2>&1 \
     && log "scored s${steps} g${guidance}" || log "FAILED scoring s${steps} g${guidance}") &
  pids+=($!)
done
wait "${pids[@]}"
grep -q "FAILED scoring" "$OUT/status.txt" && fail "scoring"

cd "$OUT" || fail "no out"
tar -cf images.tar s*_g*/images
tar -czf results.tgz --exclude='images' --exclude='*.tar' --exclude='*.tgz' s*_g* status.txt judges.err
sha256sum images.tar results.tgz >SHA256SUMS
log "packed: $(du -h images.tar results.tgz | tr '\n\t' '  ')"
touch DONE
