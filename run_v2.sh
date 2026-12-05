#!/bin/bash -l
# Final-round pipeline on the BU SCC: features -> 5 variants x seeds -> consistency checks.
#
# Batch job (recommended):   qsub run_v2.sh        (from the repo folder on the SCC)
# Or in an interactive GPU session:   bash run_v2.sh
# Progress: tail -f $PROJECT/latest-v2.log
#
#$ -P rlvn
#$ -l gpus=1
#$ -l gpu_c=7.0
#$ -pe omp 8
#$ -l h_rt=08:00:00
#$ -N ec518_v2
#$ -j y
set -euo pipefail

W="/projectnb/rlvn/students/$USER"
PROJECT="$W/ec518"
REPO="${REPO:-$PROJECT/ec518-project}"
DATA_ROOTS="${DATA_ROOTS:-/projectnb/rlvn/students/zzongyu/ec518/pilot /projectnb/rlvn/students/zzongyu/ec518/v2}"
FEATURES="${FEATURES:-$PROJECT/features-v2}"
SEEDS="${SEEDS:-0 1}"
VAL_SEEDS="7 100 101"          # pilot seed 7 + the two clean v2 episodes
VARIANTS="rgb gt_explicit vfm_explicit vfm_implicit hybrid"
EPOCHS="${EPOCHS:-20}"
RUN_ROOT="$PROJECT/runs-v2-$(date +%Y%m%d-%H%M%S)"
CKPT_OUT="$PROJECT/ckpt-v2"

export PIP_CACHE_DIR="$W/.pip_cache" HF_HOME="$W/.hf_cache" TORCH_HOME="$W/.torch_cache"
mkdir -p "$RUN_ROOT" "$CKPT_OUT" "$FEATURES"
ln -sfn "$RUN_ROOT/run.log" "$PROJECT/latest-v2.log"
exec > >(tee "$RUN_ROOT/run.log") 2>&1
echo "run dir: $RUN_ROOT"; date

# ---- Python env (created once, ~10 min) ------------------------------------------------
module load miniconda
ENV="$W/envs/ec518"
if [ ! -x "$ENV/bin/python" ]; then
    echo "creating conda env $ENV"
    conda create -y -p "$ENV" python=3.10
    "$ENV/bin/pip" install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
    "$ENV/bin/pip" install "transformers==4.46.3" pandas matplotlib pillow
fi
PY="$ENV/bin/python"
cd "$REPO"
nvidia-smi --query-gpu=name,memory.total --format=csv

# ---- 1. features for every episode (skips episodes already cached) ----------------------
EPISODES=()
for root in $DATA_ROOTS; do
    for ep in "$root"/*/; do
        ep="${ep%/}"
        [ -f "$ep/measurements.csv" ] || continue
        [ -d "$FEATURES/$(basename "$ep")" ] && continue
        EPISODES+=("$ep")
    done
done
echo "episodes to extract: ${#EPISODES[@]}"
if [ ${#EPISODES[@]} -gt 0 ]; then
    "$PY" -u extract_features.py "${EPISODES[@]}" --output-root "$FEATURES" --device cuda:0 --batch-size 64
fi

# ---- 2. smoke test, then training ------------------------------------------------------
"$PY" -u smoke_variants.py --data-root $DATA_ROOTS --feature-root "$FEATURES" --device cuda:0 --val-seed $VAL_SEEDS
for seed in $SEEDS; do
    for variant in $VARIANTS; do
        echo "=== $variant seed $seed  $(date +%H:%M)"
        "$PY" -u train.py --variant "$variant" --seed "$seed" --val-seed $VAL_SEEDS \
            --data-root $DATA_ROOTS --feature-root "$FEATURES" --output-root "$RUN_ROOT" \
            --device cuda:0 --epochs "$EPOCHS" --batch-size 64 --workers 8 \
            --stop-keep 0.2 --balance-commands
        cp "$RUN_ROOT/${variant}_seed${seed}/${variant}_seed${seed}.pt" "$CKPT_OUT/"
        "$PY" -u check_policy.py "$RUN_ROOT/${variant}_seed${seed}/${variant}_seed${seed}.pt" \
            --data-root $DATA_ROOTS --feature-root "$FEATURES" --device cuda:0 --frames 20 || \
            echo "WARNING: consistency check failed for $variant seed $seed"
    done
    # checkpoints for this seed are ready for the laptop as soon as the seed finishes
    tar -czf "$PROJECT/ckpt-v2-seed${seed}.tar.gz" -C "$CKPT_OUT" $(cd "$CKPT_OUT" && ls *_seed${seed}.pt)
    echo "READY: $PROJECT/ckpt-v2-seed${seed}.tar.gz  $(date +%H:%M)"
done

# ---- 3. offline summary ------------------------------------------------------------------
"$PY" - "$RUN_ROOT" <<'EOF'
import json, sys, pathlib
root = pathlib.Path(sys.argv[1])
print("\nvariant_seed            best_val_loss  epoch  turn steer MAE (L/R/S)")
for d in sorted(p for p in root.iterdir() if (p / "summary.json").exists()):
    s = json.loads((d / "summary.json").read_text())
    c = {r["command"]: r["steer_mae"] for r in json.loads((d / "best_commands.json").read_text())}
    f = lambda v: "-" if v is None else "%.3f" % v
    print("%-24s %.4f        %2d     %s / %s / %s" % (d.name, s["best_val_loss"], s["best_epoch"],
          f(c.get(1)), f(c.get(2)), f(c.get(3))))
EOF
echo "ALL DONE: $RUN_ROOT"; date
