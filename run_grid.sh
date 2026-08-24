#!/usr/bin/env bash
# Run the full estimate grid: 2 models x {exact} + 2 models x 8 sample sizes x 3 token budgets.
#
#   ./run_grid.sh                 # run everything still missing
#   DRY_RUN=1 ./run_grid.sh       # list the jobs and exit
#   N_SAMPLES="512" ./run_grid.sh # override any part of the grid
#
# Safe to re-run: a config whose estimates.csv already exists is skipped, so a job
# killed by a scheduler time limit resumes where it stopped. To spread the grid over
# a SLURM array, submit with --array=0-7 and this picks up SLURM_ARRAY_TASK_ID itself.
#
# Directory names are load-bearing: apply_estimates_to_dataset.py parses the config
# back out of them with split('_'), so the model label must use hyphens, never
# underscores, and the field order below must not change.

set -uo pipefail
cd "$(dirname "$0")"

MODELS=${MODELS:-"gpt2-small:openai-community/gpt2 neo-125m:EleutherAI/gpt-neo-125m"}
N_SAMPLES=${N_SAMPLES:-"4 8 16 32 64 128 256 512"}
N_TOKENS=${N_TOKENS:-"5 10 15"}
SEED=${SEED:-0}
TEMPERATURE=${TEMPERATURE:-1.0}   # not TEMP: that is a standard Windows env var and would be inherited
TOP_K=${TOP_K:-0}
DEVICE=${DEVICE:-cuda}
DATASET=${DATASET:-data/texts/devarda/aligned_texts.csv}
OUT_ROOT=${OUT_ROOT:-data/estimates_emnlp2024}
LOG_DIR=${LOG_DIR:-logs/batch}
DRY_RUN=${DRY_RUN:-0}

[ -f "$DATASET" ] || { echo "dataset not found: $DATASET" >&2; exit 1; }
mkdir -p "$OUT_ROOT" "$LOG_DIR"

# Build the job list first so it can be indexed, filtered and counted.
names=(); dirs=(); cmds=()
add_job() { names+=("$1"); dirs+=("$2"); cmds+=("$3"); }

for entry in $MODELS; do
    label=${entry%%:*}
    hf_path=${entry#*:}

    add_job "$label/exact" "$OUT_ROOT/${label}_exact" \
        "python -u src/compute_exact_metrics.py --dataset $DATASET --model_name_or_path $hf_path --device $DEVICE --output_dir"

    for n in $N_SAMPLES; do
        for k in $N_TOKENS; do
            add_job "$label/n${n}/ntokens${k}" \
                "$OUT_ROOT/${label}_n${n}_ctx-1_selfctx-1_ntokens${k}_seed${SEED}_temp${TEMPERATURE/./_}" \
                "python -u src/compute_sampling_metrics.py --dataset $DATASET --model_name_or_path $hf_path --device $DEVICE --n_samples $n --n_tokens_per_sample $k --seed $SEED --importance_temperature $TEMPERATURE --top_k $TOP_K --suppress_eos --log_every_n 25 --output_dir"
        done
    done
done

total=${#names[@]}

# One array task handles every len(array)-th job. Striding rather than chunking keeps
# the cheap and expensive configs spread evenly across tasks.
shard=${SLURM_ARRAY_TASK_ID:-0}
nshards=${SLURM_ARRAY_TASK_COUNT:-1}

echo "grid: $total configs | shard $shard of $nshards | device $DEVICE"
echo

ran=0; skipped=0; failed=0; failed_names=()
for i in $(seq 0 $((total - 1))); do
    [ $((i % nshards)) -eq "$shard" ] || continue

    name=${names[$i]}; out=${dirs[$i]}; cmd=${cmds[$i]}

    if [ -s "$out/estimates.csv" ]; then
        echo "[skip] $name"
        skipped=$((skipped + 1))
        continue
    fi

    if [ "$DRY_RUN" = "1" ]; then
        echo "[dry ] $name -> $out"
        continue
    fi

    log="$LOG_DIR/$(basename "$out")"
    mkdir -p "$out"   # neither script creates its own output dir, and the write is the last statement
    echo "[run ] $name -> $out"
    start=$(date +%s)

    if $cmd "$out" > "$log.log" 2> "$log.err"; then
        echo "       done in $(( ($(date +%s) - start) / 60 ))m"
        ran=$((ran + 1))
    else
        echo "       FAILED (see $log.err)" >&2
        tail -3 "$log.err" >&2
        rm -f "$out/estimates.csv"   # never leave a partial file that would fake a completed run
        failed=$((failed + 1)); failed_names+=("$name")
    fi
done

echo
echo "ran=$ran skipped=$skipped failed=$failed"
for f in "${failed_names[@]:-}"; do [ -n "$f" ] && echo "  failed: $f"; done
[ "$failed" -eq 0 ]
