#!/bin/bash
# Treniranje i vrednovanje eksperimenata s više sjemena.
#
# Pokretanje iz mape retinal-vessel-segmentation:
#   bash run_experiments.sh                                   svi eksperimenti, zadana sjemena i epohe
#   SEEDS="1 2 3" EPOCHS=40 bash run_experiments.sh e1_unet_rgb e3_resnet34
#   SPLIT=test bash run_experiments.sh                        vrednovanje i na testnom skupu (samo na kraju)
#
# Dovršena treniranja se preskaču, a prekinuta nastavljaju, pa se skripta smije pokrenuti više puta.
# Dodatne postavke za train.py (npr. putanja do podataka) idu u varijablu EXTRA.
# TIME_LIMIT_H=10.5 uredno prekida skriptu nakon toliko sati; sljedeće pokretanje nastavlja.
set -eo pipefail
SEEDS="${SEEDS:-1 2 3}"
EPOCHS="${EPOCHS:-20}"
SPLIT="${SPLIT:-val}"
OUT="${OUT:-results/final}"
EXTRA="${EXTRA:-}"
EXPERIMENTS="${@:-e1_unet_rgb e2_green e2_clahe e2_clahe_gamma e3_resnet34 e3_resnet34_scratch e3_resnet34_rgb}"
KEEP_AWAKE=""
command -v caffeinate >/dev/null && KEEP_AWAKE="caffeinate -i"   # macOS: bez uspavljivanja dok skripta radi

for exp in $EXPERIMENTS; do
    for seed in $SEEDS; do
        run="$OUT/$exp/seed$seed"
        mkdir -p "$run"
        echo "=== $exp, sjeme $seed: treniranje ($(date '+%d.%m. %H:%M')) ==="
        LIMIT=""
        if [ -n "$TIME_LIMIT_H" ]; then   # ukupno ograničenje za cijelu skriptu (npr. trajanje sesije na Kaggleu)
            LEFT=$(awk "BEGIN{printf \"%.2f\", $TIME_LIMIT_H - $SECONDS/3600}")
            if awk "BEGIN{exit !($LEFT < 0.25)}"; then echo "Vremensko ograničenje: stajem prije $exp, sjeme $seed."; exit 3; fi
            LIMIT="--time-limit-h $LEFT"
        fi
        $KEEP_AWAKE python -u src/train.py --config "configs/$exp.yaml" \
            --set seed=$seed train.epochs=$EPOCHS output_dir="$OUT" $EXTRA $LIMIT 2>&1 | tee -a "$run/train.log"
        for split in val $([ "$SPLIT" = test ] && echo test); do
            if [ -f "$run/summary_$split.csv" ]; then
                echo "=== $exp, sjeme $seed: vrednovanje ($split) već postoji ==="
            else
                echo "=== $exp, sjeme $seed: vrednovanje na skupu $split ($(date '+%d.%m. %H:%M')) ==="
                $KEEP_AWAKE python -u src/evaluate.py --run "$run" --split $split 2>&1 | tee "$run/evaluate_$split.log" | tail -n 20
            fi
        done
    done
done
python src/compare.py --runs "$OUT" --split val
echo "=== gotovo ($(date '+%d.%m. %H:%M')) ==="
