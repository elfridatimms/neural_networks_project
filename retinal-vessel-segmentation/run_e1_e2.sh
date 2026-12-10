#!/bin/bash
# E1 i tri varijante E2: treniranje, vrednovanje na validacijskom skupu i usporedna tablica.
# Pokretanje iz mape retinal-vessel-segmentation:   bash run_e1_e2.sh
# Na macOS-u `caffeinate` sprječava uspavljivanje računala dok skripta radi.
set -e
KEEP_AWAKE=""
command -v caffeinate >/dev/null && KEEP_AWAKE="caffeinate -i"
mkdir -p results/runs
for exp in e1_unet_rgb e2_green e2_clahe e2_clahe_gamma; do
    echo "=== $exp: treniranje ($(date '+%d.%m. %H:%M')) ==="
    $KEEP_AWAKE python -u src/train.py --config configs/$exp.yaml 2>&1 | tee results/runs/$exp.log
    echo "=== $exp: vrednovanje ($(date '+%d.%m. %H:%M')) ==="
    $KEEP_AWAKE python -u src/evaluate.py --run results/runs/$exp --split val 2>&1 | tee -a results/runs/$exp.log
done
python src/compare.py --split val
echo "=== gotovo ($(date '+%d.%m. %H:%M')) ==="
