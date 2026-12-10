#!/bin/bash
# Svi eksperimenti: treniranje, vrednovanje na validacijskom skupu i usporedna tablica.
#   E1  osnovni U-Net na RGB slikama
#   E2  osnovni U-Net sa zelenim kanalom, s CLAHE-om te s CLAHE-om i gamma korekcijom
#   E3  U-Net s koderom ResNet-34 na predobradi E2c (najbolji validacijski Dice u E2)
#
# Pokretanje iz mape retinal-vessel-segmentation:
#   bash run_experiments.sh                    svih pet eksperimenata
#   bash run_experiments.sh e3_resnet34        samo navedeni
# Na macOS-u `caffeinate` sprječava uspavljivanje računala dok skripta radi.
set -eo pipefail   # prekid ako treniranje ili vrednovanje ne uspije
KEEP_AWAKE=""
command -v caffeinate >/dev/null && KEEP_AWAKE="caffeinate -i"
mkdir -p results/runs
EXPERIMENTS="${@:-e1_unet_rgb e2_green e2_clahe e2_clahe_gamma e3_resnet34}"
for exp in $EXPERIMENTS; do
    echo "=== $exp: treniranje ($(date '+%d.%m. %H:%M')) ==="
    $KEEP_AWAKE python -u src/train.py --config configs/$exp.yaml 2>&1 | tee results/runs/$exp.log
    echo "=== $exp: vrednovanje ($(date '+%d.%m. %H:%M')) ==="
    $KEEP_AWAKE python -u src/evaluate.py --run results/runs/$exp --split val 2>&1 | tee -a results/runs/$exp.log
done
python src/compare.py --split val
echo "=== gotovo ($(date '+%d.%m. %H:%M')) ==="
