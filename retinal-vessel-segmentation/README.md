# Tim 07 – Segmentacija krvnih žila (Neuronske mreže, FER 2026./2027.)

Trenutačno: fotografije očne pozadine (FIVES + CHASE_DB1), uz moguće kasnije proširenje na žile iz drugih dijelova tijela.

Kod za 2. termin: priprema podataka, podjela train/val/test i analiza skupova FIVES i CHASE_DB1.
Kod za 3. termin: treniranje, predviđanje na cijelim slikama i vrednovanje eksperimenata E1–E3.

## Struktura

```
projekt/
├── data/                         # podaci (NISU u arhivi s kodom, vidi dolje)
│   ├── FIVES/{train,test}/{Original,Ground truth}/
│   ├── FIVES/Quality Assessment.xlsx
│   └── CHASE_DB1_raw/data/*.parquet
└── retinal-vessel-segmentation/
    ├── configs/
    │   ├── base.yaml             # svi hiperparametri na jednom mjestu
    │   └── e*.yaml               # po jedna datoteka za svaki eksperiment (samo razlike)
    ├── src/
    │   ├── config.py             # putanje, seed, udjeli val/test
    │   ├── prepare_data.py       # popis slika, izbacivanje praznih maski, podjela 70/15/15
    │   ├── data_analysis.py      # statistike po slici + svi grafovi iz izvještaja
    │   ├── device.py             # izbor uređaja: NVIDIA GPU, Appleov GPU (MPS) ili procesor
    │   ├── run_config.py         # učitavanje postavki eksperimenta (yaml + --set)
    │   ├── preprocessing.py      # FOV, skaliranje CHASE_DB1, zeleni kanal, CLAHE, gamma
    │   ├── dataset.py            # nasumični izresci (treniranje), cijele slike (vrednovanje)
    │   ├── models.py             # osnovni U-Net; U-Net s koderom ResNet-34
    │   ├── losses.py             # BCE + Dice
    │   ├── inference.py          # klizni prozor s preklapanjem
    │   ├── metrics.py            # Dice, preciznost, odziv, specifičnost, PR-AUC, tanke žile
    │   ├── train.py              # treniranje jednog eksperimenta
    │   ├── evaluate.py           # vrednovanje i kvalitativni primjeri
    │   └── compare.py            # usporedna tablica eksperimenata
    ├── tests/
    │   └── make_synthetic.py     # mali sintetički skup za provjeru da sve radi
    ├── notebooks/
    │   └── 01_analiza_podataka.ipynb   # analiza korak po korak (s izlazima)
    ├── splits/                   # index.csv, split.csv (fiksna podjela, seed 42)
    └── results/
        ├── figures/              # grafovi korišteni u izvještaju
        ├── metrics/              # image_stats.csv, summary_stats.csv, near_duplicates.csv
        └── runs/<eksperiment>/   # postavke, krivulja učenja, modeli, metrike, primjeri
```

## Pokretanje

1. Preuzeti podatke u `projekt/data/`:
   - FIVES: https://figshare.com/articles/dataset/FIVES_A_Fundus_Image_Dataset_for_AI-based_Vessel_Segmentation/19688169
     (raspakirati `.rar` i preimenovati mapu u `FIVES`)
   - CHASE_DB1:
     ```bash
     python -c "from huggingface_hub import snapshot_download; snapshot_download('MedOtter/CHASE_DB1', repo_type='dataset', local_dir='../data/CHASE_DB1_raw')"
     ```
2. Instalirati pakete: `pip install -r requirements.txt`
3. Iz mape `retinal-vessel-segmentation/`:
   ```bash
   python src/prepare_data.py     # -> splits/split.csv, data/CHASE_DB1/
   python src/data_analysis.py    # -> results/ (~4 min)
   ```
   ili otvoriti `notebooks/01_analiza_podataka.ipynb`.

Podjela je deterministička (seed 42), pa svi članovi tima dobivaju istu `split.csv`.

## Eksperimenti (3. termin)

Sve naredbe pokreću se iz mape `retinal-vessel-segmentation/`, nakon `prepare_data.py`.

| Eksperiment | Konfiguracija | Što se ispituje |
|---|---|---|
| E1 | `configs/e1_unet_rgb.yaml` | osnovni U-Net na izvornim RGB slikama |
| E2 | `configs/e2_green.yaml`, `e2_clahe.yaml`, `e2_clahe_gamma.yaml` | predobrada: zeleni kanal, CLAHE, CLAHE + gamma |
| E3 | `configs/e3_resnet34.yaml` | koder ResNet-34 predtreniran na ImageNetu, na najboljoj predobradi iz E2 |

```bash
# svih pet eksperimenata (treniranje, vrednovanje, usporedna tablica)
bash run_experiments.sh

# samo neki
bash run_experiments.sh e3_resnet34

# pojedinačno treniranje (model s najboljim validacijskim Diceom: results/runs/<eksperiment>/best.pt)
python src/train.py --config configs/e3_resnet34.yaml

# vrednovanje na cijelim slikama; --split test tek za konačne rezultate
python src/evaluate.py --run results/runs/e3_resnet34 --split val

# usporedna tablica svih eksperimenata (i LaTeX), ukupno ili po grupi
python src/compare.py --split val
python src/compare.py --split val --group disease
```

Svi hiperparametri su u `configs/base.yaml` i mogu se promijeniti bez izmjene koda:

```bash
python src/train.py --config configs/e1_unet_rgb.yaml --set train.lr=0.0003 train.batch_size=2
```

U `results/runs/<eksperiment>/` spremaju se `config.yaml` (točne postavke pokretanja),
`history.csv` (gubitak i validacijske metrike po epohama), `best.pt`, `last.pt`,
`metrics_<split>.csv` (po slici), `summary_<split>.csv` (ukupno te po izvoru, bolesti i
kvaliteti slike) i `qualitative_<split>/` (bijelo = pogodak, crveno = lažno pozitivno,
plavo = lažno negativno).

Metrike se računaju po slici, samo unutar vidnog polja, na cijelim slikama spojenim iz prozora,
pa se uprosječuju. Sjeme (`seed: 42`) i podjela (`splits/split.csv`) isti su za sve eksperimente.

Brza provjera bez podataka (oko minute na CPU-u):

```bash
python tests/make_synthetic.py --out /tmp/data_synth --size 512
python src/train.py --config configs/e1_unet_rgb.yaml --set data.root=/tmp/data_synth \
    data.split_csv=/tmp/data_synth/split.csv data.patch_size=128 data.target_fov_diameter=505 \
    model.base_channels=8 train.epochs=4 inference.stride=96 output_dir=/tmp/runs_synth
```
