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
    │   ├── compare.py            # usporedna tablica: prosjek i raspršenje po sjemenima
    │   ├── stats.py              # upareni Wilcoxonov test po slikama
    │   └── figures.py            # krivulje učenja
    ├── tests/
    │   └── make_synthetic.py     # mali sintetički skup za provjeru da sve radi
    ├── notebooks/
    │   └── 01_analiza_podataka.ipynb   # analiza korak po korak (s izlazima)
    ├── splits/                   # index.csv, split.csv (fiksna podjela, seed 42)
    └── results/
        ├── figures/              # grafovi korišteni u izvještaju
        ├── metrics/              # image_stats.csv, summary_stats.csv, near_duplicates.csv
        ├── runs/<eksperiment>/   # rezultati 3. termina (jedno sjeme, 20 epoha)
        └── final/<eksperiment>/seed<k>/   # finalni eksperimenti: postavke, krivulje, metrike, primjeri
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

## Eksperimenti

Sve naredbe pokreću se iz mape `retinal-vessel-segmentation/`, nakon `prepare_data.py`.

| Konfiguracija | Model | Ulaz | Što se ispituje |
|---|---|---|---|
| `e1_unet_rgb` | osnovni U-Net | RGB | polazna točka (E1) |
| `e2_green`, `e2_clahe`, `e2_clahe_gamma` | osnovni U-Net | zeleni kanal, + CLAHE, + gamma | predobrada (E2) |
| `e3_resnet34` | U-Net s koderom ResNet-34 (ImageNet) | CLAHE + gamma | predtrenirani koder (E3) |
| `e3_resnet34_scratch` | isti, bez predtreniranja | CLAHE + gamma | koliko dobitka dolazi od ImageNet težina |
| `e3_resnet34_rgb` | U-Net s koderom ResNet-34 (ImageNet) | RGB | treba li predobrada najboljem modelu |

```bash
# svi eksperimenti, 3 sjemena: treniranje, vrednovanje na validacijskom skupu, usporedna tablica
SEEDS="1 2 3" EPOCHS=40 bash run_experiments.sh

# samo neki eksperimenti ili sjemena
SEEDS="1" EPOCHS=40 bash run_experiments.sh e1_unet_rgb e3_resnet34

# pojedinačno
python src/train.py --config configs/e3_resnet34.yaml --set seed=1 train.epochs=40
python src/evaluate.py --run results/final/e3_resnet34/seed1 --split val

# tablica (prosjek ± standardna devijacija po sjemenima), ukupno ili po grupi
python src/compare.py --split val
python src/compare.py --split val --group kvaliteta

# upareni Wilcoxonov test po slikama
python src/stats.py --split val --reference e1_unet_rgb

# krivulje učenja
python src/figures.py

# testni skup: samo jednom, nakon što su sve odluke donesene na validacijskom
SPLIT=test bash run_experiments.sh
python src/compare.py --split test
```

Skripta se smije pokrenuti više puta: dovršena treniranja preskače, a prekinuta nastavlja od zadnje
dovršene epohe (`last.pt`). Svi hiperparametri su u `configs/base.yaml` i mogu se promijeniti bez
izmjene koda:

```bash
python src/train.py --config configs/e1_unet_rgb.yaml --set train.lr=0.0003 train.batch_size=2
```

U `results/final/<eksperiment>/seed<sjeme>/` spremaju se `config.yaml` (točne postavke pokretanja),
`history.csv` (gubitak na skupu za treniranje, validacijski gubitak i metrike po epohama), `best.pt`
(najbolji validacijski Dice), `last.pt` (za nastavak), `metrics_<split>.csv` (po slici),
`summary_<split>.csv` (ukupno te po izvoru, bolesti i kvaliteti slike) i `qualitative_<split>/`:
paneli ulaz mreže | referentna maska | predviđanje | pogreške (bijelo = pogodak, crveno = lažno
pozitivno, plavo = lažno negativno) za najbolje i najlošije slike. Panel određene slike:
`python src/evaluate.py --run <mapa> --ids FIVES_test_123_G`.

Metrike se računaju po slici, samo unutar vidnog polja, na cijelim slikama spojenim iz prozora,
pa se uprosječuju. Podjela (`splits/split.csv`) ista je za sve eksperimente.

Rezultati 3. termina (jedno sjeme, 20 epoha) ostaju u `results/runs/`; tablica:
`python src/compare.py --runs results/runs --split val`.

### Treniranje na Kaggleu

Bilježnica `notebooks/kaggle_treniranje.ipynb` klonira ovaj repozitorij, pronalazi podatke i pokreće
`run_experiments.sh` na GPU-u. Upute su u prvoj ćeliji bilježnice.

### Brza provjera bez podataka

Oko dvije minute na CPU-u; validacijski Dice na kraju treba biti oko 0,8.

```bash
python tests/make_synthetic.py --out /tmp/data_synth --size 512
python src/train.py --config configs/e1_unet_rgb.yaml --set data.root=/tmp/data_synth \
    data.split_csv=/tmp/data_synth/split.csv data.patch_size=128 data.target_fov_diameter=505 \
    model.base_channels=8 train.epochs=30 inference.stride=96 output_dir=/tmp/runs_synth
```
