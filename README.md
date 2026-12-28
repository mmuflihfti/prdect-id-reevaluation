# PRDECT-ID re-evaluation: leakage, label consistency and transfer to one million Indonesian marketplace reviews

Code and results for the article *What do emotion labels in a quota-sampled review corpus measure? Leakage, label consistency and transfer of PRDECT-ID to one million Indonesian marketplace reviews* by M. Muflih and Silvia Ratna (Faculty of Information Technology, Universitas Islam Kalimantan Muhammad Arsyad Al-Banjari Banjarmasin).

The study re-evaluates PRDECT-ID, a public corpus of 5,400 Indonesian Tokopedia reviews labelled with five emotions. Duplicates are removed, all reviews of a product stay in the same fold, and uncertainty is estimated by resampling products. The study asks how much the evaluation protocol changes the scores (RQ1), what the emotion labels add to polarity (RQ2), and how models trained on the corpus perform on about one million reviews at natural class proportions (RQ3).

**Contents:** [Results](#main-results) · [Repository layout](#repository-layout) · [Datasets](#datasets) · [Guide A: Kaggle](#guide-a-run-on-kaggle-recommended) · [Guide B: local](#guide-b-run-locally) · [Guide C: check the scores](#guide-c-check-the-reported-scores-without-a-gpu) · [Troubleshooting](#troubleshooting) · [Tables and figures](#where-each-manuscript-table-and-figure-comes-from) · [Citation](#citation)

**Datasets:** [PRDECT-ID](https://doi.org/10.17632/574v66hf2v.1) · [Tokopedia Product and Review Dataset](https://www.kaggle.com/datasets/musabiam/tokopedia-product-and-review-dataset) · [Tokopedia Product Reviews 2025](https://www.kaggle.com/datasets/salmanabdu/tokopedia-product-reviews-2025)

## Experiments

| Experiment | Notebook | Main scripts | Results |
|---|---|---|---|
| Classical models, protocol and leakage tests, label consistency | `notebooks/01_main_analysis_kaggle.ipynb` | `01` to `03b`, `05`, `08`, `21` | `results/gpu_seed11/` |
| IndoBERT, XLM-R, IndoLEM and ensembles, seed 11 | `notebooks/01_main_analysis_kaggle.ipynb` | `06`, `10`, `18`, `19` | `results/gpu_seed11/` |
| Same models, seeds 22 and 33; IndoBERT leakage test on five folds | `notebooks/02_additional_seeds_kaggle.ipynb` | `22` to `24` | `results/gpu_seeds_22_33/` |
| Transfer to two Tokopedia collections, threshold adaptation | `notebooks/01_main_analysis_kaggle.ipynb` | `04`, `07`, `11` to `17`, `20` | `results/gpu_seed11/` |
| Reproducibility check of the seed 11 code on a CPU | none | same as seed 11 | `results/cpu_seed11/` |

## Main results

Emotion (five classes), product-grouped five-fold cross-validation:

| Model | Partitions | Macro-F1, mean (SD) | Accuracy |
|---|---|---|---|
| Average of the encoders | 3 | 0.676 (0.001) | 0.702 |
| Stacking, text only | 3 | 0.672 (0.004) | 0.704 |
| XLM-R | 3 | 0.664 (0.004) | 0.688 |
| IndoBERT | 3 | 0.660 (0.005) | 0.689 |
| Linear SVM, words + characters | 5 | 0.624 (0.004) | 0.657 |
| IndoBERT, augmentation before a random split (leakage) | 1 | 0.824 | 0.824 |

![Effect of the evaluation protocol on emotion macro-F1](figures/fig2_protocol.png)

*Effect of the evaluation protocol on emotion macro-F1 for one fixed classifier (Fig 2 of the article).*

## Repository layout

```
.
├── notebooks/                  two Kaggle notebooks that run everything
├── scripts/                    the same code as separate Python files
├── results/
│   ├── gpu_seed11/             classical models, seed 11 and transfer results
│   ├── gpu_seeds_22_33/        seeds 22 and 33, with the logits of all 105 fits in predictions/
│   ├── cpu_seed11/             CPU run of the seed 11 code
│   ├── folds.csv               fold of every review for each seed
│   └── table_to_file.csv       source file, script and SHA-256 for each table and figure
├── figures/                    Figs 1 to 5
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Datasets

The review texts are not redistributed in this repository. Download them from the original sources:

| Dataset | Content | Licence | Download | Save as |
|---|---|---|---|---|
| **PRDECT-ID** | 5,400 reviews with emotion and sentiment labels (1.3 MB) | CC BY 4.0 | [Mendeley Data](https://doi.org/10.17632/574v66hf2v.1) · [GitHub](https://github.com/rhiosutoyo/PRDECT-ID-Indonesian-Product-Reviews-Dataset) · [direct CSV](https://raw.githubusercontent.com/rhiosutoyo/PRDECT-ID-Indonesian-Product-Reviews-Dataset/main/Dataset/PRDECT-ID%20Dataset.csv) | `scripts/data/prdect_id.csv` |
| **Tokopedia Product and Review Dataset** | 1,346,623 review rows (about 1 GB) | CC BY-NC 4.0 | [Kaggle](https://www.kaggle.com/datasets/musabiam/tokopedia-product-and-review-dataset) | `scripts/data/tokopedia_products_with_review.csv` |
| **Tokopedia Product Reviews 2025** | 65,543 reviews (24 MB) | MIT, as stated on Kaggle | [Kaggle](https://www.kaggle.com/datasets/salmanabdu/tokopedia-product-reviews-2025) | `scripts/data/tokopedia_product_reviews_2025.csv` |

Which dataset is needed for what:

| Part of the study | PRDECT-ID | Reviews 2025 | Large collection |
|---|---|---|---|
| RQ1 and RQ2: classification, leakage, label consistency | yes | only for `08_extra.py` and `06_transformers.py` | no |
| RQ3: transfer to the small collection | yes | yes | no |
| RQ3: transfer to one million reviews | yes | yes | yes |

`results/folds.csv` refers to PRDECT-ID by row number, counted from 0 in the original CSV file.

### Pretrained models

The scripts download the weights from Hugging Face, so no manual step is needed.

| Model | Used for |
|---|---|
| [indobenchmark/indobert-base-p1](https://huggingface.co/indobenchmark/indobert-base-p1) (IndoBERT) | emotion, sentiment, transfer |
| [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) (XLM-R) | emotion, sentiment |
| [indolem/indobert-base-uncased](https://huggingface.co/indolem/indobert-base-uncased) (IndoLEM) | emotion, ensembles |

## Guide A: run on Kaggle (recommended)

You need a free Kaggle account with a verified phone number, which Kaggle requires for GPU and internet access.

**Notebook 01, main analysis**

1. Download `notebooks/01_main_analysis_kaggle.ipynb` from this repository.
2. On [Kaggle](https://www.kaggle.com/code), choose **New Notebook**, then **File > Import Notebook**, and upload the file.
3. In the right-hand panel, choose **Add Input** and add [musabiam/tokopedia-product-and-review-dataset](https://www.kaggle.com/datasets/musabiam/tokopedia-product-and-review-dataset) and [salmanabdu/tokopedia-product-reviews-2025](https://www.kaggle.com/datasets/salmanabdu/tokopedia-product-reviews-2025). PRDECT-ID is downloaded by the notebook.
4. Under **Session options**, set **Accelerator** to **GPU T4 x2** and **Internet** to on.
5. In the settings cell, keep `MODE = "lengkap"` (full), or set `MODE = "cepat"` (quick: classical models only, no GPU needed).
6. Choose **Save Version > Save & Run All (Commit)**. The browser can be closed.
7. When the version has finished, open its **Output** tab and download `hasil_analisis.zip`.

**Notebook 02, seeds 22 and 33**

1. Import `notebooks/02_additional_seeds_kaggle.ipynb` in the same way, with **GPU T4 x2** and **Internet** on. No dataset has to be added.
2. Optional: add the output of notebook 01 as input, so that the intervals use all three seeds.
3. Choose **Save Version > Save & Run All (Commit)** and download `hasil_dua_seed.zip` from the **Output** tab. Our run of 105 fits took less than three hours on two T4 GPUs.

## Guide B: run locally

**1. Get the code and install the packages.** Use Python 3.13. Download this repository with **Code > Download ZIP** or `git clone`, then run in its main folder:

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The commands below are for Linux, macOS, or WSL / Git Bash on Windows.

**2. Download the data.** All scripts are run from the `scripts/` folder.

```bash
cd scripts
export PYTHONWARNINGS=ignore     # hides many harmless scikit-learn warnings
mkdir -p data out fig models
curl -L -o data/prdect_id.csv "https://raw.githubusercontent.com/rhiosutoyo/PRDECT-ID-Indonesian-Product-Reviews-Dataset/main/Dataset/PRDECT-ID%20Dataset.csv"

# the two Kaggle datasets: use the links above, or the Kaggle command line tool (needs an API token)
pip install kaggle
kaggle datasets download -d salmanabdu/tokopedia-product-reviews-2025 -p data --unzip
kaggle datasets download -d musabiam/tokopedia-product-and-review-dataset -p data --unzip
```

**3. Check the data and the folds.** This should print `5265 1303 True`:

```bash
python -c "
from common import *
d = load_prdect(); f = pd.read_csv('../results/folds.csv')
k = np.zeros(len(d), int)
for i, (_, te) in enumerate(folds(d.Emotion.values, d['product'].values, 11)): k[te] = i
print(len(d), d['product'].nunique(), k.tolist() == f.fold_seed11.tolist())"
```

**4. RQ1 and RQ2, classical models (CPU).**

```bash
python 01_classical.py && python 02_summary.py            # Tables 3 and 5
python 03_protocol.py && python 03b_leak_control.py       # Fig 2
python 21_interactions.py                                 # weighted F1, S1 Table
python 05_fear.py && python 08_extra.py                   # Tables 6 and 7
python 04_transfer.py && python 07_adapt.py               # small collection
```

**5. Transformers, seed 11 (GPU recommended).** Step 4 must be finished first.

```bash
python convert_indobenchmark.py && python convert_indolem.py
python 06_transformers.py && python 06_transformers.py xlmr
python 10_encoder_eval.py && python 11_adapt_encoder.py
```

**6. One million reviews.**

```bash
python 12_big_prepare.py data/tokopedia_products_with_review.csv
python 13_big_svm.py && python 14_big_indobert.py
python 15_big_eval.py && python 16_big_adapt.py           # Table 8
for k in 0 1 2; do python 17_big_indomain.py $k 1000 5000 20000 100000 0 | grep "^$k,"; done > out/big_indomain.csv
```

**7. Ensembles, then the figures.**

```bash
bash run_stack.sh
python 19_stacking.py emotion indobert,indolem,xlmr
python 19_stacking.py sentiment indobert,xlmr
python 20_stack_transfer.py
python 09_figures.py                                      # Figs 1 to 5, in fig/
```

**8. Seeds 22 and 33.** `22_seeds.py` runs one fit, for example IndoBERT on fold 0 of seed 22. Notebook 02 runs all 105.

```bash
OUT=out python 22_seeds.py 22 emotion indobert outer 0
```

Tables are written to `scripts/out/` and figures to `scripts/fig/`. Compare them with `results/`.

## Guide C: check the reported scores without a GPU

The logits of every fit for seeds 22 and 33 are included, so the scores can be recomputed on a laptop with only `data/prdect_id.csv`:

```bash
cd scripts
mkdir -p out_seeds && cp ../results/gpu_seeds_22_33/predictions/*.npy out_seeds/
OUT=out_seeds python 23_seed_summary.py 22,33
OUT=out_seeds python 24_seed_extra.py
```

The scores of the SVM, the encoders and their average are reproduced exactly. The stack is refitted and may differ in the fourth decimal between machines.

## Troubleshooting

| Problem | Solution |
|---|---|
| The notebook stops with *GPU tidak dapat dipakai* (GPU cannot be used) | Choose **GPU T4 x2**, not P100, and run again |
| A download or `pip` fails on Kaggle | Turn on **Internet** under **Session options** |
| The folds differ from `results/folds.csv` | Install `scikit-learn==1.10.0` |
| `FileNotFoundError` for a file in `data/` | Run the script from `scripts/` and check the file names in the Datasets table |
| `FileNotFoundError` for a file in `out/` | Run the earlier steps first; later scripts read their output |
| Out of memory in `run_stack.sh` | Change `xargs -P 2` to `-P 1`; each fit needs about 5 GB |
| Notebook 02 reaches the session limit | Add its own output as input and run it again; finished fits are kept |

## Statistics

- Folds: `StratifiedGroupKFold` with products as groups. Seeds 11, 22, 33, 44 and 55 for the classical models (11 and 22 for the random forest), and 11, 22 and 33 for the transformers and ensembles.
- Confidence intervals: percentile bootstrap that resamples products (2,000 replicates; 300 for the large collection). All model comparisons are paired.
- Variation between partitions and training runs: standard deviation over seeds. The seed sets both the partition and the training.
- The stacking meta-learner is trained on products that neither the base models nor the test fold contain.

## Where each manuscript table and figure comes from

| Item | File |
|---|---|
| Table 1 | published results, cited in the article |
| Table 2 | cross-tabulation of the original PRDECT-ID file |
| Table 3 | `results/gpu_seed11/table_main.csv`, `results/gpu_seed11/weighted_f1.csv`, `results/gpu_seeds_22_33/ringkasan_seed.csv` |
| Table 4 | `results/gpu_seed11/encoder.json`, `results/gpu_seed11/stack_emotion.json`, `results/gpu_seed11/stack_sentiment.json`, `results/gpu_seeds_22_33/ringkasan_seed.json` |
| Table 5 | `results/gpu_seed11/table_main.csv`, `results/gpu_seeds_22_33/skor_per_seed.csv` |
| Table 6 | `results/gpu_seed11/label_consistency.csv` |
| Table 7 | `results/gpu_seed11/fear_markers.csv` |
| Table 8 | `results/gpu_seed11/big_eval.json`, `results/gpu_seed11/transfer.csv` |
| Figs 1 to 5 | `scripts/09_figures.py`; images in `figures/` |
| S1, S3, S4 Tables | `results/gpu_seed11/fold_composition.csv`, `results/gpu_seed11/classical_params.csv`, `results/gpu_seed11/terms.csv` |
| S2 Table | regular expressions in `scripts/05_fear.py` |
| S5 Table | `results/gpu_seeds_22_33/per_partition_ci.csv`, `results/gpu_seed11/stack_emotion.json`, `results/gpu_seed11/stack_sentiment.json` |

`results/table_to_file.csv` gives the same mapping with the script and the SHA-256 of each file. Some file names are Indonesian: *skor per seed* means scores per seed, *ringkasan* summary, *kebocoran* leakage and *lingkungan* environment.

## Environment

| Run | Hardware | Software |
|---|---|---|
| Seeds 22 and 33 | Kaggle, 2 × NVIDIA Tesla T4 | Python 3.13.16, PyTorch 2.11.0, Transformers 5.20.2, scikit-learn 1.10.0, NumPy 2.1.3, pandas 2.3.3 |
| Seed 11, reported | Kaggle GPU (type not logged) | scikit-learn 1.10.0; other versions not logged |
| Seed 11, check | CPU | versions in `requirements.txt` |

scikit-learn 1.10.0 is required to obtain the same folds.

## Reproducibility notes

- Retraining a transformer with the same code, folds and seed changed emotion macro-F1 by up to about 0.01 between a CPU and a GPU. Classical results were identical.
- The logits of the seed 11 GPU run were not exported. Only its scores are available, so the intervals for the three-seed comparison in Table 4 are given separately for seed 11 and for seeds 22 and 33.
- Code comments and printed messages are partly in Indonesian.

## Citation

The article is under preparation for submission. Until it is published, please cite this repository with the **Cite this repository** button on GitHub, which reads `CITATION.cff`. Please also cite the datasets you use, in particular PRDECT-ID (Sutoyo et al., *Data in Brief*, 2022).

## Questions

Please open an issue in this repository.

## Licence

The code is released under the MIT licence (`LICENSE`). The datasets and pretrained models keep the licences of their providers.
