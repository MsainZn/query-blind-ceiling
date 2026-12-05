# The Query-blind Ceiling

Code and results for **The Query-blind Ceiling: What Medical Image Retrieval Metrics Reward Before Any Model Is Trained** (Mohammad Hossein Zolfagharnasab and Jaime S. Cardoso, INESC TEC and Faculdade de Engenharia, Universidade do Porto; MIDL 2027, under review).

## Summary

Content-based medical image retrieval (CBMIR) systems are compared by precision at k (P@k), recall at k (R@k) and mean average precision (mAP) on public benchmarks where a few diagnoses make up most images. A ranker that ignores the query and returns the same common cases to every patient therefore obtains part of every score. We call this score the free part. No reported number shows it, and it rewards common cases over the rare ones for which retrieval is most needed.

This repository implements a label-only audit that measures the free part before any model is trained, and every experiment of the paper. The audit rests on one quantity, the credit q(v), which is the probability under a given protocol that database image v is the correct answer. Two tools follow from it.

* The **lazy lists** sort the database by credit. They are provably the best rankers that ignore the query under P@k and recall, and a baseline under mAP.
* The **query-blind ceiling** Λ = KL(q ‖ R), the divergence of the credit from the candidate distribution, is an upper bound on the expected contrastive score of any ranker that ignores the query.

The audit needs only the labels and the protocol, which is the relevance rule, the query weighting, the split and the candidates. It runs in minutes on a CPU.

![Overview of the lazy list and the query-blind audit](assets/fig_overview.png)

*(a) A lazy list returns the same images to every query, and its score relative to a random ranking depends only on the protocol (ISIC 2019). (b) The query-blind audit. The labels and the protocol define a credit q(v), from which follow the ceiling Λ and the lazy list.*

## Main findings

* All nine audited benchmarks have a free part.
* On six image datasets from five modalities, a lazy list built from the training labels gains 0.13 to 0.29 in P@10 over a random ranking.
* Under mAP, this list beats five frozen foundation encoders on five of the six datasets and on all 25 new random splits of these five. Encoders given the same labels do best under mAP by ranking like this list.
* The list reaches 40% to 43% of the P@10 gain of fine-tuned ResNet-50 networks without looking at the image. The networks keep at most 2% of their gain when each query receives the results of another query, so they earn it by matching. A random ranking is therefore too low a baseline, as it credits every model with a gain that needs no image.
* The protocol alone yields three to seven different best models per dataset.
* In training, the negative sampler sets how much popularity a network learns. Networks learn less of it from popularity negatives than from uniform ones in 16 of 17 combinations of model, dataset and anchor order. In-batch negatives with anchors drawn per relevant pair act as popularity negatives without log Q correction.

## Results at a glance

Test scores under the primary rule of each dataset with micro averaging, given as P@10 / mAP. The lazy list uses the training labels only and never looks at the image. Random is the exact expected score of a random ranking. Bold marks a lazy list above every frozen encoder.

| Dataset | Random | Lazy list | Best frozen encoder | Trained head | Fine-tuned ResNet-50 |
|---|---|---|---|---|---|
| ISIC 2019 | 0.322 / 0.322 | 0.509 / **0.552** | 0.561 / 0.416 | 0.667 / 0.727 | 0.760 / 0.811 |
| BreakHis | 0.257 / 0.258 | **0.517** / **0.538** | 0.417 / 0.296 | 0.529 / 0.584 | |
| CBIS-DDSM | 0.143 / 0.146 | 0.268 / **0.313** | 0.343 / 0.229 | 0.432 / 0.471 | 0.452 / 0.442 |
| RFMiD | 0.150 / 0.154 | 0.375 / 0.289 | 0.494 / 0.313 | 0.645 / 0.629 | 0.716 / 0.699 |
| VinDr-CXR | 0.543 / 0.544 | 0.705 / **0.730** | 0.817 / 0.635 | 0.834 / 0.857 | |
| CheXpert | 0.588 / 0.588 | **0.881** / **0.813** | 0.688 / 0.661 | 0.692 / 0.724 | |

![Spider plots of every metric for the lazy lists, frozen encoders and trained head](assets/fig_spider_metrics.png)

*Primary-rule test scores of the two lazy lists, the five frozen encoders (shaded range) and the trained head. Micro-averaged metrics are on the right and class-balanced ones (bal) on the left, growing outwards. The common-first lazy list lies above the encoder range under mAP on five of six datasets but under P@10 only on BreakHis and CheXpert. Under class-balanced mAP, the rare-first list lies above it on all six and above the head on CheXpert (0.810 against 0.503).*

![Class-balanced R@10 of the frozen encoders before and after debiasing](assets/fig_debias.png)

*Class-balanced R@10 of each frozen encoder before (solid) and after (light) debiasing at inference, relative to the rare-first lazy list (dashed). Only on ISIC 2019 and RFMiD does every debiased encoder beat it.*

![Popularity sensitivity and popularity slopes of the trained models](assets/fig_spider_training.png)

*(a) Popularity sensitivity S_pop (median over models, pair weighting, K = 1024), where the dashed polygon marks a pure popularity ranker. (b, c) Popularity slope β of the trained heads for each negative sampler, with every image an anchor once per epoch (b) and with anchors drawn per relevant pair (c).*

![Number of training settings in which each prediction holds](assets/fig_predictions.png)

*Number of training settings in which each prediction about the negative samplers holds, fails or is not resolved by the paired bootstrap. A setting is a combination of dataset and anchor order. The projection heads cover six datasets with three seeds, and the fine-tuned networks three datasets with two seeds.*

## Why it matters

A new CBMIR method typically wins by a few points, while the free part of a common benchmark is often many times larger. A random ranking hides the free part, so a reported gain cannot tell better matching apart from returning common, or rare, cases more often. Classification studies report the majority-class baseline for this reason. The audit gives retrieval the same kind of baseline. It is computed from the labels, before training, for the exact protocol of a benchmark.

The paper draws three recommendations from the results.

1. Compare a retrieval score with the lazy list and the ceiling of its protocol, not with a random ranking.
2. State the full protocol, which is the relevance rule, the query weighting and the split. Prefer micro-averaged recall with class labels, which is free of popularity when the splits share class proportions.
3. Report how in-batch negatives are built. With anchors drawn per relevant pair they act as popularity negatives, which the log Q correction undoes in 10 of 12 settings.

## Scope

The study covers nine public datasets and 23 combinations of dataset and relevance rule.

| Dataset | Modality | Used for |
|---|---|---|
| ISIC 2019 | dermoscopy | audit, encoders, heads, fine-tuning |
| BreakHis | histopathology | audit, encoders, heads |
| CBIS-DDSM | mammography | audit, encoders, heads, fine-tuning |
| RFMiD | fundus photography | audit, encoders, heads, fine-tuning |
| VinDr-CXR | chest radiography | audit, encoders, heads |
| CheXpert | chest radiography | audit, encoders, heads |
| PadChest | chest radiography | audit only (labels) |
| NIH ChestX-ray14 | chest radiography | audit only (labels) |
| NIH ChestX-ray14 expert relabels (Google 2019) | chest radiography | audit only (labels) |

![Retrieval examples from the six image datasets](assets/fig_examples.png)

*Test queries from the six image datasets with the first five images returned by the lazy list, which is the same for every query, and by the frozen BiomedCLIP encoder. Green frames mark relevant images and orange frames irrelevant ones under the primary rule. For each dataset, the upper query is drawn at random from the half of the test queries with more relevant training images, and the lower query from the other half.*

Single-label data use the class rule. Multi-label data use three rules, which are a shared finding, a Jaccard index of the label sets above a threshold, and identical label sets.

The models are as follows.

* Five frozen encoders rank by cosine similarity. They are ResNet-50 (ImageNet), DINOv2 ViT-B/14, CLIP ViT-B/16, BiomedCLIP and, for chest radiographs only, the TorchXRayVision DenseNet-121.
* A projection head (2048 → 512 → 128) on frozen ResNet-50 features is trained on six datasets with three seeds.
* A ResNet-50 is fine-tuned end to end on ISIC 2019, CBIS-DDSM and RFMiD with two seeds.

Both trained models use a sampled softmax under five negative samplers (uniform, popularity, class-balanced, in-batch, and in-batch with log Q correction) and two anchor orders.

There are three limits. Relevance is defined by labels, as in the benchmarks we audit, but the audit accepts any relevance matrix, such as graded judgements by radiologists. Fine-tuning covers three datasets. The datasets are not redistributed here, and the scripts download them from their original sources.

## Repository layout

```
configs/      one YAML file per experiment, plus datasets.yaml (sources, rules, splits)
scripts/      shell entry points: install, downloads, preparation, one script per experiment, run_all.sh
src/qbc/      the Python package (data, metrics, relevance and credit, models, experiments)
tests/        synthetic test suite (CPU)
figures/      make_figures.py and perm_exact.py rebuild the paper's figures, tables and numbers from results/;
              make_examples.py draws the retrieval examples from prepared data and cached features
results/      the result tables behind every number in the paper, and the run logs in results/logs/
assets/       the figures shown in this README
```

| Experiment | Script | What it computes | Paper |
|---|---|---|---|
| E0 | `scripts/e0.sh` | ceilings and lazy lists from labels only, every dataset, rule, weighting and candidate law | Sec. 5.1, App. B |
| E1 | `scripts/e1.sh` | query-blind rankers (random, lazy lists, oracle lists, heads that predict the credit) | Sec. 5.1, 5.2 |
| E2 | `scripts/e2.sh` | frozen encoders under every protocol | Sec. 5.2 |
| E2b | `scripts/e2b.sh` | debiasing at inference, including QB-Norm and NNN | Sec. 5.2 |
| E3 | `scripts/e3.sh` | contrastive training with five samplers and two anchor orders, and the sampler checks | Sec. 5.3, App. I |
| beta-cf | `scripts/beta_cf.sh` | popularity sensitivity S_pop of every evaluated model | Sec. 5.3 |
| E4 | `scripts/e4.sh` | best model per protocol, regret, value of knowing the protocol | Sec. 5.2, App. H |
| E5 | `scripts/e5.sh` | saliency of the query-blind head (optional, not in the paper) | |
| E6 | `scripts/e6.sh` | query-permutation test and patient-level bootstrap | Sec. 5.2, App. C |
| E7 | `scripts/e7.sh` | training-label lists on every rule, label-aware encoders, new random splits, perfect-matcher permutation, exact expected scores of a random ranking | Sec. 5.2, App. C, App. F |

## Installation

Requirements:

* Linux, or WSL2 on Windows, with one NVIDIA GPU. The defaults fit a 6 GB card. Everything except fine-tuning also runs on a CPU, more slowly, and the label-only audit needs no GPU.
* [uv](https://docs.astral.sh/uv/), installed with `curl -LsSf https://astral.sh/uv/install.sh | sh`.
* About 250 GB of free disk for the full study: about 40 GB of raw data, 10 GB of image cache, 5 GB of features, and the fine-tuning checkpoints (see `ckpt_every_epochs` in `configs/e3.yaml`).

```bash
git clone https://github.com/msainzn/query-blind-ceiling.git
cd query-blind-ceiling
cp local.env.example local.env      # then set QBC_WORK, the folder for data, weights, runs and new results
bash scripts/00_install.sh          # uv sync from uv.lock; prints torch, CUDA and the GPU
uv run pytest                       # synthetic test suite on the CPU, about 2 minutes
```

Every script reads `local.env`, so nothing has to be exported in the terminal. A variable exported in the terminal still takes precedence. `local.env` and `kaggle.json` are in `.gitignore`, so credentials never enter the repository.

## Downloading the data and weights

```bash
bash scripts/01_download_weights.sh             # the five encoders, with a sha256 manifest
bash scripts/02_download_data.sh                # every dataset, resumable; or name some, e.g. isic2019 chexpert
bash scripts/03_prepare_data.sh                 # labels, patient-level splits and a 512 px image cache
```

| Dataset | Source | Needs |
|---|---|---|
| ISIC 2019 | ISIC archive (`isic-archive.s3.amazonaws.com/challenges/2019/`) | nothing |
| BreakHis | Kaggle `ambarish/breakhis` | Kaggle key, or `BREAKHIS_URL` |
| CBIS-DDSM | Kaggle `awsaf49/cbis-ddsm-breast-cancer-image-dataset` | Kaggle key |
| RFMiD | Kaggle `andrewmvd/retinal-disease-classification` | Kaggle key |
| VinDr-CXR | Kaggle `xhlulu/vinbigdata-chest-xray-resized-png-1024x1024`, labels from the torchxrayvision package | Kaggle key (or PhysioNet for the DICOMs) |
| CheXpert | Kaggle `ashery/chexpert` (CheXpert-v1.0-small) | Kaggle key, or `CHEXPERT_SMALL_URL` |
| PadChest | labels from the torchxrayvision package | nothing (labels only) |
| NIH ChestX-ray14 and its relabels | labels from the torchxrayvision package | nothing (labels only) |

Put `KAGGLE_USERNAME` and `KAGGLE_KEY` in `local.env`, or place `kaggle.json` in the code folder or in `~/.kaggle`. Use a legacy Kaggle key, since keys that start with `KGAT_` are refused. Some Kaggle datasets require accepting their terms once on the dataset page. A missing credential is reported, and the download moves on to the next dataset. Exit code 3 means that some datasets are still missing.

## Running

### The label-only audit on one dataset (CPU, minutes)

ISIC 2019 needs no account.

```bash
bash scripts/02_download_data.sh isic2019
bash scripts/03_prepare_data.sh isic2019
bash scripts/e0.sh --datasets isic2019
```

The ceilings and lazy-list scores of every rule, query weighting and candidate distribution are written to `$QBC_WORK/results/e0/`.

### The full study

```bash
bash scripts/smoke.sh       # 15 to 30 min: every step on a small subset of the real data, in a separate folder
bash scripts/run_all.sh     # every step in order; re-run to continue where it stopped
```

| Step | Command | Time on one GPU |
|---|---|---|
| install | `bash scripts/00_install.sh` | 2 to 5 min |
| weights | `bash scripts/01_download_weights.sh` | 5 min |
| data | `bash scripts/02_download_data.sh` | 1 to 3 h |
| prepare | `bash scripts/03_prepare_data.sh` | 20 to 40 min |
| e0 | `bash scripts/e0.sh` | 5 min (CPU) |
| e2x | `bash scripts/e2.sh extract` | about 1 h |
| e1 | `bash scripts/e1.sh` | 20 min |
| e2 | `bash scripts/e2.sh eval` | 1 to 2 h |
| e2b | `bash scripts/e2b.sh` | 1 to 2 h |
| e3head | `bash scripts/e3.sh head` | 1 h |
| e3headpair | `bash scripts/e3.sh head-pair` | 1 h |
| e3 | `bash scripts/e3.sh finetune` | 10 to 20 h |
| e3pair | `bash scripts/e3.sh finetune-pair` | 1 to 3 h |
| beta | `bash scripts/beta_cf.sh` | 5 min |
| e4 | `bash scripts/e4.sh` | 10 min |
| e5 | `bash scripts/e5.sh` (optional) | 1 to 2 h |
| e6 | `bash scripts/e6.sh` | 5 min (CPU) |
| e7 | `bash scripts/e7.sh` | 30 to 90 min |

The order matters. E1's learned heads need the E2 features, E2's paired margins need E1, and E4, E6 and E7 read the saved results of the earlier steps. `bash scripts/run_all.sh --from e0` starts at a given step, and `--only e7` runs one step.

Before the first experiment, `run_all.sh` runs a preflight check of the GPU, datasets, features and free disk, and stops if the run could not finish. One failing dataset, encoder or training run does not stop the others. It is logged, the rest finishes, and the end of the run lists every failure. These commands help along the way:

```bash
uv run python -m qbc status       # what is done and what is not
uv run python -m qbc preflight    # GPU, datasets, features, disk needed against free (writes nothing)
uv run python -m qbc failures     # every unit that failed and was skipped
bash scripts/e3.sh finetune --set epochs=10 --set batch_size=16 --set n_neg=15   # override any config key
```

## Reproducing the paper from the shipped results

The `results/` folder holds the result tables of the runs reported in the paper, so the figures and numbers can be rebuilt without data or a GPU.

```bash
uv run python figures/make_figures.py --root . --out figures/out   # the paper's figures and LaTeX tables
uv run python figures/perm_exact.py .                              # shares of the gain kept under query permutation
```

`make_figures.py` reads `results/`, including the E1 and E2b run logs in `results/logs/`, writes the vector PDF figures and the LaTeX tables, and prints every number quoted in the paper next to the figure or table it comes from. It modifies nothing in `--root`.

| Folder | Contents |
|---|---|
| `results/e0/` | ceilings for every dataset, rule, query weighting and candidate distribution |
| `results/e2/` | frozen encoders under every protocol |
| `results/e3/` | training runs, popularity slopes and the sampler checks |
| `results/beta_cf/` | popularity sensitivity S_pop of every evaluated model |
| `results/e4/` | best model per protocol and the value of knowing the protocol |
| `results/e6/` | query-permutation test and patient-level bootstrap intervals |
| `results/e7/` | training-label lists, label-aware encoders, new random splits, perfect-matcher permutation and the exact expected scores of a random ranking |
| `results/logs/` | the console log of every script run |

A new run never overwrites these files. It writes to `$QBC_WORK/results/` in new timestamped folders.

## How the code behaves

* Every number is logged, for every iteration and epoch and for train, validation and test, as append-only JSONL and long-format CSV next to the config, the seeds and an environment snapshot.
* Every step resumes. Finished units are skipped, and training resumes from full-state checkpoints with the exact batches it missed.
* Nothing is overwritten. Every file is written once, and a changed config goes into a new folder named by its hash.
* Runs are bitwise reproducible on one machine. Every random choice comes from a fixed seed, and deterministic CUDA kernels are on by default. `QBC_DETERMINISTIC=0` trades this for speed.

## Citation

```bibtex
@inproceedings{zolfagharnasab2027queryblind,
  title     = {The Query-blind Ceiling: What Medical Image Retrieval Metrics Reward Before Any Model Is Trained},
  author    = {Zolfagharnasab, Mohammad Hossein and Cardoso, Jaime S.},
  booktitle = {Medical Imaging with Deep Learning (MIDL)},
  year      = {2027},
  note      = {Under review}
}
```
