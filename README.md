# RSER: Response-Space Error-Adaptive Reweighting

This repository contains the PyTorch implementation of **"Diagnosing and Mitigating Uneven Response-Space Recovery in Yeast Gene-Deletion Phenotype Prediction"** (AAAI 2027).

📄 **Paper (extended version with appendices):** [paper/RSER_AAAI27_extended.pdf](paper/RSER_AAAI27_extended.pdf)

## 📖 Overview

Condition-specific phenotypes of yeast gene deletions are usually predicted with regression models that are trained and evaluated with sample-averaged objectives and metrics. Averaging emphasizes densely populated response regions and hides systematic failures in sparsely observed parts of the response range. Across ten yeast growth-phenotype datasets, several gene representations and several backbones, good aggregate accuracy coexists with poor recovery in few-shot response regions.

**RSER** reweights the squared error of every training entry within each condition:

* **Response-space allocation:** each distinct training response receives weight in proportion to the length of the response range it covers (its cell length, clipped at a high quantile), shared among the entries with that response, so every unit of the response range receives the same baseline effort.
* **Error adaptation:** after an MSE warm-up, the weights are multiplied by a smoothed residual profile along the response axis (a penalized spline fit in log space), which is refit from the current training residuals after every epoch.

Evaluation follows the shot-region protocol of imbalanced regression (many-, medium- and few-shot MAE over 30 equal-width bins of the training range) and adds the **normalized identity deviation (NID)** of the smoothed response-conditioned prediction profile.

## 📂 Repository Structure

```text
RSER/
├── paper/
│   └── RSER_AAAI27_extended.pdf   # Main paper with the supplementary appendices
├── data_prep/
│   ├── build_datasets.py   # Ten growth-phenotype datasets from the Yeast Phenome compendium
│   ├── embed_esm.py        # ESM2-650M protein representations
│   ├── embed_shorkie.py    # Shorkie_LM DNA representations
│   ├── embed_yorzoi.py     # Yorzoi regulatory-sequence representations
│   └── genome_utils.py     # Genome and ORF-coordinate helpers for the DNA representations
├── rser.py           # Response cells, residual profile and RSER weights (with its ablations)
├── objectives.py     # MSE, LDS, SERA, DenseLoss, Balanced MSE and the RSER variants
├── models.py         # MLP, AttentionPool, GAT and Hypergraph backbones
├── metrics.py        # Shot-regional MAE, NID, R² and Spearman correlation
├── data.py           # Data loading, per-condition splits and gene graphs
├── train.py          # One run: training, checkpoint selection and test evaluation
├── evaluate.py       # Summary of finished runs relative to MSE
├── requirements.txt
└── README.md
```

## 💾 Data

| Input | Source |
|---|---|
| Phenotypes | `yp_matrix_z_haphom_20221025.txt` and `yp_screens_haphom_20221025.txt` from the [Yeast Phenome downloads](https://yeastphenome.org/downloads) (Turco et al., 2023) |
| Protein sequences | [`orf_trans_all.fasta.gz`](https://downloads.yeastgenome.org/sequence/S288C_reference/orf_protein/orf_trans_all.fasta.gz) from SGD |
| ORF coordinates | [`SGD_features.tab`](https://downloads.yeastgenome.org/curation/chromosomal_feature/SGD_features.tab) from SGD |
| Reference genome | [`Saccharomyces_cerevisiae.R64-1-1.dna.toplevel.fa.gz`](https://ftp.ensembl.org/pub/release-110/fasta/saccharomyces_cerevisiae/dna/Saccharomyces_cerevisiae.R64-1-1.dna.toplevel.fa.gz), Ensembl release 110 |
| Shorkie_LM weights | `params.json` and `train/model_best.h5` from `https://storage.googleapis.com/seqnn-share/shorkie_models/shorkie_lm/`, saved as `shorkie_lm_params.json` and `shorkie_lm_model_best.h5` |
| Yorzoi weights | [`tom-ellis-lab/yorzoi`](https://huggingface.co/tom-ellis-lab/yorzoi) on Hugging Face, downloaded by the script |

Build the datasets and the three gene representations (each script writes rows in the order of `data/genes.json`):

```bash
python data_prep/build_datasets.py --matrix yp_matrix_z_haphom_20221025.txt \
  --screens yp_screens_haphom_20221025.txt --out data
mkdir -p data/embeddings
python data_prep/embed_esm.py --fasta orf_trans_all.fasta --out data/embeddings/esm.npy
python data_prep/embed_shorkie.py --genome Saccharomyces_cerevisiae.R64-1-1.dna.toplevel.fa \
  --sgd_features SGD_features.tab --weights_dir shorkie_weights --out data/embeddings/shorkie.npy
python data_prep/embed_yorzoi.py --genome Saccharomyces_cerevisiae.R64-1-1.dna.toplevel.fa \
  --sgd_features SGD_features.tab --out data/embeddings/yorzoi.npy
```

The datasets cover 4,554 genes. A screen is kept when its phenotype is a growth phenotype and at least 100 genes are measured; each dataset holds the screens of one publication (16–102 conditions). Missing gene–condition pairs stay missing. The representation scripts need their own environments: `embed_esm.py` uses `transformers`, `embed_shorkie.py` uses TensorFlow 2.15 and [`baskerville`](https://github.com/calico/baskerville) 0.1.0, and `embed_yorzoi.py` uses [`yorzoi`](https://github.com/Tom-Ellis-Lab/yorzoi) 0.2.1.

## 🚀 Usage

```bash
pip install -r requirements.txt

# one run: dataset x seed x backbone x objective x representation
python train.py --data_root data --dataset berry2011 --seed 0 --backbone MLP --objective mse
python train.py --data_root data --dataset berry2011 --seed 0 --backbone MLP --objective rser

# all ten datasets and five seeds for MSE and RSER, then the summary relative to MSE
for d in vieitez2021 parsons2006 ericson2008 wong2018 galardini2019 daviskaplan2004 brown2006 berry2011 leew2005 guan2020; do
  for s in 0 1 2 3 4; do
    for o in mse rser; do python train.py --data_root data --dataset $d --seed $s --objective $o; done
  done
done
python evaluate.py --results results
```

For every condition the genes are split at random into training (68%), validation (12%) and test (20%) entries; the split depends only on the seed, the dataset and the condition, so all objectives and backbones see the same split. Each run writes `results/<run>/metrics.json` (dataset-level test metrics, averaged over conditions), `preds.npz` (test predictions), `config.json` and `model.pt`. `evaluate.py` pairs every run with the MSE run of the same dataset, seed, backbone and representation, and reports MAE changes and NID reduction relative to MSE (mean ± SD across the ten dataset means) and the few-shot win/tie/loss counts.

| Option | Values |
|---|---|
| `--objective` | `mse`, `lds`, `sera`, `balanced_mse`, `denseloss`, `rser`; RSER ablations `error_only`, `response_space_only`, `static_rser`, `unsmoothed_rser` |
| `--backbone` | `MLP`, `AttentionPool`, `GAT`, `Hypergraph` |
| `--embedding` | `esm`, `shorkie`, `yorzoi` |
| RSER | `--e_warm` (MSE warm-up epochs, default 220), `--rser_alpha` (mixing with uniform weights, default 1), `--clip_q` (cell-length clipping quantile, default 0.95), `--err_clip_q` (error-term clipping quantile, default 0.8; 1 = no clipping) |
| Baselines | `--lds_gamma`, `--lds_bins`, `--lds_sigma`; `--sera_relevance`, `--sera_center_q`, `--sera_alpha`, ...; `--dl_alpha`, `--dl_bw_mult`, `--dl_eps`; `--bmse_sigma2_mult`, `--bmse_sigma2_learnable`, `--bmse_max_rows` |
| Robustness | `--contamination 0.005` replaces 0.5% of the training labels of every condition with isolated values 1.5–3 IQR outside the training range |

Hyperparameters that differ from their defaults are appended to the run directory name (e.g. `berry2011__MLP__rser__esm__seed0__rser_alpha0.3001`), and `evaluate.py` reports each configuration as its own row. Every run is compared with the default MSE run trained on the same labels (with the same `--contamination`). The search ranges of all hyperparameters are listed in the paper's supplementary material (Table 3). Examples for the configurations reported in the paper:

```bash
# matched-overall-MAE comparison (Table 1): RSER strength alpha, no error-term clipping
python train.py --dataset berry2011 --seed 0 --objective rser --rser_alpha 0.3001 --err_clip_q 1
# component ablation (Table 2): 60-epoch warm-up, no error-term clipping
python train.py --dataset berry2011 --seed 0 --objective static_rser --e_warm 60 --err_clip_q 1
# Yorzoi representation (Table 4)
python train.py --dataset berry2011 --seed 0 --objective rser --embedding yorzoi --e_warm 240 --err_clip_q 1
# isolated extreme training labels
python train.py --dataset berry2011 --seed 0 --objective rser --contamination 0.005
python train.py --dataset berry2011 --seed 0 --objective mse --contamination 0.005
```

## 📝 Citation

```bibtex
@inproceedings{zheng2027rser,
  title={Diagnosing and Mitigating Uneven Response-Space Recovery in Yeast Gene-Deletion Phenotype Prediction},
  author={Zheng, Zheng and Miao, Yuwei and Yan, Jingquan and Ma, Hehuan and Guo, Yuzhi and Zhang, Siyuan and Xu, Lin and Huang, Junzhou},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

If you use the phenotype data, please also cite the Yeast Phenome compendium:

```bibtex
@article{turco2023global,
  title={Global analysis of the yeast knockout phenome},
  author={Turco, Gina and Chang, Christie and Wang, Rebecca Y. and Kim, Griffin and Stoops, Emily and Richardson, Brianna and Sochat, Vanessa and Rust, Jennifer and Oughtred, Rose and Thayer, Nathaniel and others},
  journal={Science Advances},
  volume={9},
  number={21},
  pages={eadg5702},
  year={2023},
  doi={10.1126/sciadv.adg5702}
}
```
