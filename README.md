# Language-Model-Based Detection of Genetic Editing in Bacteria

Edan Gabay and David Burstein · Tel Aviv University

[Preprint](https://doi.org/10.64898/2026.09.17.751846) · [Benchmark datasets, version 2](https://doi.org/10.5281/zenodo.25632416) · [Published checkpoints](checkpoints/README.md)

<p align="center">
  <a href="docs/figures/main_fig_updated_results.png">
    <img src="docs/figures/main_fig_updated_results.png"
         alt="Graphical abstract of language-model-based detection of genetic editing in bacteria"
         width="100%">
  </a>
</p>


This repository contains an FCNN baseline and a transformer encoder for detecting simulated gene insertions in bacterial genomes. Each example contains five consecutive gene-family identifiers. The data loaders represent each identifier with a 300-dimensional Gene2Vec vector and an unknown-gene indicator. The transformer loader adds a padding feature.

**To reproduce the reported scores**, use the published transformers and the two V2 test files. Training is optional. The reported results describe simulated benchmarks and do not establish performance on real-world edits.

## Install and check the environment

Run commands from the repository root in Bash. The original environment used Python 3.7.16 and PyTorch 1.13.1 with CUDA 11.6. GPU runs require a compatible NVIDIA driver and an allocated GPU.

```bash
git clone https://github.com/burstein-lab/gene-editing-detection.git
cd gene-editing-detection
conda env create -f environment.yml
conda activate gene-editing-detection
python run.py --check
python run.py --help
python run.py --train --help
```

The checks and integration tests need no research data or Weights & Biases account. Integration tests use small mock datasets and artificial embeddings. Run the GPU commands only on a GPU machine.

```bash
python run.py --integration-test --device cpu
python run.py --check --require-gpu
python run.py --integration-test --device cuda
```

## Prepare the data

Download the required TSVs from [Zenodo V2](https://zenodo.org/records/25632416). Keep the original column names and index column. Replace the example paths below with local paths.

| Benchmark | Training file | Examples | Test file | Examples |
|---|---|---:|---|---:|
| Random insertion | `random_insertion_train.tsv` | 81,953,264 | `random_insertion_test.tsv` | 73,890 |
| Malicious insertion | `malicious_insertion_train.tsv` | 27,264,536 | `malicious_insertion_test.tsv` | 82,696 |

V2 retains the original training files. It removes test examples whose exact gene context occurs in either training file. The authors verified zero exact train–test context overlap after filtering.

### Gene2Vec embeddings

Download `models_and_data.tar.gz` from [Miller, Stern and Burstein’s data archive](https://doi.org/10.5281/zenodo.7047944) and extract it. See [genomic-nlp](https://github.com/burstein-lab/genomic-nlp) for the original implementation. Keep the model and its two companion arrays together.

```bash
DATA_DIR=/absolute/path/to/v2
EMBEDDINGS_DIR=/absolute/path/to/models_and_data/gene2vec_w5_v300_tf24_annotation_extended
export GENE_EMBEDDINGS_PATH="$EMBEDDINGS_DIR/gene2vec_w5_v300_tf24_annotation_extended_2021-10-03.w2v"
REPO_DIR="$PWD"
(cd "$EMBEDDINGS_DIR" && sha256sum -c "$REPO_DIR/checkpoints/GENE2VEC_SHA256SUMS")
(cd checkpoints && sha256sum -c SHA256SUMS)
```

Expect three successful embedding checks (`.w2v`, `.w2v.trainables.syn1neg.npy`, `.w2v.wv.vectors.npy`) and two checkpoint checks. Resolve any mismatches before running the benchmarks.

## Reproduce the transformer benchmarks

The following runs both checkpoints on both test sets. Use `DEVICE=cpu` for CPU evaluation. The reported runs used CUDA, batch size 30, and a decision threshold of 0.5.

```bash
DEVICE=cuda
evaluate_benchmark() {
    python run.py --evaluate --device "$DEVICE" \
        --checkpoint "$1" --test-data "$DATA_DIR/${2}_insertion_test.tsv" \
        --embeddings "$GENE_EMBEDDINGS_PATH" --output-dir "results/${3}_on_${2}" \
        --batch-size 30 --num-workers 0
}
for benchmark in random malicious; do
    evaluate_benchmark checkpoints/transformer_random_insertion.pt "$benchmark" pretrained || break
    evaluate_benchmark checkpoints/transformer_malicious_insertion_finetuned.pt "$benchmark" finetuned || break
done
```

Each output directory contains `metrics.json` with accuracy, loss, precision, recall, F1, AUROC and AUPRC. The evaluator also produces ROC and precision–recall curves, probability histograms and confusion matrices.

| Checkpoint | Test set | Accuracy | F1 | AUROC | AUPRC |
|---|---|---:|---:|---:|---:|
| Pretrained | Random | 0.7984 | 0.8260 | 0.8900 | 0.9211 |
| Pretrained | Malicious | 0.7817 | 0.8192 | 0.8755 | 0.9208 |
| Fine-tuned | Random | 0.7077 | 0.7105 | 0.8190 | 0.8683 |
| Fine-tuned | Malicious | 0.8542 | 0.8813 | 0.9311 | 0.9564 |

These are the authors’ reference results from the released weights. Hardware and library versions can affect numerical results.

## Train a model

Prepare separate training and validation TSVs from the training cohort. Keep overlapping contexts together when splitting. Reserve the published test files for final evaluation. The trainers use validation loss for early stopping and the FCNN learning-rate scheduler. Some legacy log messages call this validation loss “test loss”.

The commands below illustrate the interface. The epoch counts, learning rates and freeze count are examples. The original training schedule has not been independently reproduced. The loaders read complete TSVs into memory, so start with small splits before allocating resources for the full training files.

```bash
SPLITS=/absolute/path/to/your/splits
train_split() {
    python run.py --train --device "$DEVICE" --model "$1" \
        --train-data "$SPLITS/${2}_train.tsv" \
        --validation-data "$SPLITS/${2}_validation.tsv" \
        --embeddings "$GENE_EMBEDDINGS_PATH" --output-dir "runs/$3" \
        --epochs 2 --learning-rate 0.0001 --seed 42 "${@:4}"
}

# FCNN baseline
train_split fcnn random baseline

# Transformer pretraining
train_split transformer random pretrained

# Fine-tune the newly exported transformer
train_split transformer malicious finetuned \
    --pretrained runs/pretrained/transformer.pt --freeze-layers 1
```

Use a new output directory for every run. The CLI defaults to CPU, zero loader workers, seed 42 and batch size 32 for the FCNN or 30 for the transformer. Override these with `--device`, `--num-workers`, `--seed` and `--batch-size`. Seeding does not guarantee identical GPU results.

Each run records `arguments.json`, plots and final weights. The CLI exports the last epoch reached, which may differ from the best validation epoch.

- `transformer.pt` is a portable version-2 checkpoint accepted by `--evaluate` and `--pretrained`. Fine-tuning retains existing frozen parameters and optionally freezes additional leading encoder layers. It starts a fresh optimizer.
- `fcnn.pt` contains the FCNN configuration and state dictionary. The standalone evaluation CLI currently supports transformers only.
- The underlying trainers may also write `training.pt`, a legacy full-model file. Use the portable transformer export for subsequent CLI runs. Load only trusted model files.

## Repository layout

| Path | Purpose |
|---|---|
| `run.py` | CLI for checks, integration tests, evaluation and training |
| `src/data/` | Datasets, embeddings and model-specific loaders |
| `src/models/` | FCNN and transformer architectures |
| `src/training/` | CLI training logic, training loops and shared utilities |
| `src/evaluation/` | Evaluation runner, metrics, plotting and sequence analysis |
| `src/checkpoint_io.py` | Portable transformer checkpoint loading |
| `checkpoints/` | Published weights and checksum manifests |
| `tests/` | Unit tests, integration workflows and mock data |
| `environment.yml` | Conda dependencies |

## Citation

Gabay, E., & Burstein, D. (2026). [Language-Model-Based Detection of Genetic Editing in Bacteria](https://doi.org/10.64898/2026.09.17.751846). bioRxiv. See [CITATION.cff](CITATION.cff) for machine-readable metadata.

When using the embeddings, also credit Miller, Stern and Burstein, [Deciphering microbial gene function using natural language processing](https://doi.org/10.5281/zenodo.7047944).
