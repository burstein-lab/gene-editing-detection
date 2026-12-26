# Language-Model-Based Detection of Genetic Editing in Bacteria

Code accompanying the preprint **"Language-Model-Based Detection of Genetic Editing in Bacteria"** by Edan Gabay and David Burstein.

[Preprint](https://doi.org/10.64898/2026.09.17.751846) | [Datasets (Version 2)](https://doi.org/10.5281/zenodo.25632416)

## Overview

This project uses a natural language processing approach to detect artificial gene insertions in bacterial genomes. Instead of treating nucleotides or amino acids as tokens, we represent genes as words and short genomic regions as sentences. The model learns to identify inserted genes based on their unnatural genomic context.

## Models

The repository includes two classification models:

- A fully connected neural network used as the baseline model.
- A transformer-encoder classifier used as the final model.

Each sample consists of five consecutive gene-family identifiers, represented using pretrained 300-dimensional gene embeddings. An additional feature is used to represent genes without an available embedding.

The transformer model was trained in two stages:

1. Pre-training on the random gene insertion simulation.
2. Fine-tuning on the malicious gene insertion simulation.

## Installation and Requirements

The original experiments were performed using Python 3.7.16 and PyTorch 1.13.1 with CUDA 11.6.

The main dependencies include:

- PyTorch
- NumPy
- pandas
- SciPy
- scikit-learn
- matplotlib
- seaborn
- gensim
- genomic-embeddings

Weights & Biases is not required. Training progress and evaluation metrics are printed to the terminal, and generated figures are saved locally.

To create the Conda environment, run:

    conda env create -f environment.yml
    conda activate gene-editing-detection

The environment preserves the main package versions used in the original experiments.

GPU execution requires an NVIDIA GPU and a compatible driver. To check CUDA availability, run:

    python -c "import torch; print(torch.cuda.is_available())"


## Quick Start

After installing and activating the Conda environment,
verify the installation using:

    python run.py --check

On a machine with an allocated NVIDIA GPU, the GPU can
also be required explicitly:

    python run.py --check --require-gpu

## Configuration

External embedding paths are configurable through the
`GENE_EMBEDDINGS_PATH` environment variable or an explicit path
argument where supported.

Machine-specific absolute paths should remain outside the source code.

## Pretrained Gene2Vec Embeddings

The models use the pretrained 300-dimensional gene embeddings
published by Miller, Stern, and Burstein in "Deciphering microbial
gene function using natural language processing".

- [Original repository](https://github.com/burstein-lab/genomic-nlp)
- [Embeddings dataset](https://doi.org/10.5281/zenodo.7047944)

Download the `models_and_data.tar.gz` archive from Zenodo and
extract it. The required Gensim model consists of three files:

- `gene2vec_w5_v300_tf24_annotation_extended_2021-10-03.w2v`
- `gene2vec_w5_v300_tf24_annotation_extended_2021-10-03.w2v.trainables.syn1neg.npy`
- `gene2vec_w5_v300_tf24_annotation_extended_2021-10-03.w2v.wv.vectors.npy`

Keep all three files in the same directory.

Configure the embeddings path:

```bash
export GENE_EMBEDDINGS_PATH=/absolute/path/to/gene2vec_w5_v300_tf24_annotation_extended_2021-10-03.w2v
```

The SHA-256 checksums of the original files used in our experiments
are provided in `models/GENE2VEC_SHA256SUMS`.

To verify the downloaded embeddings, run the following from the
repository root:

```bash
REPO_DIR="$(pwd)"
(
    cd "$(dirname "$GENE_EMBEDDINGS_PATH")"
    sha256sum -c "$REPO_DIR/models/GENE2VEC_SHA256SUMS"
)
```

## Data Availability

The datasets used in this study are available on Zenodo.

- [Dataset record (Version 2)](https://zenodo.org/records/25632416)
- [DOI: 10.5281/zenodo.25632416](https://doi.org/10.5281/zenodo.25632416)

The following files are available in Version 2:

| Dataset | Filename | Number of samples |
| --- | --- | ---: |
| Random gene insertion – training | `random_insertion_train.tsv` | 81,953,264 |
| Random gene insertion – test | `random_insertion_test.tsv` | 73,890 |
| Malicious gene insertion – training | `malicious_insertion_train.tsv` | 27,264,536 |
| Malicious gene insertion – test | `malicious_insertion_test.tsv` | 82,696 |

Version 2 retains the original training datasets and includes updated test
datasets from which exact gene-context overlaps with either training dataset
were removed. Verification confirmed that no exact train-test gene-context
overlaps remain.

Version 1 is restricted. Version 2 is the dataset version associated
with the updated benchmark results.

## Evaluation

The evaluation code reports:

- Accuracy
- Loss
- Precision
- Recall
- F1 score
- Area under the receiver operating characteristic curve (AUROC)
- Area under the precision-recall curve (AUPRC)

It also generates ROC curves, precision-recall curves, prediction histograms, and confusion matrices.

## Reproducing the Transformer Benchmark Results

The pretrained and fine-tuned transformer checkpoints are available
in the `models/` directory.

| Checkpoint | Training |
| --- | --- |
| `transformer_random_insertion.pt` | Random gene insertion |
| `transformer_malicious_insertion_finetuned.pt` | Random gene insertion followed by fine-tuning on malicious gene insertion |

Verify checkpoint integrity:

```bash
(cd models && sha256sum -c SHA256SUMS)
```

Download the two test datasets from Version 2 of the dataset record
and configure their location:

```bash
DATA_DIR=/path/to/datasets
```

After configuring `GENE_EMBEDDINGS_PATH`, use the following commands
to reproduce the transformer evaluations.

### Pretrained transformer on random insertions

```bash
python run.py --evaluate --device cuda \
    --checkpoint models/transformer_random_insertion.pt \
    --test-data "$DATA_DIR/random_insertion_test.tsv" \
    --embeddings "$GENE_EMBEDDINGS_PATH" \
    --output-dir results/pretrained_on_random \
    --batch-size 30 --num-workers 0
```

### Pretrained transformer on malicious insertions

```bash
python run.py --evaluate --device cuda \
    --checkpoint models/transformer_random_insertion.pt \
    --test-data "$DATA_DIR/malicious_insertion_test.tsv" \
    --embeddings "$GENE_EMBEDDINGS_PATH" \
    --output-dir results/pretrained_on_malicious \
    --batch-size 30 --num-workers 0
```

### Fine-tuned transformer on random insertions

```bash
python run.py --evaluate --device cuda \
    --checkpoint models/transformer_malicious_insertion_finetuned.pt \
    --test-data "$DATA_DIR/random_insertion_test.tsv" \
    --embeddings "$GENE_EMBEDDINGS_PATH" \
    --output-dir results/finetuned_on_random \
    --batch-size 30 --num-workers 0
```

### Fine-tuned transformer on malicious insertions

```bash
python run.py --evaluate --device cuda \
    --checkpoint models/transformer_malicious_insertion_finetuned.pt \
    --test-data "$DATA_DIR/malicious_insertion_test.tsv" \
    --embeddings "$GENE_EMBEDDINGS_PATH" \
    --output-dir results/finetuned_on_malicious \
    --batch-size 30 --num-workers 0
```

### Expected Results

All four evaluations were reproduced using the published checkpoints
and command-line evaluation interface, matching all seven original
evaluation metrics exactly in the verified CUDA environment.

| Model | Test dataset | Accuracy | F1 | AUROC | AUPRC |
| --- | --- | ---: | ---: | ---: | ---: |
| Pretrained | Random | 0.7984 | 0.8260 | 0.8900 | 0.9211 |
| Pretrained | Malicious | 0.7817 | 0.8192 | 0.8755 | 0.9208 |
| Fine-tuned | Random | 0.7077 | 0.7105 | 0.8190 | 0.8683 |
| Fine-tuned | Malicious | 0.8542 | 0.8813 | 0.9311 | 0.9564 |

All evaluations use a classification threshold of 0.5.
Minor numerical differences may occur across different hardware
and software environments.

## Repository Structure

| File | Description |
| --- | --- |
| `gene_editing_detection/data/dataset.py` | Dataset handling and gene embedding representations |
| `gene_editing_detection/data/fcnn_dataset.py` | FCNN data loading |
| `gene_editing_detection/data/transformer_dataset.py` | Transformer data loading |
| `gene_editing_detection/models/fcnn.py` | Fully connected baseline architecture |
| `gene_editing_detection/training/fcnn_trainer.py` | Fully connected baseline training |
| `gene_editing_detection/training/utils.py` | Shared training utilities |
| `gene_editing_detection/evaluation/fcnn_metrics.py` | Fully connected baseline evaluation |
| `gene_editing_detection/evaluation/plots.py` | Shared evaluation plots |
| `gene_editing_detection/models/transformer.py` | Transformer architecture |
| `gene_editing_detection/training/transformer_trainer.py` | Transformer training pipeline |
| `gene_editing_detection/evaluation/transformer_metrics.py` | Transformer evaluation |
| `gene_editing_detection/evaluation/sequence_analysis.py` | Sequence-level analysis |
| `run.py` | Command-line interface for installation checks, integration tests and model evaluation |
| `gene_editing_detection/checkpoint_io.py` | Portable checkpoint loading |
| `gene_editing_detection/evaluation/runner.py` | Evaluation of pretrained transformer checkpoints |
| `models/` | Published transformer checkpoints and checksum manifests |
| `tests/integration/` | End-to-end workflow tests |
| `environment.yml` | Conda environment specification |
| `tests/test_imports.py` | Runtime module import tests |
| `tests/test_configuration.py` | Path configuration tests |
| `tests/test_source.py` | Source-code validation tests |
| `CITATION.cff` | Citation metadata |

## Tests

Run the source-code validation tests using:

    python -m unittest discover -s tests -v

These tests verify Python syntax, the absence of W&B imports, successful module imports, and path configuration behavior. They require the installed environment but do not require a GPU or research data.


## Integration Tests

The repository includes artificial datasets and integration tests that
verify data loading, model training, evaluation, checkpoint saving and
loading, and plot generation.

Each training stage is tested using two epochs and small mock datasets.
These tests validate software functionality, not predictive performance.
Artificial embeddings are used, so no external embeddings or research
datasets are required.

Run the integration tests on CPU:

    python run.py --integration-test --device cpu

Run the same integration tests on an NVIDIA GPU:

    python run.py --integration-test --device cuda

Both CPU and GPU integration tests were successfully validated using
the Conda environment provided in this repository.


## Citation

If you use this code, please cite:

Gabay, E., & Burstein, D. (2026). Language-Model-Based Detection of Genetic Editing in Bacteria. bioRxiv.

https://doi.org/10.64898/2026.09.17.751846
