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
- Precision
- Recall
- F1 score
- Area under the receiver operating characteristic curve (AUROC)
- Area under the precision-recall curve (AUPRC)

It also generates ROC curves, precision-recall curves, prediction histograms, and confusion matrices.

## Repository Structure

| File | Description |
| --- | --- |
| `dataset_genetic_editing_detection.py` | Dataset handling and gene embedding representations |
| `transformer_dataset_w2v_embeddings.py` | Transformer data loading |
| `classification_nn_genetic_editing_detection.py` | Fully connected baseline and shared evaluation functions |
| `genomic_transformer_genetic_editing_detection.py` | Transformer architecture and training pipeline |
| `genomic_transformer_evaluations_genetic_editing_detection.py` | Transformer evaluation |
| `run.py` | Software installation verification |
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

    python -m unittest discover -s tests/integration -v

Run the same integration tests on an NVIDIA GPU:

    GENE_EDITING_TEST_DEVICE=cuda python -m unittest discover -s tests/integration -v

Both CPU and GPU integration tests were successfully validated using
the Conda environment provided in this repository.


## Citation

If you use this code, please cite:

Gabay, E., & Burstein, D. (2026). Language-Model-Based Detection of Genetic Editing in Bacteria. bioRxiv.

https://doi.org/10.64898/2026.09.17.751846
