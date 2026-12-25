# Language-Model-Based Detection of Genetic Editing in Bacteria

Code accompanying the preprint **"Language-Model-Based Detection of Genetic Editing in Bacteria"** by Edan Gabay and David Burstein.

[Preprint](https://doi.org/10.64898/2026.09.17.751846) | [Datasets](https://doi.org/10.5281/zenodo.24988250)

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


## Data Availability

The datasets associated with the preprint are available on [Zenodo](https://doi.org/10.5281/zenodo.24988250).

Updated evaluation datasets and their associated performance results will be documented following completion of the train-test overlap analysis.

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
| `tests/test_source.py` | Source-code validation tests |
| `CITATION.cff` | Citation metadata |

## Tests

Run the source-code validation tests using:

    python -m unittest discover -s tests -v

These tests verify Python syntax and the absence of W&B imports. They do not require a GPU or research data.

## Citation

If you use this code, please cite:

Gabay, E., & Burstein, D. (2026). Language-Model-Based Detection of Genetic Editing in Bacteria. bioRxiv.

https://doi.org/10.64898/2026.09.17.751846
