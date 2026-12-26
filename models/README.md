# Pretrained Model Checkpoints

This directory contains portable checkpoints for the transformer models
described in the accompanying research paper.

The checkpoints store model parameters, architecture configuration,
parameter-freezing information, and original checkpoint provenance.

They do not contain optimizer or scheduler state.

## Checkpoint format

The checkpoint dictionary contains the following fields:

- `format_version`
- `model_type`
- `model_config_json` (JSON-encoded architecture configuration)
- `sequence_length`
- `state_dict`
- `frozen_parameter_names`
- `source_filename`
- `source_sha256`

## Verification

The original checkpoints were converted without retraining.
Parameter and buffer equality and output equivalence on artificial
numerical inputs were checked during conversion.

File integrity can be checked from this directory using:

    sha256sum -c SHA256SUMS

Only load checkpoints obtained from trusted sources.

## Benchmark verification

Both portable checkpoints were evaluated on both deduplicated Version 2
test datasets using the repository's documented Conda environment,
CUDA, a batch size of 30, and a classification threshold of 0.5.

All seven evaluation metrics exactly reproduced the previously
recorded results.

| Model | Test dataset | Samples | Accuracy | F1 | AUROC | AUPRC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pretrained | Random | 73,890 | 0.7984 | 0.8260 | 0.8900 | 0.9211 |
| Pretrained | Malicious | 82,696 | 0.7817 | 0.8192 | 0.8755 | 0.9208 |
| Fine-tuned | Random | 73,890 | 0.7077 | 0.7105 | 0.8190 | 0.8683 |
| Fine-tuned | Malicious | 82,696 | 0.8542 | 0.8813 | 0.9311 | 0.9564 |

Datasets: https://doi.org/10.5281/zenodo.25632416

The checkpoint conversion did not involve retraining.
