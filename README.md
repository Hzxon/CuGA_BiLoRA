# CUGA-BiLoRA: Multimodal Emotion Recognition on MELD

Code for audio + text emotion classification on the MELD dataset,
ending in the CUGA-BiLoRA model.

## Layout

- `meld_lib.py`: shared code used by the notebooks
- `notebooks/`: the pipeline, run in order on Google Colab
  1. Data and feature extraction (RoBERTa-large, wav2vec2-base)
  2. Baselines
  3. Cross-modal fusion (CMT)
  4. Dialog context
  5. LoRA text and bimodal ensembles (v1-v3)
  6. Explainability (XAI)
  7. CUGA-BiLoRA
  8. Verification
- `config/`: preprocessing and sequence settings, feature fingerprints
- `docs/`: research context notes

## Data

Datasets, extracted features, checkpoints and results are not in this
repo. The notebooks read them from `MyDrive/meld_project` on Google
Drive; Notebook 1 builds them from the raw MELD data.
