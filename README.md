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
- `inference.py`: CUGA-BiLoRA inference (Notebook 7 run E2, the proposed
  model in the manuscript), averaged over its 3 seeds
- `app.py`: Gradio demo
- `config/`: preprocessing and sequence settings, feature fingerprints,
  and `nb7_audio_norm.npz` (train-only audio normalisation stats)
- `docs/`: research context notes

## Demo

The demo runs the single CUGA-BiLoRA model (E2: 67.28% test WF1, 52.66%
Macro-F1), not the 14-model E4-Grand ensemble. It needs the trained
checkpoints `cuga_e2_gate_cf_seed{0,1,2}.pt` (12.5 MB each) from
`meld_project/checkpoints` on Drive. On first run it also downloads
`roberta-large` and `microsoft/wavlm-large` (about 2.5 GB) from Hugging
Face.

```bash
pip install -r requirements.txt
python app.py --ckpt-dir /content/drive/MyDrive/meld_project/checkpoints --share
```

On Colab, mount Drive first and keep `--share` for a public link. Locally,
copy the three checkpoints into a folder and pass that folder instead.

Each run classifies the target utterance together with up to two previous
and one next utterance, the same context window used in training. A context
row without audio is treated as silence, as Notebook 7 does for missing wavs.

`config/nb7_audio_norm.npz` was rebuilt from the Notebook 7 train features,
since the notebook computes those stats in memory only. To rebuild it:

```bash
python inference.py export-stats /content/drive/MyDrive/meld_project
```

## Data

Datasets, extracted features, checkpoints and results are not in this
repo. The notebooks read them from `MyDrive/meld_project` on Google
Drive; Notebook 1 builds them from the raw MELD data.
