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

Try it online, no setup: https://huggingface.co/spaces/Hzxon/CUGA-BiLoRA.
It runs on Hugging Face's shared ZeroGPU, which gives each visitor a daily
GPU allowance (about 2 minutes without a Hugging Face login, 5 with one);
a prediction uses a few seconds of it.

The demo runs the single CUGA-BiLoRA model (E2: 67.28% test WF1, 52.66%
Macro-F1), not the 14-model E4-Grand ensemble. To run it yourself, put the
trained checkpoints `cuga_e2_gate_cf_seed{0,1,2}.pt` (12.5 MB each) in
`checkpoints/`. They are in the Space's
[files](https://huggingface.co/spaces/Hzxon/CUGA-BiLoRA/tree/main/checkpoints)
and in `meld_project/checkpoints` on Drive. On first run it also downloads
`roberta-large`, `microsoft/wavlm-large` and
`openai/whisper-large-v3-turbo` (about 4 GB) from Hugging Face.

```bash
pip install -r requirements.txt
python app.py
```

On Colab, mount Drive and run
`python app.py --ckpt-dir /content/drive/MyDrive/meld_project/checkpoints --share`
for a public link.

Each run classifies the target utterance together with up to two previous
and one next utterance, the same context window used in training. A context
row without audio is treated as silence, as Notebook 7 does for missing wavs.

The model always needs text, so a row with audio and an empty Text box
uses a Whisper (`openai/whisper-large-v3-turbo`) transcript of that audio,
shown under the result.
The reported scores use MELD's human transcripts; on 16 MELD test clips,
Whisper transcripts gave the same prediction in 14.

`config/nb7_audio_norm.npz` was rebuilt from the Notebook 7 train features,
since the notebook computes those stats in memory only. To rebuild it:

```bash
python inference.py export-stats /content/drive/MyDrive/meld_project
```

## Data

Datasets, extracted features, checkpoints and results are not in this
repo. The notebooks read them from `MyDrive/meld_project` on Google
Drive; Notebook 1 builds them from the raw MELD data.
