"""Gradio demo: emotion of one utterance from its text + audio, with optional dialogue context.

    python app.py [--ckpt-dir checkpoints] [--share]
"""
import argparse

import spaces  # before torch: on a ZeroGPU Space it sets up CUDA emulation; a no-op elsewhere
import gradio as gr

from inference import Predictor
from meld_lib import EMOTIONS

ROWS = ('Previous utterance 2', 'Previous utterance 1', 'Target utterance', 'Next utterance')
TARGET = ROWS.index('Target utterance')


def build(pred):
    @spaces.GPU(duration=30)
    def run(*vals):
        rows = [(s.strip() or 'Speaker', t.strip(), w) for s, t, w in zip(vals[0::3], vals[1::3], vals[2::3])]
        if not rows[TARGET][1]:
            raise gr.Error('Enter the target utterance text.')
        target = sum(1 for r in rows[:TARGET] if r[1])
        speakers, texts, wavs = zip(*[r for r in rows if r[1]])
        probs, gate = pred.predict(list(speakers), list(texts), *pred.audio_features(wavs), target)
        return ({e: float(p) for e, p in zip(EMOTIONS, probs)},
                f'Fusion gate: **{gate:.2f}** (mix of audio vs text in the fused branch only; '
                'the classifier always also sees the full text features, so this is not audio\'s share of the decision)')

    inputs = []
    with gr.Blocks(title='CUGA-BiLoRA emotion recognition') as demo:
        gr.Markdown('# CUGA-BiLoRA: emotion recognition (MELD, 7 classes)\n'
                    'Fill in the target utterance. Context rows are optional; empty rows are skipped, '
                    'and a row without audio is treated as silence, as in training.')
        for name in ROWS:
            with gr.Group():
                gr.Markdown(f'**{name}**')
                with gr.Row():
                    inputs += [gr.Textbox(label='Speaker', value='Speaker', scale=1),
                               gr.Textbox(label='Text', scale=3),
                               gr.Audio(label='Audio', type='filepath', scale=2)]
        btn = gr.Button('Predict', variant='primary')
        out = gr.Label(label='Emotion', num_top_classes=len(EMOTIONS))
        gate = gr.Markdown()
        btn.click(run, inputs, [out, gate])
    return demo


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt-dir', default='checkpoints', help='folder with cuga_e2_gate_cf_seed*.pt')
    ap.add_argument('--share', action='store_true', help='public gradio.live link (needed on Colab)')
    args = ap.parse_args()
    build(Predictor(args.ckpt_dir)).launch(share=args.share)
