"""Inference for CUGA-BiLoRA (Notebook 7 run E2, the manuscript's proposed model), averaged over its seed checkpoints.

Model classes and preprocessing are copied from Notebook7_CUGA_BiLoRA.ipynb (eval path only),
so the parameter names match the saved `trainable_state` checkpoints.

One-off, where the Notebook 7 train features exist (e.g. Colab with Drive mounted):
    python inference.py export-stats /content/drive/MyDrive/meld_project
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer, WavLMModel

from meld_lib import LayerWeightedSum, build_emo_ctx_inputs, get_device, standardize, stats_rows

STATS_PATH = Path(__file__).parent / 'config' / 'nb7_audio_norm.npz'
TAG = 'cuga_e2_gate_cf'
WAVLM_NAME = 'microsoft/wavlm-large'
WAVLM_LAYERS = (12, 16, 19, 22, 24)
SR, MAX_SAMPLES, MIN_SAMPLES = 16000, int(16000 * 11.8), 400
PAST, FUTURE, MAX_LEN = 2, 1, 256


# ---------------------------------------------------------------- audio features
def load_wav(path):
    """Mono 16 kHz float32, clipped to 11.8 s. A missing file becomes silence, as in training."""
    if not path:
        return np.zeros(MIN_SAMPLES, dtype=np.float32)
    x, sr = sf.read(str(path), dtype='float32')
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    x = x[:MAX_SAMPLES]
    return np.pad(x, (0, max(0, MIN_SAMPLES - len(x))))


def prosody(x):
    frame_len, hop = 400, 160
    x_pad = np.pad(x, (0, max(0, frame_len - len(x))))
    n_frames = 1 + (len(x_pad) - frame_len) // hop
    frames = x_pad[np.arange(frame_len)[None, :] + np.arange(n_frames)[:, None] * hop]
    log_rms = np.log(np.sqrt(np.mean(frames ** 2, axis=1) + 1e-8) + 1e-6)
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
    spec = np.abs(np.fft.rfft(frames * np.hanning(frame_len)[None, :], axis=1)) + 1e-8
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / SR)
    cen = (np.sum(spec * freqs[None, :], axis=1) / np.sum(spec, axis=1)) / 1000.0
    return np.array([log_rms.mean(), log_rms.std(), log_rms.max(), zcr.mean(), zcr.std(),
                     cen.mean(), cen.std(), np.log1p(len(x) / SR)], dtype=np.float32)


@torch.no_grad()
def wavlm_features(wavlm, feat_ext, x, device):
    """[7, 1024]: mean of layers 12/16/19/22/24, then std and max of layer 22."""
    inp = feat_ext([x], sampling_rate=SR, return_tensors='pt').to(device)
    hs = wavlm(**inp).hidden_states
    feats = [hs[li][0].float().mean(0) for li in WAVLM_LAYERS]
    h22 = hs[22][0].float()
    feats += [torch.sqrt(h22.var(0, unbiased=False) + 1e-6), h22.max(0).values]
    return torch.nan_to_num(torch.stack(feats)).cpu().numpy().astype(np.float16)


# ---------------------------------------------------------------- dialogue context
def audio_context(x):
    """x: [n, ...] in dialogue order -> [n, 2, ...] = [current, mean of neighbours in t-2..t+1]."""
    out = np.empty((len(x), 2) + x.shape[1:], dtype=x.dtype)
    for t in range(len(x)):
        win = [j for j in range(max(0, t - PAST), min(len(x), t + FUTURE + 1)) if j != t]
        out[t, 0] = x[t]
        out[t, 1] = x[win].mean(axis=0) if win else x[t]
    return out


def context_channels(w, p, s):
    """One dialogue's raw WavLM/prosody features -> standardised 2-channel context (Notebook 7, cell 6),
    before the second standardisation."""
    w = (w.astype(np.float32) - s['w_mu']) / s['w_sd']
    p = (p.astype(np.float32) - s['p_mu']) / s['p_sd']
    return audio_context(w).astype(np.float16), audio_context(p)


def export_stats(root):
    """Train-only standardisation stats that Notebook 7 computes in memory but never saves."""
    root = Path(root)
    meta = pd.read_csv(root / 'meta' / 'meta_train.csv')
    w = np.load(root / 'features' / 'nb7_wavlm_large_train.npy')
    p = np.load(root / 'features' / 'nb7_prosody_train.npy')
    s = dict(zip(('w_mu', 'w_sd'), stats_rows(w))) | dict(zip(('p_mu', 'p_sd'), stats_rows(p)))
    w2, p2 = np.empty((len(w), 2, 7, 1024), np.float16), np.empty((len(p), 2, 8), np.float32)
    for _, g in meta.sort_values(['Dialogue_ID', 'Utterance_ID']).groupby('Dialogue_ID'):
        idx = g['idx'].to_numpy()
        w2[idx], p2[idx] = context_channels(w[idx], p[idx], s)
    s |= dict(zip(('w2_mu', 'w2_sd'), stats_rows(w2))) | dict(zip(('p2_mu', 'p2_sd'), stats_rows(p2)))
    np.savez_compressed(STATS_PATH, **s)
    print('Saved', STATS_PATH)


# ---------------------------------------------------------------- model (Notebook 7, eval only)
class Audio2ChCleanEncoder(nn.Module):
    def __init__(self, n_layers=5, n_stats=2, d_aud=1024, d_pros=8, d_stat=96, d_pros_emb=32, hid=256, drop=0.30):
        super().__init__()
        self.n_layers = n_layers
        self.lws = LayerWeightedSum(n_layers)
        self.stat_proj = nn.Sequential(nn.Dropout(drop * 0.5), nn.Linear(d_aud, d_stat), nn.LayerNorm(d_stat), nn.GELU())
        self.pros_proj = nn.Sequential(nn.LayerNorm(d_pros), nn.Linear(d_pros, d_pros_emb), nn.GELU())
        self.ch_proj = nn.Sequential(nn.Dropout(drop), nn.Linear((1 + n_stats) * d_stat + d_pros_emb, hid // 2),
                                     nn.LayerNorm(hid // 2), nn.GELU())
        self.ctx_mix = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * (hid // 2), hid), nn.LayerNorm(hid), nn.GELU(),
                                     nn.Dropout(drop))

    def forward(self, aud, pros):
        mid = self.lws(aud[:, :, :self.n_layers, :]).unsqueeze(2)
        a_all = torch.cat([mid, aud[:, :, self.n_layers:, :]], dim=2)
        s = self.stat_proj(a_all).flatten(2)
        ch = self.ch_proj(torch.cat([s, self.pros_proj(pros)], dim=-1)).flatten(1)
        return self.ctx_mix(ch)


def _entropy_norm(p):
    return -(p * (p + 1e-8).log()).sum(-1, keepdim=True) / math.log(p.shape[-1])


def _js_norm(pt, pa):
    m = 0.5 * (pt + pa)
    kl = lambda p: (p * ((p + 1e-8).log() - (m + 1e-8).log())).sum(-1, keepdim=True)
    return (0.5 * (kl(pt) + kl(pa)) / math.log(2.0)).clamp(0.0, 1.0)


class CugaBiLoraClf(nn.Module):
    def __init__(self, base, lora_cfg, n_cls=7, hid=256, use_cuga=True):
        super().__init__()
        self.enc = get_peft_model(base, LoraConfig(r=lora_cfg['r'], lora_alpha=lora_cfg['alpha'],
                                                   lora_dropout=lora_cfg['dropout'],
                                                   target_modules=lora_cfg['targets'], bias='none'))
        H = base.config.hidden_size
        self.use_cuga = use_cuga
        self.t_proj = nn.Sequential(nn.Linear(2 * H, hid), nn.LayerNorm(hid), nn.GELU())
        self.aud_enc = Audio2ChCleanEncoder(hid=hid)
        self.text_head = nn.Linear(hid, n_cls)
        self.aud_head = nn.Linear(hid, n_cls)
        self.gate_feat = nn.Linear(2 * hid, hid)
        if use_cuga:
            self.gate_meta = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, hid))
        self.head = nn.Linear(2 * H + hid, n_cls)

    def forward(self, ids, am, sm, aud, pros, len_norm):
        hs = self.enc(input_ids=ids, attention_mask=am).last_hidden_state
        span = (hs * sm.unsqueeze(-1)).sum(1) / sm.sum(1, keepdim=True).clamp(min=1)
        t_feat = torch.cat([hs[:, 0], span], dim=-1).float()
        t_emb = self.t_proj(t_feat)
        aud_present = (aud.abs().amax(dim=(1, 2, 3)) > 1e-6).float().unsqueeze(-1)
        a_emb = self.aud_enc(aud, pros) * aud_present
        pt, pa = F.softmax(self.text_head(t_emb), -1), F.softmax(self.aud_head(a_emb), -1)
        H_a = torch.where(aud_present > 0.5, _entropy_norm(pa), torch.ones_like(aud_present))
        D_js = torch.where(aud_present > 0.5, _js_norm(pt, pa), torch.zeros_like(aud_present))
        gate_logit = self.gate_feat(torch.cat([t_emb, a_emb], dim=-1))
        if self.use_cuga:
            gate_logit = gate_logit + self.gate_meta(torch.cat([_entropy_norm(pt), H_a, D_js, len_norm[:, None]], -1))
        g = torch.sigmoid(gate_logit)
        logits = self.head(torch.cat([t_feat, g * a_emb + (1.0 - g) * t_emb], dim=-1))
        return logits, g.mean(-1)


# ---------------------------------------------------------------- predictor
class Predictor:
    def __init__(self, ckpt_dir):
        self.device = get_device()
        self.stats = dict(np.load(STATS_PATH))
        ckpts = [torch.load(p, map_location=self.device, weights_only=False)
                 for p in sorted(Path(ckpt_dir).glob(f'{TAG}_seed*.pt'))]
        assert ckpts, f'No {TAG}_seed*.pt in {ckpt_dir}'
        cfg = ckpts[0]['cfg']
        self.tok = AutoTokenizer.from_pretrained(cfg['backbone_name'])
        # One backbone; the seeds differ only in their LoRA + head weights, swapped in per call.
        self.model = CugaBiLoraClf(AutoModel.from_pretrained(cfg['backbone_name']), cfg['lora_cfg'],
                                   use_cuga=cfg['use_cuga']).to(self.device).eval()
        self.params = dict(self.model.named_parameters())
        self.states = [c['state'] for c in ckpts]
        self.feat_ext = AutoFeatureExtractor.from_pretrained(WAVLM_NAME)
        self.wavlm = WavLMModel.from_pretrained(WAVLM_NAME, output_hidden_states=True).to(self.device).eval()
        self.silence = self._features(load_wav(None))

    def _features(self, x):
        return wavlm_features(self.wavlm, self.feat_ext, x, self.device), prosody(x)

    def audio_features(self, wav_paths):
        """Raw WavLM [n, 7, 1024] and prosody [n, 8] features per wav; None is silence, as in training."""
        w, p = zip(*[self._features(load_wav(path)) if path else self.silence for path in wav_paths])
        return np.stack(w), np.stack(p)

    @torch.no_grad()
    def predict(self, speakers, texts, aud_raw, pros_raw, target):
        """Emotion of utterance `target` of one dialogue (utterances in order): probs [7] and mean audio gate."""
        s = self.stats
        w2, p2 = context_channels(aud_raw, pros_raw, s)
        aud = standardize(w2[target:target + 1], s['w2_mu'], s['w2_sd']).astype(np.float32)
        pros = ((p2[target:target + 1] - s['p2_mu']) / s['p2_sd']).astype(np.float32)
        n_words = np.array([len(texts[target].split())], dtype=np.float32)
        len_norm = np.clip(np.log1p(n_words) / math.log(30.0), 0.0, 1.0)
        n = len(texts)
        meta = pd.DataFrame({'Dialogue_ID': 0, 'Utterance_ID': range(n), 'idx': range(n),
                             'Speaker': speakers, 'text': texts})
        ids, (a, b) = build_emo_ctx_inputs(meta, self.tok, PAST, FUTURE, MAX_LEN)[target]
        sm = torch.zeros(1, len(ids))
        sm[0, a:max(b, a + 1)] = 1.0
        batch = [torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.long), sm,
                 torch.from_numpy(aud), torch.from_numpy(pros), torch.from_numpy(len_norm)]
        batch = [t.to(self.device) for t in batch]

        logits, gates = [], []
        for st in self.states:
            for k, v in st.items():
                self.params[k].copy_(v)
            lg, g = self.model(*batch)
            logits.append(lg.float())
            gates.append(g.float())
        probs = F.softmax(torch.stack(logits).mean(0)[0], -1)
        return probs.cpu().numpy(), float(torch.stack(gates).mean())


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'export-stats':
        export_stats(sys.argv[2])
    else:
        sys.exit('usage: python inference.py export-stats <meld_project root>')
