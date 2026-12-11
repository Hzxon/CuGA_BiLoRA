"""meld_lib.py - kode bersama untuk Notebook 2-4 (klasifikasi emosi MELD, audio + teks).

Seluruh fitur dibaca dari ROOT (default: MyDrive/meld_project) hasil Notebook 1:
  meta/meta_{split}.csv
  features/text_{split}.npy                [N, 4096]        float16  (token <s>, 4 layer terakhir RoBERTa-large)
  features/audio_{split}.npy               [N, 13, 768]     float16  (mean-pool waktu per layer wav2vec2-base)
  features/text_tok_{split}.npy            [T_total, 4096]  float16  (semua token, ragged)
  features/text_tok_{split}_offsets.npy    [N+1]            int64
  features/audio_frm_{split}.npy           [F_total, nL, 768] float16 (frame wav2vec2, layer terpilih, ragged)
  features/audio_frm_{split}_offsets.npy   [N+1]            int64

Versi Notebook 4 (dioptimasi): menambah
  * fitur multi-statistik per ujaran (cls/mean/max/min token teks; mean layer 5-9 + max/min/std frame audio layer 6 & 9)
  * DialogDataset dengan relasi pembicara (spk) dan indeks ujaran (idx)
  * DialogNet (konteks dialog, atensi relasi-pembicara, co-attention, gerbang) + DialogCriterion (CE + SupCon + L_mar + polaritas Mikels)
  * logging per-epoch lengkap (metrik + waktu), penyimpanan logit dev/test, kalibrasi bias logit dan ensemble yang di-fit di DEV saja
  * fungsi plot untuk suite visualisasi akhir
Fungsi/kelas Notebook 2-3 (load_utt_data, load_token_data, UttModel, TokenPooledConcat, CMT) tidak diubah.
"""
import json
import math
import os
import re
import hashlib
import random
import time
import copy
import glob
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path('/content/drive/MyDrive/meld_project')
SPLITS = ['train', 'dev', 'test']
EMOTIONS = ['neutral', 'surprise', 'fear', 'sadness', 'joy', 'disgust', 'anger']
NUM_CLASSES = len(EMOTIONS)
STD_FLOOR = 1e-3  # lantai simpangan baku saat standardisasi fitur (hanya statistik train)


# ----------------------------------------------------------------------------
# Umum
# ----------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def feat_path(name):
    return ROOT / 'features' / name


def load_meta(split):
    m = pd.read_csv(ROOT / 'meta' / f'meta_{split}.csv')
    assert (m['idx'].to_numpy() == np.arange(len(m))).all(), f'{split}: kolom idx tidak berurutan'
    return m


def stats_rows(arr, max_elems=20_000_000):
    """Mean dan std per-fitur sepanjang sumbu 0 (dihitung bertahap, float64)."""
    n = arr.shape[0]
    row_elems = int(np.prod(arr.shape[1:])) if arr.ndim > 1 else 1
    chunk = max(1, int(max_elems // max(row_elems, 1)))
    s = ss = None
    for i in range(0, n, chunk):
        x = np.asarray(arr[i:i + chunk], dtype=np.float64)
        if s is None:
            s, ss = x.sum(0), (x ** 2).sum(0)
        else:
            s += x.sum(0)
            ss += (x ** 2).sum(0)
    mean = s / n
    var = np.maximum(ss / n - mean ** 2, 0.0)
    std = np.maximum(np.sqrt(var), STD_FLOOR)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(arr, mean, std, inplace=False, chunk_rows=2048):
    """Standardisasi bertahap -> float16 di RAM. inplace=True mengubah arr (harus ndarray float16 yang bisa ditulis)."""
    out = arr if inplace else np.empty(arr.shape, dtype=np.float16)
    for i in range(0, arr.shape[0], chunk_rows):
        x = np.asarray(arr[i:i + chunk_rows], dtype=np.float32)
        out[i:i + chunk_rows] = ((x - mean) / std).astype(np.float16)
    return out


def class_weights_from_train(labels):
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    w = counts.sum() / (NUM_CLASSES * np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# ----------------------------------------------------------------------------
# Data tingkat ujaran (Notebook 2)
# ----------------------------------------------------------------------------
class UttDataset(Dataset):
    def __init__(self, text, audio, y):
        self.text, self.audio, self.y = text, audio, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {'text': self.text[i], 'audio': self.audio[i], 'y': self.y[i]}


def load_utt_data():
    """Return dict split -> (text [N,4096] f16, audio [N,13,768] f16, y [N] int64); standardisasi dari TRAIN saja."""
    raw, meta = {}, {}
    for s in SPLITS:
        meta[s] = load_meta(s)
        t = np.load(feat_path(f'text_{s}.npy'), mmap_mode='r')
        a = np.load(feat_path(f'audio_{s}.npy'), mmap_mode='r')
        assert len(meta[s]) == len(t) == len(a), (s, len(meta[s]), len(t), len(a))
        raw[s] = (t, a)
    t_mean, t_std = stats_rows(raw['train'][0])
    a_mean, a_std = stats_rows(raw['train'][1])
    out = {}
    for s in SPLITS:
        t = torch.from_numpy(standardize(raw[s][0], t_mean, t_std))
        a = torch.from_numpy(standardize(raw[s][1], a_mean, a_std))
        y = torch.from_numpy(meta[s]['label'].to_numpy().astype(np.int64))
        out[s] = (t, a, y)
    return out, meta


def make_utt_loaders(data, batch_size=32, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    ds = {s: UttDataset(*data[s]) for s in SPLITS}
    return (DataLoader(ds['train'], batch_size=batch_size, shuffle=True, generator=g),
            DataLoader(ds['dev'], batch_size=256, shuffle=False),
            DataLoader(ds['test'], batch_size=256, shuffle=False))


# ----------------------------------------------------------------------------
# Data tingkat token/frame (Notebook 3)
# ----------------------------------------------------------------------------
def load_ragged(prefix, split, layer_ids=None, to_ram=False):
    """Muat array ragged + offsets.

    layer_ids : posisi pada sumbu layer (hanya audio frame); hasilnya selalu salinan di RAM.
    to_ram    : True -> salin ke RAM (bisa diubah di tempat); False -> memmap hanya-baca.
    """
    data = np.load(feat_path(f'{prefix}_{split}.npy'), mmap_mode='r')
    off = np.load(feat_path(f'{prefix}_{split}_offsets.npy'))
    assert off[0] == 0 and off[-1] == data.shape[0], (prefix, split, off[-1], data.shape)
    if layer_ids is None:
        return (np.array(data) if to_ram else data), off
    layer_ids = list(layer_ids)
    out = np.empty((data.shape[0], len(layer_ids)) + data.shape[2:], dtype=data.dtype)
    for i in range(0, data.shape[0], 20000):
        out[i:i + 20000] = data[i:i + 20000][:, layer_ids]
    return out, off


class TokenDataset(Dataset):
    """Satu item = token teks [Lt,4096] + frame audio [La,nL,768] (sudah distandardisasi), label."""

    def __init__(self, text, t_off, aud, a_off, y):
        self.text, self.t_off = torch.from_numpy(text), t_off
        self.aud, self.a_off = torch.from_numpy(aud), a_off
        self.y = y
        assert len(t_off) == len(a_off) == len(y) + 1

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {'text': self.text[self.t_off[i]:self.t_off[i + 1]],
                'aud': self.aud[self.a_off[i]:self.a_off[i + 1]],
                'y': self.y[i]}


def collate_tokens(batch):
    text = pad_sequence([b['text'] for b in batch], batch_first=True)
    aud = pad_sequence([b['aud'] for b in batch], batch_first=True)
    tl = torch.tensor([len(b['text']) for b in batch])
    al = torch.tensor([len(b['aud']) for b in batch])
    return {'text': text, 'tmask': torch.arange(text.shape[1])[None] < tl[:, None],
            'aud': aud, 'amask': torch.arange(aud.shape[1])[None] < al[:, None],
            'y': torch.stack([b['y'] for b in batch])}


def load_token_data(layer_ids=None):
    """Return dict split -> (text, t_off, aud, a_off, y); statistik standardisasi dari TRAIN saja."""
    meta = {s: load_meta(s) for s in SPLITS}
    out, stats = {}, None
    for s in SPLITS:  # 'train' pertama: statistik hanya dari train; audio distandardisasi di tempat (hemat RAM)
        t, t_off = load_ragged('text_tok', s)
        a, a_off = load_ragged('audio_frm', s, layer_ids, to_ram=True)
        assert len(t_off) == len(a_off) == len(meta[s]) + 1, (s, len(t_off), len(a_off), len(meta[s]))
        if stats is None:
            stats = stats_rows(t) + stats_rows(a)  # (t_mean, t_std, a_mean, a_std); a: [nL, 768]
        t_mean, t_std, a_mean, a_std = stats
        t = standardize(t, t_mean, t_std)
        standardize(a, a_mean, a_std, inplace=True)
        y = torch.from_numpy(meta[s]['label'].to_numpy().astype(np.int64))
        out[s] = (t, t_off, a, a_off, y)
    return out, meta


def make_token_loaders(data, batch_size=32, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    ds = {s: TokenDataset(*data[s]) for s in SPLITS}
    return (DataLoader(ds['train'], batch_size=batch_size, shuffle=True, generator=g, collate_fn=collate_tokens),
            DataLoader(ds['dev'], batch_size=64, shuffle=False, collate_fn=collate_tokens),
            DataLoader(ds['test'], batch_size=64, shuffle=False, collate_fn=collate_tokens))




def class_weights_power(labels, gamma=0.15):
    """Bobot kelas lembut w_c = (N / n_c)^gamma, dinormalkan ke rata-rata 1. gamma=0 -> seragam; gamma=1 -> 'cw' Notebook 2 (terlalu ekstrem)."""
    counts = np.bincount(np.asarray(labels), minlength=NUM_CLASSES).astype(np.float64)
    w = (counts.sum() / np.maximum(counts, 1)) ** gamma
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# ----------------------------------------------------------------------------
# Data tingkat dialog (Notebook 4): urutan ujaran per Dialogue_ID, urut Utterance_ID
# ----------------------------------------------------------------------------
class DialogDataset(Dataset):
    """Satu item = satu dialog. text/audio boleh berbentuk apa saja di sumbu fitur ([N,...]).

    Selain text/audio/y, tiap item membawa:
      spk : id pembicara lokal per dialog (0,1,2,...) untuk relasi pembicara-sama / lawan-bicara
      idx : indeks ujaran global (baris pada meta_{split}.csv), agar logit dapat dikembalikan ke urutan asli
    """

    def __init__(self, text, audio, y, meta):
        self.text, self.audio, self.y = text, audio, y
        order = meta.sort_values(['Dialogue_ID', 'Utterance_ID'])
        self.groups, self.spks = [], []
        for _, g in order.groupby('Dialogue_ID', sort=True):
            self.groups.append(torch.tensor(g['idx'].to_numpy(), dtype=torch.long))
            _, inv = np.unique(g['Speaker'].to_numpy().astype(str), return_inverse=True)
            self.spks.append(torch.from_numpy(np.asarray(inv, dtype=np.int64).reshape(-1)))

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        ix = self.groups[i]
        return {'text': self.text[ix], 'audio': self.audio[ix], 'y': self.y[ix], 'spk': self.spks[i], 'idx': ix}


def collate_dialogs(batch):
    text = pad_sequence([b['text'] for b in batch], batch_first=True)
    audio = pad_sequence([b['audio'] for b in batch], batch_first=True)
    y = pad_sequence([b['y'] for b in batch], batch_first=True, padding_value=0)
    spk = pad_sequence([b['spk'] for b in batch], batch_first=True, padding_value=-1)
    idx = pad_sequence([b['idx'] for b in batch], batch_first=True, padding_value=-1)
    lens = torch.tensor([len(b['y']) for b in batch])
    return {'text': text, 'audio': audio, 'y': y, 'spk': spk, 'idx': idx,
            'mask': torch.arange(text.shape[1])[None] < lens[:, None]}


def make_dialog_loaders(data, meta, batch_size=16, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    ds = {s: DialogDataset(*data[s], meta[s]) for s in SPLITS}
    return (DataLoader(ds['train'], batch_size=batch_size, shuffle=True, generator=g, collate_fn=collate_dialogs),
            DataLoader(ds['dev'], batch_size=32, shuffle=False, collate_fn=collate_dialogs),
            DataLoader(ds['test'], batch_size=32, shuffle=False, collate_fn=collate_dialogs))


# ----------------------------------------------------------------------------
# Racikan 1: fitur multi-statistik per ujaran dari sekuens token/frame (di-cache ke Drive)
# ----------------------------------------------------------------------------
FRAME_LAYER_ORDER = (6, 9, 12)        # urutan layer pada sumbu-1 audio_frm_{split}.npy (Notebook 1)
MS_AUDIO_MID = (5, 6, 7, 8, 9)        # layer wav2vec2 (dari audio_{split}.npy, 13 layer) yang dipakai
MS_FRAME_LAYERS = (6, 9)              # layer frame yang diringkas dengan max/min/std
MS_TEXT_NAMES = ('cls', 'mean', 'max', 'min')
# urutan sumbu statistik audio setelah MS_AUDIO_MID: max(L6), max(L9), min(L6), min(L9), std(L6), std(L9)
N_AUDIO_STATS = 3 * len(MS_FRAME_LAYERS)


def ms_paths(split):
    return feat_path(f'nb4_ms_text_{split}.npy'), feat_path(f'nb4_ms_audio_{split}.npy')


def _atomic_save_npy(path, arr):
    path = Path(path)
    tmp = path.with_suffix('.npy.tmp')
    with open(tmp, 'wb') as f:
        np.save(f, arr)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def build_multistat_features(split, force=False, chunk_utts=256, frame_layers=FRAME_LAYER_ORDER, verbose=True):
    """Bangun & cache:
      nb4_ms_text_{split}.npy  [N, 4, 4096] f16 : (<s>, mean, max, min) atas token RoBERTa (4 layer terakhir)
      nb4_ms_audio_{split}.npy [N, 5+6, 768] f16: mean layer 5..9 | max,min,std frame layer 6 & 9
    Standardisasi TIDAK dilakukan di sini (dilakukan dari statistik train di load_dialog_features).
    """
    tp, ap = ms_paths(split)
    if tp.exists() and ap.exists() and not force:
        return tp, ap
    t0 = time.time()
    meta = load_meta(split)
    n = len(meta)
    cls = np.load(feat_path(f'text_{split}.npy'), mmap_mode='r')
    tok = np.load(feat_path(f'text_tok_{split}.npy'), mmap_mode='r')
    toff = np.load(feat_path(f'text_tok_{split}_offsets.npy'))
    frm = np.load(feat_path(f'audio_frm_{split}.npy'), mmap_mode='r')
    aoff = np.load(feat_path(f'audio_frm_{split}_offsets.npy'))
    mid = np.load(feat_path(f'audio_{split}.npy'), mmap_mode='r')
    assert len(cls) == len(mid) == n and len(toff) == len(aoff) == n + 1, (split, n, len(cls), len(mid), len(toff), len(aoff))
    assert toff[0] == 0 and toff[-1] == tok.shape[0] and aoff[0] == 0 and aoff[-1] == frm.shape[0]
    pos = [list(frame_layers).index(l) for l in MS_FRAME_LAYERS]
    nl = len(MS_FRAME_LAYERS)
    n_mid = len(MS_AUDIO_MID)
    text_out = np.empty((n, 4, cls.shape[1]), dtype=np.float16)
    audio_out = np.empty((n, n_mid + 3 * nl, mid.shape[2]), dtype=np.float16)
    audio_out[:, :n_mid] = np.asarray(mid[:, list(MS_AUDIO_MID)], dtype=np.float16)
    text_out[:, 0] = np.asarray(cls, dtype=np.float16)
    for i0 in range(0, n, chunk_utts):
        i1 = min(n, i0 + chunk_utts)
        tb = np.asarray(tok[toff[i0]:toff[i1]], dtype=np.float32)
        fb = np.asarray(frm[aoff[i0]:aoff[i1]][:, pos], dtype=np.float32)          # [Fb, nl, 768]
        for i in range(i0, i1):
            ts = tb[toff[i] - toff[i0]:toff[i + 1] - toff[i0]]
            assert len(ts) > 0, f'{split}: ujaran {i} tanpa token'
            text_out[i, 1] = ts.mean(0)
            text_out[i, 2] = ts.max(0)
            text_out[i, 3] = ts.min(0)
            fs = fb[aoff[i] - aoff[i0]:aoff[i + 1] - aoff[i0]]                        # [F, nl, 768]
            assert len(fs) > 0, f'{split}: ujaran {i} tanpa frame audio'
            audio_out[i, n_mid:n_mid + nl] = fs.max(0)
            audio_out[i, n_mid + nl:n_mid + 2 * nl] = fs.min(0)
            audio_out[i, n_mid + 2 * nl:] = fs.std(0)
        if verbose and ((i0 // chunk_utts) % 10 == 0 or i1 == n):
            print(f'  [multistat {split}] {i1}/{n} ujaran ({time.time() - t0:.0f}s)')
    _atomic_save_npy(tp, text_out)
    _atomic_save_npy(ap, audio_out)
    if verbose:
        print(f'  [multistat {split}] selesai -> {tp.name} {text_out.shape}, {ap.name} {audio_out.shape} ({time.time() - t0:.0f}s)')
    return tp, ap


def emo_ctx_path(split):
    return feat_path(f'text_emo_ctx_{split}.npy')


def load_dialog_features(use_emo_ctx=False, verbose=True):
    """Return (data, meta): data[split] = (text [N,S,4096] f16, audio [N,K,768] f16, y [N]) distandardisasi (statistik TRAIN saja).

    S = 4 (cls,mean,max,min) [+2 bila use_emo_ctx: <s> dan rata-rata span ujaran target dari teks berkonteks-pembicara];
    K = 5 (mean layer 5..9) + 6 (max/min/std frame layer 6 & 9).
    """
    meta = {s: load_meta(s) for s in SPLITS}
    raw = {}
    for s in SPLITS:
        tp, ap = build_multistat_features(s, verbose=verbose)
        t = np.load(tp)
        a = np.load(ap)
        if use_emo_ctx:
            e = np.load(emo_ctx_path(s))
            assert e.shape[0] == t.shape[0], (s, e.shape, t.shape)
            t = np.concatenate([t, e.astype(np.float16)], axis=1)
        assert len(meta[s]) == len(t) == len(a), (s, len(meta[s]), len(t), len(a))
        raw[s] = (t, a)
    t_mean, t_std = stats_rows(raw['train'][0])
    a_mean, a_std = stats_rows(raw['train'][1])
    out = {}
    for s in SPLITS:
        t = torch.from_numpy(standardize(raw[s][0], t_mean, t_std))
        a = torch.from_numpy(standardize(raw[s][1], a_mean, a_std))
        y = torch.from_numpy(meta[s]['label'].to_numpy().astype(np.int64))
        out[s] = (t, a, y)
    return out, meta


# ----------------------------------------------------------------------------
# Racikan 5: ekstraksi teks berkonteks-pembicara ala EmoBERTa (dijalankan sekali, di-cache)
# ----------------------------------------------------------------------------
def build_emo_ctx_inputs(meta, tokenizer, past=2, future=1, max_len=512):
    """Untuk tiap ujaran t:  <s> [S_{t-p}: u ... S_{t-1}: u] </s></s> S_t: u_t </s></s> [S_{t+1}: u ...] </s>
    Return list (urut idx) berisi (ids, (a, b)) dengan [a, b) = span token ujaran target (termasuk nama pembicara).
    Konteks hanya dari dialog yang sama. Bila melebihi max_len, konteks terjauh dibuang dulu."""
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    items = [None] * len(meta)
    order = meta.sort_values(['Dialogue_ID', 'Utterance_ID'])
    for _, g in order.groupby('Dialogue_ID', sort=True):
        idxs = g['idx'].to_numpy()
        spk, txt = g['Speaker'].to_numpy(), g['text'].to_numpy()
        segs = [tokenizer.encode(f' {s}: {t}', add_special_tokens=False) for s, t in zip(spk, txt)]
        for t in range(len(idxs)):
            p, f = past, future
            while True:
                prev = segs[max(0, t - p):t]
                nxt = segs[t + 1:t + 1 + f]
                ids = [bos]
                for sg in prev:
                    ids += sg
                if prev:
                    ids += [eos, eos]
                a = len(ids)
                ids += segs[t]
                b = len(ids)
                if nxt:
                    ids += [eos, eos]
                    for sg in nxt:
                        ids += sg
                ids += [eos]
                if len(ids) <= max_len or (p == 0 and f == 0):
                    break
                if p >= f and p > 0:
                    p -= 1
                else:
                    f -= 1
            if len(ids) > max_len:            # ujaran target sendiri terlalu panjang: potong
                ids = ids[:max_len - 1] + [eos]
                b = min(b, max_len - 1)
                a = min(a, b)
            items[int(idxs[t])] = (ids, (a, b))
    return items


def extract_emo_context_features(model_name='roberta-large', past=2, future=1, batch_size=32, max_len=512,
                                 device=None, force=False):
    """Ekstrak text_emo_ctx_{split}.npy [N, 2, 4096] f16 : [0] = <s>, [1] = rata-rata token span ujaran target;
    masing-masing konkatenasi 4 hidden layer terakhir roberta-large beku (4 x 1024). ~beberapa menit di T4."""
    from transformers import AutoTokenizer, AutoModel
    device = device or get_device()
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).to(device).eval()
    if device.type == 'cuda':
        mdl = mdl.half()
    for s in SPLITS:
        path = emo_ctx_path(s)
        if path.exists() and not force:
            print(f'[emo_ctx {s}] sudah ada, dilewati')
            continue
        t0 = time.time()
        meta = load_meta(s)
        items = build_emo_ctx_inputs(meta, tok, past, future, max_len)
        out = np.empty((len(items), 2, 4 * mdl.config.hidden_size), dtype=np.float16)
        order = np.argsort([len(it[0]) for it in items])
        with torch.no_grad():
            for k in range(0, len(order), batch_size):
                bi = order[k:k + batch_size]
                L_ = max(len(items[i][0]) for i in bi)
                ids = torch.full((len(bi), L_), tok.pad_token_id, dtype=torch.long)
                am = torch.zeros((len(bi), L_), dtype=torch.long)
                for r, i in enumerate(bi):
                    n_ = len(items[i][0])
                    ids[r, :n_] = torch.tensor(items[i][0])
                    am[r, :n_] = 1
                hs = mdl(input_ids=ids.to(device), attention_mask=am.to(device), output_hidden_states=True).hidden_states[-4:]
                for r, i in enumerate(bi):
                    a, b = items[i][1]
                    out[i, 0] = torch.cat([h[r, 0] for h in hs], -1).float().cpu().numpy().astype(np.float16)
                    out[i, 1] = torch.cat([h[r, a:max(b, a + 1)].float().mean(0) for h in hs], -1).cpu().numpy().astype(np.float16)
        _atomic_save_npy(path, out)
        print(f'[emo_ctx {s}] {out.shape} disimpan ({time.time() - t0:.0f}s)')
    del mdl
    if device.type == 'cuda':
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# Modul model
# ----------------------------------------------------------------------------
class LayerWeightedSum(nn.Module):
    """Jumlah berbobot (softmax, dapat dilatih) antar-layer. x: [..., n_layers, d] -> [..., d]."""

    def __init__(self, n_layers):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_layers))

    def forward(self, x):
        w = torch.softmax(self.w, dim=0)
        return (x * w.view(*([1] * (x.dim() - 2)), -1, 1)).sum(dim=-2)

    def weights(self):
        return torch.softmax(self.w.detach().cpu(), dim=0).numpy()


def masked_mean(x, mask):
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


def masked_max(x, mask):
    return x.masked_fill(~mask.unsqueeze(-1), float('-inf')).max(dim=1).values


def masked_min(x, mask):
    return x.masked_fill(~mask.unsqueeze(-1), float('inf')).min(dim=1).values


def run_gru(gru, x, mask):
    """GRU (batch_first) dengan packing agar padding tidak ikut dibaca arah mundur. mask: [B,T] bool."""
    lengths = mask.sum(1).cpu()
    packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    out, _ = gru(packed)
    out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
    return out


# ---- Notebook 2: model tingkat ujaran ---------------------------------------
class UttModel(nn.Module):
    """Teks saja / audio saja / konkatenasi. audio_layer=None -> jumlah berbobot semua layer."""

    def __init__(self, use_text=True, use_audio=True, audio_layer=None, n_audio_layers=13,
                 hid=256, drop=0.3, text_dim=4096, audio_dim=768):
        super().__init__()
        assert use_text or use_audio
        self.use_text, self.use_audio, self.audio_layer = use_text, use_audio, audio_layer
        self.drop = nn.Dropout(drop)
        k = 0
        if use_text:
            self.t_proj = nn.Linear(text_dim, hid)
            k += 1
        if use_audio:
            self.lws = LayerWeightedSum(n_audio_layers) if audio_layer is None else None
            self.a_proj = nn.Linear(audio_dim, hid)
            k += 1
        self.head = nn.Sequential(nn.Linear(hid * k, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, NUM_CLASSES))

    def forward(self, batch):
        parts = []
        if self.use_text:
            parts.append(F.gelu(self.t_proj(self.drop(batch['text']))))
        if self.use_audio:
            a = batch['audio']
            a = self.lws(a) if self.audio_layer is None else a[:, self.audio_layer]
            parts.append(F.gelu(self.a_proj(self.drop(a))))
        return self.head(self.drop(torch.cat(parts, dim=-1)))


# ---- Notebook 3: model tingkat token/frame ----------------------------------
class TokenPooledConcat(nn.Module):
    """Pembanding sederhana: <s> teks + rata-rata frame audio -> konkatenasi (tanpa cross-attention)."""

    def __init__(self, n_aud_layers, hid=256, drop=0.3, text_dim=4096, audio_dim=768):
        super().__init__()
        self.lws = LayerWeightedSum(n_aud_layers) if n_aud_layers > 1 else None
        self.t_proj = nn.Linear(text_dim, hid)
        self.a_proj = nn.Linear(audio_dim, hid)
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(2 * hid, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, NUM_CLASSES))

    def forward(self, b):
        a = b['aud']
        a = self.lws(a) if self.lws is not None else a.squeeze(2)
        a = masked_mean(a, b['amask'])
        t = b['text'][:, 0]  # token <s>
        z = torch.cat([F.gelu(self.t_proj(self.drop(t))), F.gelu(self.a_proj(self.drop(a)))], dim=-1)
        return self.head(self.drop(z))


class CMT(nn.Module):
    """Cross-modal transformer ala MemoCMT (Khan dkk., Sci. Rep. 2025), di atas fitur beku.

    Q=audio -> K,V=teks dan Q=teks -> K,V=audio (multi-head cross-attention), masing-masing + LayerNorm,
    dikonkatenasi sepanjang sumbu token ([n+m, d]), lalu diagregasi (cls | mean | max | min) dan
    diklasifikasi dengan satu lapisan linear. Dimensi d, jumlah head, dropout, dan proyeksi masuk adalah
    pilihan sendiri (tidak dirinci paper).
    """

    def __init__(self, n_aud_layers, agg='min', d=256, heads=4, drop=0.1, text_dim=4096, audio_dim=768):
        super().__init__()
        assert agg in ('cls', 'mean', 'max', 'min')
        self.agg = agg
        self.lws = LayerWeightedSum(n_aud_layers) if n_aud_layers > 1 else None
        self.t_proj = nn.Linear(text_dim, d)
        self.a_proj = nn.Linear(audio_dim, d)
        self.drop = nn.Dropout(drop)
        self.attn_a2t = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)  # Q=audio, K,V=teks
        self.attn_t2a = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)  # Q=teks, K,V=audio
        self.ln_a = nn.LayerNorm(d)
        self.ln_t = nn.LayerNorm(d)
        self.cls = nn.Linear(d, NUM_CLASSES)

    def forward(self, b):
        a = b['aud']
        a = self.lws(a) if self.lws is not None else a.squeeze(2)
        a = self.drop(self.a_proj(self.drop(a)))
        t = self.drop(self.t_proj(self.drop(b['text'])))
        am, tm = b['amask'], b['tmask']
        ca, _ = self.attn_a2t(a, t, t, key_padding_mask=~tm, need_weights=False)
        ct, _ = self.attn_t2a(t, a, a, key_padding_mask=~am, need_weights=False)
        x = torch.cat([self.ln_a(ca), self.ln_t(ct)], dim=1)  # [B, n+m, d]
        mask = torch.cat([am, tm], dim=1)
        if self.agg == 'cls':
            z = x[:, 0]
        elif self.agg == 'mean':
            z = masked_mean(x, mask)
        elif self.agg == 'max':
            z = masked_max(x, mask)
        else:
            z = masked_min(x, mask)
        return self.cls(self.drop(z))


# ---- Notebook 4: model tingkat dialog ---------------------------------------
class DialogModel(nn.Module):
    """kind:
      'none'     : tanpa konteks (proyeksi audio+teks -> konkatenasi -> klasifier per ujaran)
      'gru'      : + BiGRU antar-ujaran
      'gru_attn' : + BiGRU + self-attention antar-ujaran (residual)   (terinspirasi HCAM Stage II)
      'sca'      : BiGRU per modalitas -> self- & cross-attention paralel antar-ujaran -> BiGRU fusi
                   (terinspirasi CM-RoBERTa; interpretasi sendiri, bukan replikasi persis)
    """

    def __init__(self, kind='gru_attn', n_audio_layers=13, hid=256, heads=4, drop=0.3,
                 text_dim=4096, audio_dim=768):
        super().__init__()
        assert kind in ('none', 'gru', 'gru_attn', 'sca')
        assert hid % 2 == 0 and hid % heads == 0
        self.kind = kind
        self.drop = nn.Dropout(drop)
        self.lws = LayerWeightedSum(n_audio_layers)
        self.t_proj = nn.Linear(text_dim, hid)
        self.a_proj = nn.Linear(audio_dim, hid)
        if kind == 'none':
            self.fuse = nn.Linear(2 * hid, hid)
            out = hid
        elif kind in ('gru', 'gru_attn'):
            self.fuse = nn.Linear(2 * hid, hid)
            self.gru = nn.GRU(hid, hid // 2, batch_first=True, bidirectional=True)
            if kind == 'gru_attn':
                self.attn = nn.MultiheadAttention(hid, heads, dropout=0.1, batch_first=True)
                self.ln = nn.LayerNorm(hid)
            out = hid
        else:
            self.gru_t = nn.GRU(hid, hid // 2, batch_first=True, bidirectional=True)
            self.gru_a = nn.GRU(hid, hid // 2, batch_first=True, bidirectional=True)
            mk = lambda: nn.MultiheadAttention(hid, heads, dropout=0.1, batch_first=True)
            self.t_self, self.t_cross, self.a_self, self.a_cross = mk(), mk(), mk(), mk()
            self.t_mix, self.a_mix = nn.Linear(2 * hid, hid), nn.Linear(2 * hid, hid)
            self.t_ln, self.a_ln = nn.LayerNorm(hid), nn.LayerNorm(hid)
            self.gru_f = nn.GRU(2 * hid, hid // 2, batch_first=True, bidirectional=True)
            out = 3 * hid
        self.head = nn.Sequential(nn.Linear(out, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, NUM_CLASSES))

    def forward(self, b):
        mask = b['mask']
        pad = ~mask
        t = F.gelu(self.t_proj(self.drop(b['text'])))
        a = F.gelu(self.a_proj(self.drop(self.lws(b['audio']))))
        if self.kind == 'sca':
            ta, aa = run_gru(self.gru_t, t, mask), run_gru(self.gru_a, a, mask)
            ts, _ = self.t_self(ta, ta, ta, key_padding_mask=pad, need_weights=False)
            tc, _ = self.t_cross(ta, aa, aa, key_padding_mask=pad, need_weights=False)
            as_, _ = self.a_self(aa, aa, aa, key_padding_mask=pad, need_weights=False)
            ac, _ = self.a_cross(aa, ta, ta, key_padding_mask=pad, need_weights=False)
            t_out = self.t_ln(ta + self.t_mix(torch.cat([ts, tc], dim=-1)))
            a_out = self.a_ln(aa + self.a_mix(torch.cat([as_, ac], dim=-1)))
            f = run_gru(self.gru_f, torch.cat([t_out, a_out], dim=-1), mask)
            z = torch.cat([f, t_out, a_out], dim=-1)
        else:
            z = F.gelu(self.fuse(torch.cat([t, a], dim=-1)))
            if self.kind in ('gru', 'gru_attn'):
                z = run_gru(self.gru, z, mask)
                if self.kind == 'gru_attn':
                    att, _ = self.attn(z, z, z, key_padding_mask=pad, need_weights=False)
                    z = self.ln(z + att)
        return self.head(self.drop(z))  # [B, T, C]




# ---- Notebook 4 (dioptimasi): Speaker-Aware Multi-Scale Contextual Network ----
def masked_softmax(scores, allow, dim=-1):
    """Softmax dengan mask boolean `allow`; baris tanpa kunci valid -> bobot 0 (bukan NaN / seragam)."""
    w = torch.softmax(scores.masked_fill(~allow, -1e9), dim=dim)
    return w * allow.any(dim=dim, keepdim=True).to(w.dtype)


class DialogAttention(nn.Module):
    """Multi-head attention antar-ujaran dengan mask [B,Tq,Tk] eksplisit dan peluruhan jarak
    exp(-|i-j|/tau_h) (tau per head, dapat dilatih; sama dengan bias logit -|i-j|/tau).
    Aman terhadap padding: kunci padding tidak pernah diizinkan oleh `allow`."""

    def __init__(self, d, heads=4, drop=0.1, tau_init=4.0, decay=True):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh, self.decay = heads, d // heads, decay
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        if decay:
            self.log_tau = nn.Parameter(torch.full((heads,), math.log(tau_init)))
        self.drop = nn.Dropout(drop)

    def forward(self, xq, xkv, allow):
        B, Tq, d = xq.shape
        Tk = xkv.shape[1]
        q = self.q(xq).view(B, Tq, self.h, self.dh).transpose(1, 2)
        k = self.k(xkv).view(B, Tk, self.h, self.dh).transpose(1, 2)
        v = self.v(xkv).view(B, Tk, self.h, self.dh).transpose(1, 2)
        s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dh)           # [B,h,Tq,Tk]
        if self.decay:
            pq = torch.arange(Tq, device=xq.device).float()
            pk = torch.arange(Tk, device=xq.device).float()
            dist = (pq[:, None] - pk[None, :]).abs()                           # [Tq,Tk]
            tau = torch.exp(self.log_tau).view(1, self.h, 1, 1)
            s = s - dist[None, None] / tau
        w = masked_softmax(s, allow[:, None], dim=-1)
        out = torch.matmul(self.drop(w), v).transpose(1, 2).reshape(B, Tq, d)
        return self.o(out)


class SpeakerRelationAttention(nn.Module):
    """Atensi relasi-pembicara (EmoBERTa/COSMIC): pembicara-sama (inersia intra-speaker, termasuk diri sendiri)
    dan lawan-bicara (penularan inter-speaker), masing-masing dengan peluruhan jarak, lalu dicampur + residual."""

    def __init__(self, d, heads=4, drop=0.1, tau_init=4.0):
        super().__init__()
        self.same = DialogAttention(d, heads, drop, tau_init)
        self.other = DialogAttention(d, heads, drop, tau_init)
        self.mix = nn.Linear(2 * d, d)
        self.ln = nn.LayerNorm(d)

    def forward(self, x, mask, spk):
        keym = mask[:, None, :]
        same = (spk[:, :, None] == spk[:, None, :]) & keym
        other = (spk[:, :, None] != spk[:, None, :]) & keym
        hs, ho = self.same(x, x, same), self.other(x, x, other)
        return self.ln(x + self.mix(torch.cat([hs, ho], dim=-1)))


class ResBiGRU(nn.Module):
    """BiGRU bertumpuk dengan residual + LayerNorm; memakai run_gru (packing) agar padding tidak ikut dibaca."""

    def __init__(self, d, layers=2, drop=0.1):
        super().__init__()
        self.grus = nn.ModuleList([nn.GRU(d, d // 2, batch_first=True, bidirectional=True) for _ in range(layers)])
        self.lns = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        for gru, ln in zip(self.grus, self.lns):
            x = ln(x + self.drop(run_gru(gru, x, mask)))
        return x


class DialogNet(nn.Module):
    """Speaker-Aware Multi-Scale Contextual Network di atas fitur multi-statistik beku.

    Input batch: text [B,T,S,4096], audio [B,T,K,768] (K = n_audio_mid layer-rata-rata + n_audio_stats statistik frame),
                 mask [B,T] bool, spk [B,T] (-1 = padding).
    kind:
      'utt'        : tanpa konteks (Stage I; fitur multi-statistik, tiap ujaran independen)
      'text_ctx'   : teks saja + BiGRU residual + self-attention (Stage II unimodal)
      'audio_ctx'  : audio saja + BiGRU residual + self-attention (Stage II unimodal)
      'ctx'        : kedua modalitas, konteks dibentuk TERPISAH per modalitas, lalu digabung
      'spk'        : 'ctx' + atensi relasi-pembicara (sama / lawan) per modalitas
      'full'       : 'spk' + co-attention dua arah (+ self-attn), gerbang sigmoid, korelasi bilinear skip-tanh,
                     dan skip lokal T_local / A_local; 8 tensor dikonkatenasi (ala CM-RoBERTa)
    forward(b, return_aux=True) -> dict(logits, pol, proj, xt, xa) untuk loss tambahan (lihat DialogCriterion).
    """
    KINDS = ('utt', 'text_ctx', 'audio_ctx', 'ctx', 'spk', 'full')

    def __init__(self, kind='full', n_text_stats=4, n_audio_mid=5, n_audio_stats=N_AUDIO_STATS, hid=256, heads=4,
                 drop=0.3, in_drop=0.4, gru_layers=2, d_com=64, d_proj=128, text_dim=4096, audio_dim=768, tau_init=4.0):
        super().__init__()
        assert kind in self.KINDS and hid % 2 == 0 and hid % heads == 0
        self.kind, self.n_mid, self.hid = kind, n_audio_mid, hid
        self.use_t, self.use_a = kind != 'audio_ctx', kind != 'text_ctx'
        self.in_drop, self.drop = nn.Dropout(in_drop), nn.Dropout(drop)
        if self.use_t:
            self.t_proj = nn.Linear(n_text_stats * text_dim, hid)
            self.t_ln = nn.LayerNorm(hid)
        if self.use_a:
            self.lws = LayerWeightedSum(n_audio_mid)
            self.a_proj = nn.Linear(audio_dim * (1 + n_audio_stats), hid)
            self.a_ln = nn.LayerNorm(hid)
        if kind != 'utt':
            if self.use_t:
                self.gru_t, self.attn_t, self.ln_t = ResBiGRU(hid, gru_layers), DialogAttention(hid, heads, 0.1, 8.0), nn.LayerNorm(hid)
            if self.use_a:
                self.gru_a, self.attn_a, self.ln_a = ResBiGRU(hid, gru_layers), DialogAttention(hid, heads, 0.1, 8.0), nn.LayerNorm(hid)
        if kind in ('spk', 'full'):
            self.spk_t, self.spk_a = SpeakerRelationAttention(hid, heads, 0.1, tau_init), SpeakerRelationAttention(hid, heads, 0.1, tau_init)
        if kind == 'full':
            mk = lambda: DialogAttention(hid, heads, 0.1, 8.0)
            self.cross_t2a, self.cross_a2t, self.self_t, self.self_a = mk(), mk(), mk(), mk()
            self.ln_ct, self.ln_ca, self.ln_st, self.ln_sa = (nn.LayerNorm(hid) for _ in range(4))
            self.gate = nn.Linear(2 * hid, hid)
            self.bil = nn.Parameter(torch.empty(hid, hid))
            nn.init.xavier_uniform_(self.bil)
        n_parts = {'utt': (1 if self.use_t else 0) + (1 if self.use_a else 0), 'text_ctx': 2, 'audio_ctx': 2,
                   'ctx': 4, 'spk': 6, 'full': 8}[kind]
        self.pre = nn.Sequential(nn.LayerNorm(n_parts * hid), nn.Dropout(drop), nn.Linear(n_parts * hid, hid),
                                 nn.GELU(), nn.Dropout(drop))
        self.cls = nn.Linear(hid, NUM_CLASSES)
        self.pol_head = nn.Linear(hid, 3)          # polaritas Mikels: netral / positif / negatif
        self.proj_head = nn.Linear(hid, d_proj)    # proyeksi untuk SupCon
        self.sd = nn.Linear(hid, d_com)            # Shared Linear Encoder SD(.) untuk L_mar (WavFusion)

    # -- encoder lokal -------------------------------------------------------
    def encode_text(self, x):
        x = self.in_drop(x.flatten(2))
        return self.drop(self.t_ln(F.gelu(self.t_proj(x))))

    def encode_audio(self, a):
        mid = self.lws(a[:, :, :self.n_mid])
        x = torch.cat([mid, a[:, :, self.n_mid:].flatten(2)], dim=-1)
        return self.drop(self.a_ln(F.gelu(self.a_proj(self.in_drop(x)))))

    @staticmethod
    def _context(x, mask, gru, attn, ln):
        h = gru(x, mask)
        keym = mask[:, None, :].expand(-1, h.shape[1], -1)
        return ln(h + attn(h, h, keym))

    def forward(self, b, return_aux=False):
        mask, spk, k = b['mask'], b['spk'], self.kind
        t = self.encode_text(b['text']) if self.use_t else None
        a = self.encode_audio(b['audio']) if self.use_a else None
        if k == 'utt':
            parts = [x for x in (t, a) if x is not None]
        else:
            ht = self._context(t, mask, self.gru_t, self.attn_t, self.ln_t) if self.use_t else None
            ha = self._context(a, mask, self.gru_a, self.attn_a, self.ln_a) if self.use_a else None
            if k == 'text_ctx':
                parts = [t, ht]
            elif k == 'audio_ctx':
                parts = [a, ha]
            elif k == 'ctx':
                parts = [t, a, ht, ha]
            else:
                st, sa = self.spk_t(ht, mask, spk), self.spk_a(ha, mask, spk)
                if k == 'spk':
                    parts = [t, a, ht, st, ha, sa]
                else:
                    keym = mask[:, None, :].expand(-1, mask.shape[1], -1)
                    ta = self.ln_ct(st + self.cross_t2a(st, sa, keym))           # H_{T<-A}
                    at = self.ln_ca(sa + self.cross_a2t(sa, st, keym))           # H_{A<-T}
                    ta = self.ln_st(ta + self.self_t(ta, ta, keym))
                    at = self.ln_sa(at + self.self_a(at, at, keym))
                    g = torch.sigmoid(self.gate(torch.cat([st, ta], dim=-1)))   # gerbang per kanal (WavFusion)
                    gta = g * ta + (1.0 - g) * st
                    corr = torch.einsum('bid,de,bje->bij', sa, self.bil, st) / math.sqrt(self.hid)   # Corr = A W T^T (Mocanu)
                    a_tilde = torch.matmul(masked_softmax(corr, keym), sa)
                    t_tilde = torch.matmul(masked_softmax(corr.transpose(1, 2), keym), st)
                    dc_a, dc_t = torch.tanh(sa + a_tilde), torch.tanh(st + t_tilde)            # skip-tanh
                    parts = [t, a, ht, st, gta, at, dc_t, dc_a]                  # T_local, A_local = t, a
        h = self.pre(torch.cat(parts, dim=-1))
        logits = self.cls(h)
        if not return_aux:
            return logits
        out = {'logits': logits, 'pol': self.pol_head(h), 'proj': self.proj_head(h)}
        out['xt'] = self.sd(t) if t is not None else None
        out['xa'] = self.sd(a) if a is not None else None
        return out


# ---- Loss tambahan ------------------------------------------------------------
POLARITY = [0, 1, 2, 2, 1, 2, 2]   # EMOTIONS -> 0 netral, 1 positif {surprise, joy}, 2 negatif {fear, sadness, disgust, anger}


def supcon_loss(z, y, tau=0.5):
    """Supervised contrastive loss (HCAM Pers. 7) pada proyeksi ternormalisasi-L2; positif = label sama, tanpa diri sendiri."""
    n = y.shape[0]
    if n < 2:
        return z.sum() * 0.0
    z = F.normalize(z, dim=-1)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = (z @ z.t() / tau).masked_fill(eye, -1e9)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (y[:, None] == y[None, :]) & ~eye
    npos = pos.sum(1)
    ok = npos > 0
    if not ok.any():
        return z.sum() * 0.0
    return -((logp * pos).sum(1)[ok] / npos[ok]).mean()


def cross_modal_margin_loss(xt, xa, y, margin=0.3, k=8):
    """L_mar (WavFusion Pers. 12-13) dengan sampling triplet: positif = modalitas BEDA & emosi SAMA,
    negatif = modalitas SAMA & emosi BEDA; hinge pada selisih cosine. k positif x k negatif per jangkar."""
    n = y.shape[0]
    if n < 4 or xt is None or xa is None:
        return (xt.sum() if xt is not None else xa.sum()) * 0.0
    e = F.normalize(torch.cat([xt, xa], dim=0), dim=-1)
    lab = torch.cat([y, y])
    mod = torch.cat([torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long)]).to(y.device)
    sim = e @ e.t()
    same_c, same_m = lab[:, None] == lab[None, :], mod[:, None] == mod[None, :]
    pos, neg = (~same_m) & same_c, same_m & (~same_c)
    ok = pos.any(1) & neg.any(1)
    if not ok.any():
        return e.sum() * 0.0
    ip = torch.multinomial(pos[ok].float(), k, replacement=True)
    ineg = torch.multinomial(neg[ok].float(), k, replacement=True)
    s = sim[ok]
    sp, sn = s.gather(1, ip), s.gather(1, ineg)                                   # [A,k]
    return F.relu(margin - sp[:, :, None] + sn[:, None, :]).mean()


class DialogCriterion:
    """Loss pelatihan untuk model dialog: CE (label smoothing + bobot kelas pangkat lembut)
    + lam_supcon * SupCon + lam_mar * L_mar + lam_pol * CE polaritas Mikels.
    Dipakai lewat fit_eval(criterion=...). repr() deterministik agar masuk ke spec_key (cache/resume)."""

    def __init__(self, class_weights=None, label_smoothing=0.05, lam_supcon=0.0, tau=0.5,
                 lam_mar=0.0, mar_margin=0.3, mar_k=8, lam_pol=0.0):
        self.cw = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)
        self.ls, self.lam_supcon, self.tau = label_smoothing, lam_supcon, tau
        self.lam_mar, self.mar_margin, self.mar_k, self.lam_pol = lam_mar, mar_margin, mar_k, lam_pol
        self.needs_aux = (lam_supcon > 0) or (lam_mar > 0) or (lam_pol > 0)

    def __repr__(self):
        cw = None if self.cw is None else [round(float(x), 4) for x in self.cw.tolist()]
        return (f'DialogCriterion(cw={cw}, ls={self.ls}, supcon={self.lam_supcon}@tau{self.tau}, '
                f'mar={self.lam_mar}@{self.mar_margin}k{self.mar_k}, pol={self.lam_pol})')

    def __call__(self, model, batch):
        m = batch['mask']
        out = model(batch, return_aux=self.needs_aux)
        logits = out['logits'] if isinstance(out, dict) else out
        lg, y = logits[m], batch['y'][m]
        cw = self.cw.to(lg.device) if self.cw is not None else None
        loss = F.cross_entropy(lg, y, weight=cw, label_smoothing=self.ls)
        if self.lam_pol > 0:
            pol = torch.tensor(POLARITY, device=lg.device)[y]
            loss = loss + self.lam_pol * F.cross_entropy(out['pol'][m], pol)
        if self.lam_supcon > 0:
            loss = loss + self.lam_supcon * supcon_loss(out['proj'][m], y, self.tau)
        if self.lam_mar > 0:
            xt = out['xt'][m] if out['xt'] is not None else None
            xa = out['xa'][m] if out['xa'] is not None else None
            loss = loss + self.lam_mar * cross_modal_margin_loss(xt, xa, y, self.mar_margin, self.mar_k)
        return loss, lg, y


# ----------------------------------------------------------------------------
# Pelatihan dan evaluasi (dengan logging metrik lengkap + waktu per epoch)
# ----------------------------------------------------------------------------
def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        v = v.to(device)
        if torch.is_floating_point(v):
            v = v.float()
        out[k] = v
    return out


def flat_logits_labels(batch, logits):
    if logits.dim() == 3:  # dialog
        m = batch['mask']
        return logits[m], batch['y'][m]
    return logits, batch['y']


def metrics_from_preds(y, p):
    labels = list(range(NUM_CLASSES))
    return {'wf1': float(f1_score(y, p, labels=labels, average='weighted', zero_division=0)),
            'macro_f1': float(f1_score(y, p, labels=labels, average='macro', zero_division=0)),
            'acc': float(accuracy_score(y, p)),
            'per_class_f1': f1_score(y, p, labels=labels, average=None, zero_division=0).tolist()}


@torch.no_grad()
def evaluate(model, loader, device, return_logits=False):
    """Loss = cross-entropy tanpa bobot kelas (sebanding antar-eksperimen), WF1, macro-F1, akurasi, F1 per kelas.
    return_logits=True -> 'logits' [N,C] diurutkan menurut indeks ujaran (baris meta); 'y' dan 'p' ikut terurut."""
    model.eval()
    tot, n, ys, ps, lgs, ids = 0.0, 0, [], [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        lg, y = flat_logits_labels(batch, model(batch))
        tot += F.cross_entropy(lg, y, reduction='sum').item()
        n += len(y)
        ys.append(y.cpu().numpy())
        ps.append(lg.argmax(-1).cpu().numpy())
        if return_logits:
            lgs.append(lg.float().cpu().numpy())
            if 'idx' in batch and lg.dim() == 2 and batch['y'].dim() == 2:
                ids.append(batch['idx'][batch['mask']].cpu().numpy())
    ys, ps = np.concatenate(ys), np.concatenate(ps)
    out = {'loss': tot / max(n, 1), 'y': ys, 'p': ps}
    out.update(metrics_from_preds(ys, ps))
    if return_logits:
        lg = np.concatenate(lgs)
        if ids:
            order = np.argsort(np.concatenate(ids), kind='stable')
            lg, out['y'], out['p'] = lg[order], ys[order], ps[order]
        out['logits'] = lg
    return out


def _sel_score(select, dev_loss, dev_wf1):
    if select == 'dev_loss':
        return -dev_loss
    if select == 'dev_wf1':
        return dev_wf1
    if select == 'combo':          # EmoBERTa: checkpoint terbaik menurut WF1 dev; loss dev memecah seri
        return dev_wf1 - 0.05 * dev_loss
    raise ValueError(select)


def _lr_factor(ep, warmup_epochs, cosine, max_epochs, min_frac=0.0):
    f = 1.0
    if warmup_epochs and ep <= warmup_epochs:
        f = ep / (warmup_epochs + 1.0)
    if cosine:
        prog = (ep - 1) / max(max_epochs, 1)
        f *= min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return f


def _fmt_final(tag, d, loss=None):
    pc = ' '.join(f'{EMOTIONS[i][:3]}={100 * v:4.1f}' for i, v in enumerate(d['per_class_f1']))
    ls = f'loss={d["loss"]:.4f} ' if 'loss' in d else ''
    return (f'    {tag:<5}| {ls}WF1={100 * d["wf1"]:.2f}% macro={100 * d["macro_f1"]:.2f}% acc={100 * d["acc"]:.2f}% | F1/kelas: {pc}')


def fit_eval(model, loaders, device, lr=1e-4, wd=3e-4, max_epochs=200, patience=15,
             class_weights=None, grad_clip=1.0, verbose=1, desc='', ckpt_path=None, spec_key=None,
             criterion=None, select='dev_loss', warmup_epochs=0, cosine=False, min_lr_frac=0.0,
             collect_logits=False):
    """Adam (L2). Perilaku default identik Notebook 2-3 (CE berbobot, seleksi & early stopping pada dev loss).

    criterion : callable(model, batch) -> (loss, logits_flat, y_flat); default CE (+ class_weights).
    select    : 'dev_loss' | 'dev_wf1' | 'combo' (dev_wf1 - 0.05*dev_loss) -> pemilihan checkpoint & early stopping (hanya DEV).
    warmup_epochs / cosine : jadwal lr per epoch (dihitung dari nomor epoch, tidak perlu disimpan di checkpoint).
    Tiap epoch dicatat: timestamp, elapsed_sec, epoch_sec, lr, metrik train (loss objektif, CE polos, WF1, macro, acc)
    dan metrik dev (loss, WF1, macro, acc, F1 per kelas). Test HANYA dievaluasi sekali pada checkpoint terbaik.
    Jika ckpt_path diberikan, state disimpan ke Drive tiap epoch dan dilanjutkan otomatis bila terputus."""
    train_loader, dev_loader, test_loader = loaders
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    cw = class_weights.to(device) if class_weights is not None else None

    if criterion is None:
        def criterion(m, batch):
            lg, y = flat_logits_labels(batch, m(batch))
            return F.cross_entropy(lg, y, weight=cw), lg, y

    best = {'loss': float('inf'), 'epoch': -1, 'state': None, 'dev_wf1': 0.0, 'score': -float('inf')}
    bad, hist, start_ep = 0, [], 1

    if ckpt_path is not None and Path(ckpt_path).exists():
        try:
            ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            if spec_key is None or ck.get('spec_key') == spec_key:
                model.load_state_dict({k: v.to(device) for k, v in ck['model'].items()})
                opt.load_state_dict(ck['opt'])
                best = ck['best']
                best.setdefault('score', _sel_score(select, best['loss'], best['dev_wf1']))
                bad = int(ck['bad'])
                hist = ck['hist']
                start_ep = int(ck['epoch']) + 1
                print(f'  [resume] {desc} lanjut dari epoch {start_ep} (best ep {best["epoch"]}, dev_loss={best["loss"]:.4f})')
        except Exception as e:
            print(f'  [peringatan] checkpoint {ckpt_path} diabaikan ({e}), mulai dari epoch 1')

    started = datetime.datetime.now().isoformat(timespec='seconds')
    elapsed0 = hist[-1]['elapsed_sec'] if hist else 0.0
    t0 = time.time() - elapsed0
    for ep in range(start_ep, max_epochs + 1):
        if bad >= patience:
            break
        te = time.time()
        cur_lr = lr * _lr_factor(ep, warmup_epochs, cosine, max_epochs, min_lr_frac)
        for g in opt.param_groups:
            g['lr'] = cur_lr
        model.train()
        run, ce_sum, cnt, tys, tps = 0.0, 0.0, 0, [], []
        for batch in train_loader:
            batch = to_device(batch, device)
            loss, lg, y = criterion(model, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            run += loss.item() * len(y)
            with torch.no_grad():
                ce_sum += F.cross_entropy(lg, y, reduction='sum').item()
            cnt += len(y)
            tys.append(y.cpu().numpy())
            tps.append(lg.argmax(-1).cpu().numpy())
        tm = metrics_from_preds(np.concatenate(tys), np.concatenate(tps))
        dv = evaluate(model, dev_loader, device)  # val loss tanpa bobot kelas agar sebanding antar-eksperimen
        score = _sel_score(select, dv['loss'], dv['wf1'])
        improved = score > best['score'] + (1e-5 if select == 'dev_loss' else 1e-4)
        if improved:
            best.update(loss=dv['loss'], epoch=ep, dev_wf1=dv['wf1'], score=score,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            bad = 0
        else:
            bad += 1
        t_ep = time.time() - te
        hist.append({'epoch': ep, 'timestamp': time.strftime('%H:%M:%S'), 'elapsed_sec': round(time.time() - t0, 2),
                     'epoch_sec': round(t_ep, 2), 'lr': cur_lr,
                     'train_loss': run / cnt, 'train_ce': ce_sum / cnt, 'train_wf1': tm['wf1'],
                     'train_macro_f1': tm['macro_f1'], 'train_acc': tm['acc'],
                     'dev_loss': dv['loss'], 'dev_wf1': dv['wf1'], 'dev_macro_f1': dv['macro_f1'],
                     'dev_acc': dv['acc'], 'dev_per_class_f1': dv['per_class_f1']})
        if ckpt_path is not None:
            ckpt_p = Path(ckpt_path)
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = ckpt_p.with_suffix('.pt.tmp')
            torch.save({'spec_key': spec_key, 'epoch': ep,
                        'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        'opt': opt.state_dict(), 'best': best, 'bad': bad, 'hist': hist}, tmp_p)
            tmp_p.replace(ckpt_p)
        if verbose and (ep % verbose == 0):
            h = hist[-1]
            print(f'[{h["timestamp"]} | +{h["elapsed_sec"]:06.1f}s ({h["elapsed_sec"] / ep:.1f}s/ep) | lr={cur_lr:.2e}] '
                  f'{desc} ep {ep:03d}/{max_epochs} | train: loss={h["train_loss"]:.4f} wf1={100 * h["train_wf1"]:.2f}% '
                  f'acc={100 * h["train_acc"]:.2f}% | dev: loss={h["dev_loss"]:.4f} wf1={100 * h["dev_wf1"]:.2f}% '
                  f'macro={100 * h["dev_macro_f1"]:.2f}% acc={100 * h["dev_acc"]:.2f}%'
                  f'{" ★" if improved else ""} (best ep {best["epoch"]})')
        if bad >= patience:
            break
    model.load_state_dict({k: v.to(device) for k, v in best['state'].items()})
    finished = datetime.datetime.now().isoformat(timespec='seconds')
    tr = evaluate(model, train_loader, device)
    dv = evaluate(model, dev_loader, device, return_logits=collect_logits)
    ts = evaluate(model, test_loader, device, return_logits=collect_logits)
    pick = lambda d: {k: d[k] for k in ('loss', 'wf1', 'macro_f1', 'acc', 'per_class_f1')}
    res = {'best_epoch': best['epoch'], 'epochs_run': len(hist), 'dev_wf1': dv['wf1'], 'dev_loss': dv['loss'],
           'dev_macro_f1': dv['macro_f1'], 'dev_acc': dv['acc'], 'dev_per_class_f1': dv['per_class_f1'],
           'test_wf1': ts['wf1'], 'test_acc': ts['acc'], 'test_macro_f1': ts['macro_f1'], 'test_loss': ts['loss'],
           'test_per_class_f1': ts['per_class_f1'],
           'train_final': pick(tr), 'dev_final': pick(dv), 'test_final': pick(ts),
           'started': started, 'finished': finished, 'elapsed_sec': hist[-1]['elapsed_sec'] if hist else 0.0,
           'history': hist}
    if collect_logits:
        res.update(dev_logits=dv['logits'], test_logits=ts['logits'], dev_y=dv['y'], test_y=ts['y'])
    return res


def print_seed_summary(name, sd, res, show_test=True):
    print(f'  {name} seed={sd} | mulai {res.get("started", "?")} | selesai {res.get("finished", "?")} | '
          f'durasi {res.get("elapsed_sec", 0):.1f}s | best ep {res["best_epoch"]}/{res["epochs_run"]}')
    if 'train_final' in res:
        print(_fmt_final('Train', res['train_final']))
        print(_fmt_final('Dev', res['dev_final']))
        if show_test:
            print(_fmt_final('Test', res['test_final']))


def _experiment_spec_key(name, model, class_weights, fit_kwargs):
    payload = {
        'name': name,
        'model_repr': repr(model),
        'n_params': sum(p.numel() for p in model.parameters()),
        'cw': None if class_weights is None else [round(float(x), 6) for x in class_weights.flatten().tolist()],
        'fit_kwargs': {k: v for k, v in sorted(fit_kwargs.items()) if k != 'verbose'},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=repr).encode('utf-8')).hexdigest()[:16]


def logits_dir():
    d = ROOT / 'results' / 'logits'
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_experiment(name, model_fn, loaders_fn, seeds=(0, 1, 2, 3, 4), device=None, results_name=None,
                   class_weights=None, verbose=0, show_test=True, save_logits=True, **fit_kwargs):
    """Jalankan beberapa seed dengan checkpoint & resume otomatis di Drive.
    - Setiap seed yang selesai langsung disimpan ke results/{results_name}.json (termasuk history per-epoch).
    - Logit dev/test terbaik tiap seed disimpan ke results/logits/{results_name}_seed{sd}.npz (untuk ensemble).
    - Setiap epoch selama seed berjalan disimpan ke checkpoints/{results_name}_seed{sd}.pt.
    - Bila diinterupsi dan dijalankan ulang, seed yang sudah selesai dilewati dan seed yang terputus dilanjutkan."""
    device = device or get_device()
    tag = results_name or re.sub(r'[^a-zA-Z0-9_.-]+', '_', name)
    res_path = ROOT / 'results' / f'{tag}.json'
    ckpt_dir = ROOT / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    probe_model = model_fn()
    spec_key = _experiment_spec_key(name, probe_model, class_weights, fit_kwargs)
    del probe_model

    done_by_seed = {}
    if res_path.exists():
        try:
            prev = json.load(open(res_path))
            if prev.get('spec_key') == spec_key:
                for r in prev.get('runs', []):
                    if 'seed' in r and 'test_wf1' in r:
                        done_by_seed[int(r['seed'])] = r
        except Exception:
            pass

    runs = []
    for sd in seeds:
        sd = int(sd)
        if sd in done_by_seed:
            r = done_by_seed[sd]
            runs.append(r)
            test_txt = f'test WF1={r["test_wf1"]:.4f} ' if show_test else ''
            has_lg = (logits_dir() / f'{tag}_seed{sd}.npz').exists()
            print(f'{name} seed={sd}: [cache Drive] {test_txt}dev WF1={r["dev_wf1"]:.4f} '
                  f'(best ep {r["best_epoch"]}/{r["epochs_run"]}){"" if has_lg or not save_logits else " [tanpa logit]"}')
            if verbose:
                print_seed_summary(name, sd, r, show_test)
            continue

        set_seed(sd)
        model = model_fn()
        ckpt_path = ckpt_dir / f'{tag}_seed{sd}.pt'
        res = fit_eval(model, loaders_fn(sd), device, class_weights=class_weights, verbose=verbose,
                       desc=f'{name}[s{sd}]', ckpt_path=ckpt_path, spec_key=spec_key,
                       collect_logits=save_logits, **fit_kwargs)
        res['seed'] = sd
        if save_logits:
            np.savez_compressed(logits_dir() / f'{tag}_seed{sd}.npz', dev_logits=res.pop('dev_logits'),
                                test_logits=res.pop('test_logits'), dev_y=res.pop('dev_y'), test_y=res.pop('test_y'))
        if getattr(model, 'lws', None) is not None:
            res['layer_weights'] = model.lws.weights().tolist()
        runs.append(res)
        done_by_seed[sd] = res

        # Simpan progres ke results/ segera setelah setiap seed selesai, lalu hapus file checkpoint epoch
        partial_summ = summarize(name, runs, spec_key=spec_key, complete=(len(runs) == len(seeds)))
        save_results(tag, partial_summ)
        if ckpt_path.exists():
            try:
                ckpt_path.unlink()
            except OSError:
                pass

        test_txt = f'test WF1={res["test_wf1"]:.4f} ' if show_test else ''
        print(f'{name} seed={sd}: {test_txt}dev WF1={res["dev_wf1"]:.4f} '
              f'(best ep {res["best_epoch"]}/{res["epochs_run"]})')
        print_seed_summary(name, sd, res, show_test)

    summ = summarize(name, runs, spec_key=spec_key, complete=True)
    save_results(tag, summ)
    return summ


def _nanmean(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if x.size and not np.all(np.isnan(x)) else float('nan')


def summarize(name, runs, spec_key=None, complete=True, keep_history=True):
    wf1 = np.array([r['test_wf1'] for r in runs]) * 100
    dev = np.array([r['dev_wf1'] for r in runs]) * 100
    pc = np.array([r['test_per_class_f1'] for r in runs]) * 100
    std = lambda a: float(a.std(ddof=1)) if len(a) > 1 else float('nan')
    out = {'name': name, 'spec_key': spec_key, 'complete': bool(complete), 'n_seeds': len(runs),
           'test_wf1_mean': float(wf1.mean()), 'test_wf1_std': std(wf1),
           'dev_wf1_mean': float(dev.mean()), 'dev_wf1_std': std(dev), 'test_wf1_all': wf1.tolist(),
           'test_macro_f1_mean': float(pc.mean()),
           'test_acc_mean': _nanmean([r.get('test_acc', np.nan) for r in runs]) * 100,
           'dev_macro_f1_mean': _nanmean([r.get('dev_macro_f1', np.nan) for r in runs]) * 100,
           'train_sec_mean': _nanmean([r.get('elapsed_sec', np.nan) for r in runs]),
           'per_class_f1_mean': dict(zip(EMOTIONS, pc.mean(0).tolist())),
           'runs': [r if keep_history else {k: v for k, v in r.items() if k != 'history'} for r in runs]}
    return out


def save_results(results_name, summ):
    d = ROOT / 'results'
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f'{results_name}.json.tmp'
    with open(tmp, 'w') as f:
        json.dump(summ, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(d / f'{results_name}.json')


def load_results(prefix=''):
    """Baca semua results/{prefix}*.json -> list ringkasan (urut nama berkas)."""
    d = ROOT / 'results'
    out = []
    for p in sorted(d.glob(f'{prefix}*.json')):
        s = json.load(open(p))
        if 'test_wf1_mean' in s:
            s['_file'] = p.stem
            out.append(s)
    return out


def results_table(summaries, full=False):
    rows = []
    for s in summaries:
        row = {'model': s['name'], 'seeds': s['n_seeds'],
               'test WF1': f"{s['test_wf1_mean']:.2f} ± {s['test_wf1_std']:.2f}",
               'dev WF1': f"{s['dev_wf1_mean']:.2f}"}
        if full:
            row['test macro-F1'] = round(s.get('test_macro_f1_mean', float('nan')), 2)
            row['test acc'] = round(s.get('test_acc_mean', float('nan')), 2)
            row['train sec'] = round(s.get('train_sec_mean', float('nan')), 1)
        row.update({k: round(v, 1) for k, v in s['per_class_f1_mean'].items()})
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Racikan 3 & 4: kalibrasi bias logit + ensemble multi-model. SEMUA parameter di-fit pada DEV saja.
# ----------------------------------------------------------------------------
def softmax_np(z, axis=-1):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def wf1_np(y, p):
    return float(f1_score(y, p, labels=list(range(NUM_CLASSES)), average='weighted', zero_division=0))


def nll_np(logp, y):
    return float(-logp[np.arange(len(y)), y].mean())


def load_logit_bank(tags, verbose=True):
    """Baca results/logits/{tag}_seed*.npz. Return (bank, y_dev, y_test); bank[tag] = dict(
    dev=[S,Nd,C], test=[S,Nt,C], seeds=[...]) berurutan menurut indeks ujaran (sejajar dengan meta)."""
    bank, y_dev, y_test = {}, None, None
    for tag in tags:
        files = sorted(glob.glob(str(logits_dir() / f'{tag}_seed*.npz')))
        if not files:
            if verbose:
                print(f'  [logit bank] {tag}: tidak ada logit tersimpan, dilewati')
            continue
        dev, test, seeds = [], [], []
        for f in files:
            z = np.load(f)
            dev.append(z['dev_logits'])
            test.append(z['test_logits'])
            seeds.append(int(re.search(r'_seed(\d+)\.npz$', f).group(1)))
            if y_dev is None:
                y_dev, y_test = z['dev_y'], z['test_y']
            else:
                assert (y_dev == z['dev_y']).all() and (y_test == z['test_y']).all(), f'{tag}: urutan label tidak sejajar'
        bank[tag] = {'dev': np.stack(dev), 'test': np.stack(test), 'seeds': seeds}
        if verbose:
            print(f'  [logit bank] {tag}: {len(seeds)} seed {seeds}, dev {bank[tag]["dev"].shape[1:]}, test {bank[tag]["test"].shape[1:]}')
    return bank, y_dev, y_test


def fit_temperature(logits, y, grid=np.linspace(0.5, 3.0, 26)):
    """Temperatur skalar T yang meminimalkan NLL dev dari logit rata-rata seed."""
    best, bt = float('inf'), 1.0
    for T in grid:
        v = nll_np(np.log(softmax_np(logits / T) + 1e-12), y)
        if v < best:
            best, bt = v, float(T)
    return bt


def fit_bias(logp, y, grid=np.linspace(-1.5, 1.5, 31), sweeps=3, l1=0.002):
    """Post-hoc logit adjustment: cari delta [C] (coordinate ascent) yang memaksimalkan WF1 DEV pada argmax(logp + delta).
    Penalti L1 kecil + batas +-1.5 membatasi overfit pada kelas minoritas dev yang sangat kecil (fear n=40, disgust n=22)."""
    C = logp.shape[1]
    delta = np.zeros(C)
    obj = lambda d: wf1_np(y, (logp + d).argmax(1)) - l1 * np.abs(d).sum()
    cur = obj(delta)
    for _ in range(sweeps):
        changed = False
        for c in range(C):
            best_v, best_o = delta[c], cur
            for v in grid:
                d = delta.copy()
                d[c] = v
                o = obj(d)
                if o > best_o + 1e-6:
                    best_v, best_o = v, o
            if best_v != delta[c]:
                delta[c], cur, changed = best_v, best_o, True
        if not changed:
            break
    return delta - delta.mean()


def fit_simplex_weights(logps, y, n_random=2000, seed=0, nll_coef=0.01):
    """Bobot simpleks alpha_m (>=0, jumlah 1) pada rata-rata probabilitas, maksimalkan WF1 dev - nll_coef*NLL.
    Pencarian acak Dirichlet + penyempurnaan lokal (pemindahan massa antar-model)."""
    M = len(logps)
    probs = np.stack([np.exp(lp) for lp in logps])              # [M,N,C]

    def score(w):
        p = np.tensordot(w, probs, axes=1)
        return wf1_np(y, p.argmax(1)) - nll_coef * nll_np(np.log(p + 1e-12), y)

    rng = np.random.default_rng(seed)
    cands = [np.ones(M) / M] + [np.eye(M)[i] for i in range(M)] + list(rng.dirichlet(np.ones(M), size=n_random))
    scores = [score(w) for w in cands]
    w = cands[int(np.argmax(scores))].copy()
    cur = max(scores)
    for step in (0.2, 0.1, 0.05, 0.02):
        improved = True
        while improved:
            improved = False
            for i in range(M):
                for j in range(M):
                    if i == j or w[j] < step - 1e-12:
                        continue
                    w2 = w.copy()
                    w2[i] += step
                    w2[j] -= step
                    s = score(w2)
                    if s > cur + 1e-6:
                        w, cur, improved = w2, s, True
    return w / w.sum()


def fit_postproc(logits_dev, y, fit_T=True, fit_w=True, fit_delta=True, seed=0):
    """logits_dev: list [M] berisi [N,C] (rata-rata logit antar-seed). Return dict(T, w, delta)."""
    M = len(logits_dev)
    T = [fit_temperature(z, y) if fit_T else 1.0 for z in logits_dev]
    logps = [np.log(softmax_np(z / t) + 1e-12) for z, t in zip(logits_dev, T)]
    w = fit_simplex_weights(logps, y, seed=seed) if (fit_w and M > 1) else np.ones(M) / M
    p = np.tensordot(w, np.stack([np.exp(lp) for lp in logps]), axes=1)
    delta = fit_bias(np.log(p + 1e-12), y) if fit_delta else np.zeros(NUM_CLASSES)
    return {'T': [float(t) for t in T], 'w': [float(x) for x in w], 'delta': [float(x) for x in delta]}


def apply_postproc(params, logits_list):
    """Return (probs [N,C] setelah campuran, preds [N]) memakai T, w, delta hasil fit_postproc."""
    probs = np.stack([softmax_np(z / t) for z, t in zip(logits_list, params['T'])])
    p = np.tensordot(np.asarray(params['w']), probs, axes=1)
    return p, (np.log(p + 1e-12) + np.asarray(params['delta'])).argmax(1)


def cv_dev_estimate(logits_dev, y, groups, k=5, seed=0, **fit_kw):
    """Estimasi JUJUR kinerja pasca-pemrosesan: lipat-k tingkat dialog di DEV. Parameter di-fit pada (k-1) lipat dan
    dipakai pada lipat sisanya; prediksi digabung lalu WF1 dihitung. Angka dev yang di-fit langsung bersifat optimis."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rng.shuffle(ug)
    fold_of = {g: i % k for i, g in enumerate(ug)}
    fold = np.array([fold_of[g] for g in groups])
    pred = np.zeros(len(y), dtype=int)
    for f in range(k):
        tr, va = fold != f, fold == f
        prm = fit_postproc([z[tr] for z in logits_dev], y[tr], seed=seed + f, **fit_kw)
        _, p = apply_postproc(prm, [z[va] for z in logits_dev])
        pred[va] = p
    return wf1_np(y, pred), pred


# ----------------------------------------------------------------------------
# Visualisasi (matplotlib). Semua fungsi menerima list ringkasan hasil (results/*.json) dan menyimpan PNG bila save_to diberikan.
# ----------------------------------------------------------------------------
PAPER_WF1 = {'EmoBERTa': 65.61, 'HCAM': 65.80, 'WavFusion': 66.10, 'CM-RoBERTa': 66.28}
PAPER_CMROBERTA_PER_CLASS = [78.67, 63.42, 28.7, 42.19, 63.65, 30.91, 53.56]


def _hist_stack(runs, key):
    """list run -> array [S, Emax] (NaN di epoch yang tidak dicapai seed itu)."""
    L = max(len(r['history']) for r in runs)
    a = np.full((len(runs), L), np.nan)
    for i, r in enumerate(runs):
        v = [h[key] for h in r['history']]
        a[i, :len(v)] = v
    return a


def _band(ax, x, a, color, label=None, ls='-', scale=1.0):
    m = np.nanmean(a, axis=0) * scale
    s = np.nanstd(a, axis=0) * scale
    cnt = (~np.isnan(a)).sum(0)
    ok = cnt >= max(1, min(2, a.shape[0]))             # buang ekor yang hanya dicapai 1 seed (bila ada >=2 seed)
    ax.plot(np.asarray(x)[ok], m[ok], ls, color=color, label=label)
    ax.fill_between(np.asarray(x)[ok], (m - s)[ok], (m + s)[ok], color=color, alpha=0.12)


def _save(fig, save_to):
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=200, bbox_inches='tight')


def plot_training_dynamics(summaries, save_to=None):
    """Plot 1: kurva Train/Dev loss, Train/Dev WF1, Dev macro-F1 & akurasi terhadap epoch (rata-rata +- std antar-seed, ★ = rata-rata best epoch)."""
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap('tab10')
    fig, axs = plt.subplots(1, 3, figsize=(20, 5))
    for i, s in enumerate(summaries):
        runs = [r for r in s['runs'] if r.get('history')]
        if not runs:
            continue
        c = cmap(i % 10)
        ep = np.arange(1, max(len(r['history']) for r in runs) + 1)
        be = float(np.mean([r['best_epoch'] for r in runs]))
        _band(axs[0], ep, _hist_stack(runs, 'train_ce'), c, ls='--')
        _band(axs[0], ep, _hist_stack(runs, 'dev_loss'), c, label=s['name'])
        _band(axs[1], ep, _hist_stack(runs, 'train_wf1'), c, ls='--', scale=100)
        _band(axs[1], ep, _hist_stack(runs, 'dev_wf1'), c, label=s['name'], scale=100)
        _band(axs[2], ep, _hist_stack(runs, 'dev_macro_f1'), c, label=f'{s["name"]} macro-F1', scale=100)
        _band(axs[2], ep, _hist_stack(runs, 'dev_acc'), c, ls=':', scale=100)
        for ax, key, sc in ((axs[0], 'dev_loss', 1), (axs[1], 'dev_wf1', 100), (axs[2], 'dev_macro_f1', 100)):
            m = np.nanmean(_hist_stack(runs, key), axis=0) * sc
            j = int(round(be)) - 1
            if 0 <= j < len(m):
                ax.plot([ep[j]], [m[j]], '*', color=c, ms=14, mec='k')
    axs[0].set(title='Loss (garis putus = train CE polos, tegas = dev CE)', xlabel='Epoch', ylabel='Cross-entropy')
    axs[1].set(title='Weighted F1 (putus = train, tegas = dev)', xlabel='Epoch', ylabel='WF1 (%)')
    axs[2].set(title='Dev macro-F1 (tegas) dan akurasi (titik)', xlabel='Epoch', ylabel='%')
    for ax in axs:
        ax.grid(alpha=0.3)
    axs[1].legend(fontsize=8, ncol=2)
    fig.suptitle('Plot 1 - Dinamika pelatihan terhadap epoch (★ = rata-rata best epoch)', y=1.02)
    _save(fig, save_to)
    return fig


def plot_time_progression(summaries, save_to=None):
    """Plot 2: Dev WF1 & Dev loss terhadap waktu dinding kumulatif + scatter total waktu latih vs Test WF1."""
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap('tab10')
    fig, axs = plt.subplots(1, 3, figsize=(20, 5))
    for i, s in enumerate(summaries):
        runs = [r for r in s['runs'] if r.get('history')]
        if not runs:
            continue
        c = cmap(i % 10)
        t = np.nanmean(_hist_stack(runs, 'elapsed_sec'), axis=0)
        ok = (~np.isnan(_hist_stack(runs, 'dev_wf1'))).sum(0) >= 1
        axs[0].plot(t[ok], np.nanmean(_hist_stack(runs, 'dev_wf1'), axis=0)[ok] * 100, color=c, label=s['name'])
        axs[1].plot(t[ok], np.nanmean(_hist_stack(runs, 'dev_loss'), axis=0)[ok], color=c, label=s['name'])
        tot = [r.get('elapsed_sec', np.nan) for r in runs]
        axs[2].errorbar(np.nanmean(tot), s['test_wf1_mean'], yerr=0 if np.isnan(s['test_wf1_std']) else s['test_wf1_std'],
                        fmt='o', color=c, capsize=3)
        axs[2].annotate(s['name'], (np.nanmean(tot), s['test_wf1_mean']), fontsize=7, xytext=(4, 4), textcoords='offset points')
    axs[0].set(title='Dev WF1 vs waktu dinding', xlabel='Waktu kumulatif (detik)', ylabel='Dev WF1 (%)')
    axs[1].set(title='Dev loss vs waktu dinding', xlabel='Waktu kumulatif (detik)', ylabel='Dev CE')
    axs[2].set(title='Efisiensi: total waktu latih vs Test WF1', xlabel='Total waktu latih per seed (detik)', ylabel='Test WF1 (%)')
    for ax in axs:
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8, ncol=2)
    fig.suptitle('Plot 2 - Kemajuan terhadap waktu riil', y=1.02)
    _save(fig, save_to)
    return fig


def plot_per_class_trajectory(summary, save_to=None):
    """Plot 3: F1 dev tujuh kelas sepanjang epoch untuk satu model (rata-rata antar-seed)."""
    import matplotlib.pyplot as plt
    runs = [r for r in summary['runs'] if r.get('history')]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    if runs:
        L = max(len(r['history']) for r in runs)
        arr = np.full((len(runs), L, NUM_CLASSES), np.nan)
        for i, r in enumerate(runs):
            for e, h in enumerate(r['history']):
                arr[i, e] = h['dev_per_class_f1']
        m = np.nanmean(arr, axis=0) * 100
        cnt = (~np.isnan(arr[:, :, 0])).sum(0)
        ok = cnt >= max(1, min(2, len(runs)))
        for c, name in enumerate(EMOTIONS):
            ax.plot(np.arange(1, L + 1)[ok], m[ok, c], label=name, lw=2)
        be = np.mean([r['best_epoch'] for r in runs])
        ax.axvline(be, color='k', ls=':', label=f'rata-rata best epoch ≈ {be:.1f}')
    ax.set(title=f'Plot 3 - F1 dev per kelas sepanjang epoch: {summary["name"]}', xlabel='Epoch', ylabel='Dev F1 (%)')
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=9)
    _save(fig, save_to)
    return fig


def _row_stats(s):
    """Statistik (mean, std) dalam persen untuk satu ringkasan hasil, dari runs[]."""
    runs = s['runs']
    f = lambda vals: (float(np.nanmean(vals)), float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0)
    macro = [np.mean(r['test_per_class_f1']) * 100 for r in runs]
    return {'name': s['name'],
            'Test WF1': f([r['test_wf1'] * 100 for r in runs]),
            'Dev WF1': f([r['dev_wf1'] * 100 for r in runs]),
            'Test Macro-F1': f(macro),
            'Test Acc': f([r.get('test_acc', np.nan) * 100 for r in runs])}


def plot_final_comparison(groups, extra_rows=None, save_to=None):
    """Plot 4: batang berkelompok Test WF1 / Dev WF1 / Test Macro-F1 / Test Acc (± std), garis horizontal paper pada panel Test WF1.
    groups: list (label, ringkasan) ; extra_rows: list dict {'name', 'Test WF1': (m,s), 'Dev WF1':..., 'Test Macro-F1':..., 'Test Acc':...} (mis. ensemble)."""
    import matplotlib.pyplot as plt
    rows = [dict(_row_stats(s), name=f'{lab}\n{s["name"]}') for lab, s in groups] + list(extra_rows or [])
    metrics = ['Test WF1', 'Dev WF1', 'Test Macro-F1', 'Test Acc']
    fig, axs = plt.subplots(1, 4, figsize=(22, 6), sharey=False)
    cmap = plt.get_cmap('tab10')
    for ax, mt in zip(axs, metrics):
        vals = np.array([r[mt][0] for r in rows])
        errs = np.array([r[mt][1] for r in rows])
        bars = ax.bar(range(len(rows)), vals, yerr=errs, capsize=3, color=[cmap(i % 10) for i in range(len(rows))])
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f'{v:.2f}', ha='center', fontsize=7, rotation=90)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([r['name'] for r in rows], rotation=60, ha='right', fontsize=7)
        ax.set_title(f'{mt} (%)')
        lo = np.nanmin(vals) - 6
        ax.set_ylim(max(0, lo), (66.8 if mt == 'Test WF1' else np.nanmax(vals) + 4))
        if mt == 'Test WF1':
            for (nm, v), ls in zip(PAPER_WF1.items(), ['--', '-.', ':', '-']):
                ax.axhline(v, color='gray', ls=ls, lw=1)
                ax.text(len(rows) - 0.5, v + 0.1, f'{nm} {v:.2f}', ha='right', fontsize=7, color='gray')
        ax.grid(axis='y', alpha=0.3)
    fig.suptitle('Plot 4 - Perbandingan lintas-notebook (garis abu-abu = angka paper; protokol berbeda, bukan perbandingan setara)', y=1.02)
    _save(fig, save_to)
    return fig


def confusion_norm(y, p):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, p, labels=list(range(NUM_CLASSES))).astype(float)
    return cm / np.maximum(cm.sum(1, keepdims=True), 1)


def plot_heatmap_confusion(summaries, extra_rows, conf_items, save_to=None):
    """Plot 5: panel kiri heatmap F1 per kelas [model x 7 emosi] (+ paper CM-RoBERTa);
    panel kanan confusion matrix ternormalisasi (per-baris) untuk tiap item di conf_items = [(judul, y, p), ...]."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    names, mat = [], []
    for s in summaries:
        names.append(s['name'])
        mat.append([s['per_class_f1_mean'][e] for e in EMOTIONS])
    for r in (extra_rows or []):
        names.append(r['name'])
        mat.append(r['per_class'])
    names.append('Paper: CM-RoBERTa bimodal')
    mat.append(PAPER_CMROBERTA_PER_CLASS)
    mat = np.array(mat)
    n_conf = max(1, len(conf_items))
    fig = plt.figure(figsize=(9 + 6 * n_conf, max(6, 0.38 * len(names) + 2)))
    gs = fig.add_gridspec(1, 1 + n_conf, width_ratios=[1.4] + [1] * n_conf)
    ax = fig.add_subplot(gs[0, 0])
    sns.heatmap(mat, annot=True, fmt='.1f', cmap='YlGnBu', xticklabels=EMOTIONS, yticklabels=names, ax=ax,
                cbar_kws={'label': 'F1 (%)'}, annot_kws={'fontsize': 7})
    ax.set_title('F1 per kelas (test)')
    ax.tick_params(axis='y', labelsize=7)
    for k, (title, y, p) in enumerate(conf_items):
        a = fig.add_subplot(gs[0, 1 + k])
        sns.heatmap(confusion_norm(y, p) * 100, annot=True, fmt='.0f', cmap='Blues', vmin=0, vmax=100,
                    xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=a, cbar=False)
        a.set(title=title, xlabel='Prediksi', ylabel='Sebenarnya')
    fig.suptitle('Plot 5 - Heatmap F1 per kelas & confusion matrix ternormalisasi (baris = 100%)', y=1.02)
    _save(fig, save_to)
    return fig
