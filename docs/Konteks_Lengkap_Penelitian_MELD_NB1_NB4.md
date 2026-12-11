# Konteks Lengkap Penelitian: Multimodal Emotion Recognition in Conversation (MERC) pada Dataset MELD (Notebook 1 – Notebook 4 & Bedah 7 Paper Acuan)

> **Panduan untuk AI Assistant:**
> Dokumen ini adalah **konteks teknis lengkap (*handover brief*)** yang merangkum:
> 1. Spesifikasi dataset MELD & protokol evaluasi bebas kebocoran data (*zero test leakage*),
> 2. Struktur file Google Drive & tensor fitur,
> 3. Arsitektur dan hasil eksperimen lengkap dari **Notebook 1 s.d. Notebook 4** (100% selesai dijalankan di Google Colab T4 GPU),
> 4. **Bedah lengkap 7 Paper Referensi Utama** (bibliografi, arsitektur, rumus matematis, skor asli di paper, dan bagaimana mekanisme tiap paper diadopsi ke dalam Notebook 1–4),
> 5. Perbandingan langsung hasil kita vs ketujuh paper serta peta jalan optimasi lanjutan.

---

## 1. Gambaran Umum Penelitian & Protokol Evaluasi

- **Tugas:** *Multimodal Emotion Recognition in Conversation (MERC)* pada dataset **MELD** (*Multimodal EmotionLines Dataset* — dialog multi-partisipan dari serial TV *Friends*).
- **Modalitas:** **Bimodal (Teks + Audio)** tanpa modalitas visual.
- **Label Emosi (7 Kelas):**
  `['neutral', 'surprise', 'fear', 'sadness', 'joy', 'disgust', 'anger']` (indeks `0` s.d. `6`).
- **Pembagian Data Resmi (Terverifikasi):**
  - `train`: **9.988** ujaran (1.038/1.039 dialog) — *1 video asli MELD rusak (`dia125_utt3.mp4`), konsisten dengan literatur (HCAM, Yap-Ong)*.
  - `dev` (validation): **1.108** ujaran (114 dialog) — *1 video asli tidak ada (`dia110_utt7`)*.
  - `test`: **2.610** ujaran (280 dialog) — *100% lengkap*.
- **Distribusi Kelas & Polaritas Roda Emosi Mikels (Mocanu dkk., 2023):**

| Indeks | Kelas Emosi | Train | Dev | Test | Proporsi Test | Polaritas Mikels |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 0 | `neutral` | 4.709 | 469 | 1.256 | **48.1%** | **Netral ($P_0$)** |
| 1 | `surprise` | 1.205 | 150 | 281 | 10.8% | **Positif ($P_+$)** |
| 2 | `fear` | 268 | 40 | 50 | **1.9%** | **Negatif ($P_-$)** |
| 3 | `sadness` | 683 | 111 | 208 | 8.0% | **Negatif ($P_-$)** |
| 4 | `joy` | 1.743 | 163 | 402 | 15.4% | **Positif ($P_+$)** |
| 5 | `disgust` | 271 | 22 | 68 | **2.6%** | **Negatif ($P_-$)** |
| 6 | `anger` | 1.109 | 153 | 345 | 13.2% | **Negatif ($P_-$)** |

- **Metrik Utama:**
  - **Weighted F1 (`WF1`)** pada `test` set (metrik utama seluruh paper MELD).
  - **Macro F1 (`Macro-F1`)**, **Accuracy (`Acc`)**, dan **F1 per kelas**.
- **Aturan Ketat (*Zero Test Leakage Protocol*):**
  - Standardisasi $z$-score dihitung hanya dari `train`.
  - Pemilihan checkpoint epoch terbaik, suhu kalibrasi $T$, bobot ensemble $\boldsymbol{\alpha}$, dan vektor bias logit per kelas $\boldsymbol{\delta}$ **100% di-fit hanya pada `dev` set** (dan divalidasi dengan *5-fold Dialog-Level Cross-Validation* pada `dev`). `test` set hanya dievaluasi satu kali di akhir.

---

## 2. Struktur Penyimpanan Google Drive & Artefak Fitur/Hasil

Seluruh keempat notebook membaca dan menulis ke Google Drive pada direktori:
`DATA_DIR = Path('/content/drive/MyDrive/meld_project')`

```text
/content/drive/MyDrive/meld_project/
├── cache/
│   ├── features_utt.pt                   # Fitur utterance-level lama (CLS teks + mean/std audio)
│   ├── features_utt_emo_ctx.pt           # Fitur utterance-level multi-statistik (NB1 v2 -> NB4)
│   ├── features_tok_m64_a200.pt          # Fitur token/frame-level lama (NB3 legacy)
│   └── features_tok_emo_ctx_m64_a200.pt  # Fitur token/frame-level baru (NB3 & NB4 Cell 15)
├── checkpoints/                          # Bobot model terbaik (.pt) per varian & seed
└── results/
    ├── nb2_*.json                        # Hasil evaluasi & history per-epoch Notebook 2
    ├── nb3_*.json                        # Hasil evaluasi & history per-epoch Notebook 3
    ├── nb4_*.json                        # Hasil evaluasi & history per-epoch Notebook 4
    ├── nb4_ensemble_summary.json         # Ringkasan akhir Ensemble & kalibrasi NB4
    └── logits/
        └── nb4_<tag>_s<seed>.npz         # Cache logit (dev_logits, test_logits, y_dev, y_test)
```

---

## 3. Bedah Lengkap 7 Paper Referensi Utama & Pemetaannya ke Notebook 1–4

Penelitian kita meramu dan mengadaptasi keunggulan dari **7 paper referensi utama** berikut. Berikut adalah rincian lengkap setiap paper beserta pemetaan komponennya di pipeline kita:

### 3.1. Paper 1: MemoCMT (Khan dkk., *Scientific Reports*, 2025)
- **Sitasi Lengkap:** Mustaqeem Khan, Phuong-Nam Tran, Nhat Truong Pham, Abdulmotaleb El Saddik, & Alice Othmani (2025). *"MemoCMT: multimodal emotion recognition using cross-modal transformer-based feature fusion"*. **Scientific Reports (Nature Portfolio)**, 15:5473. DOI: `10.1038/s41598-025-89202-x`.
- **Dataset & Backbone di Paper:** IEMOCAP, ESD, dan MELD; menggunakan HuBERT (audio) + BERT (teks).
- **Inovasi & Rumus Inti:**
  - Mengusulkan modul **Cross-Modal Transformer (CMT)** di mana representasi sekuens audio dan teks saling bertukar informasi melalui *Cross-Attention* ($Q_T K_A^\top$ dan $Q_A K_T^\top$), diikuti evaluasi **4 teknik agregasi temporal**: `CLS`, `MEAN`, **`MIN`**, dan **`MAX`**.
  - Menemukan bahwa agregasi ekstrem (**`MIN` dan `MAX` aggregation**) jauh mengungguli `CLS` dan `MEAN` karena mampu menangkap lonjakan emosional sesaat (*salient emotional bursts*) tanpa teredam oleh bagian ujaran yang netral/hening.
- **Skor di Paper:** Pada benchmark MELD, konfigurasi MemoCMT menghasilkan **WF1 = `62.52%`** dan **Acc = `63.71%`** (pada IEMOCAP 4-kelas: W-Acc `81.85%`, UW-Acc `81.33%` dengan `CMT-min`).
- **Adopsi di Penelitian Kita:**
  - Diimplementasikan secara langsung di **Notebook 3 (`CMT-cls`, `CMT-mean`, `CMT-max`, `CMT-min`)** dan membuktikan temuan MemoCMT pada MELD: `CMT-max` (`62.20 ± 0.70%`, seed terbaik `62.79%`) dan `CMT-min` (`62.06 ± 0.80%`, seed terbaik `62.87%`) mengungguli `CMT-cls` (`61.17%`) dan `CMT-mean` (`61.25%`).
  - Menginspirasi ekstraksi fitur **Multi-Statistik (`cls, mean, max, min, first, last`)** pada **Notebook 1 & Notebook 4 (`S1 utt` $\to$ `64.08%` WF1)**.

---

### 3.2. Paper 2: MER-HAN (Zhang dkk., *SSRN / Taizhou University*, 2023)
- **Sitasi Lengkap:** Shiqing Zhang, Yijiao Yang, Ruixin Liu, Chen Chen, Xin Tao, Wenping Guo, Yicheng Xu, & Xiaoming Zhao (2023). *"Multimodal Emotion Recognition based on Audio and Text by Using Hybrid Attention Networks (MER-HAN)"*. Preprint SSRN `4356416`.
- **Inovasi & Arsitektur Inti:**
  - Merancang 3 blok atensi hirarkis untuk fusi Audio + Teks:
    1. **ATE (*Audio and Text Encoder* dengan *Local Intra-Modal Attention*):** mempelajari fitur spesifik modalitas dari sekuens audio dan teks secara terpisah.
    2. **CMA (*Cross-Modal Attention Block*):** menangkap representasi bersama (*shared representations*) lintas audio dan teks.
    3. **MEC (*Multimodal Emotion Classification* dengan *Global Inter-Modal Attention*):** memberi bobot adaptif pada kontribusi masing-masing modalitas sebelum klasifikasi.
- **Adopsi di Penelitian Kita:**
  - Diterapkan pada struktur hirarkis **Notebook 3** dan **Notebook 4 (`S2 ctx` & `S3`)**: pemrosesan intra-modal terpisah (BiGRU + Local Self-Attention per modalitas pada `S2 ctx`) diikuti **Gated Inter-Modal Attention Fusion** ($g \odot h_t + (1-g) \odot h_a$) yang menimbang kontribusi teks vs audio di setiap ujaran.

---

### 3.3. Paper 3: Cross-Modal Fusion & Mikels' Wheel Deep Metric Learning (Mocanu dkk., *Image and Vision Computing*, 2023)
- **Sitasi Lengkap:** Bogdan Mocanu, Ruxandra Tapu, & Titus Zaharia (2023). *"Multimodal Emotion Recognition using Cross Modal Audio-Video Fusion with Attention and Deep Metric Learning"*. **Image and Vision Computing**.
- **Inovasi & Rumus Matematis Inti:**
  1. **Bilinear Cross-Correlation Matrix + Skip-Tanh Fusion (Persamaan 7–11):**
     Menghitung matriks korelasi lintas-modalitas $\text{Corr} = D^A W (D^T)^\top$ dengan bobot bilinear terpelajari $W \in \mathbb{R}^{d \times d}$, diikuti *column-wise softmax* dan aktivasi residual $\tanh(D^m + \widetilde{D^m})$.
  2. **Polarity-Preserved Emotion Metric Loss berbasis Roda Emosi Mikels (Persamaan 14–16):**
     Mengelompokkan emosi diskrit ke dalam **3 grup polaritas**:
     - **Positif ($P_+$):** `{joy, surprise}`
     - **Negatif ($P_-$):** `{fear, sadness, disgust, anger}`
     - **Netral ($P_0$):** `{neutral}`
     Mengatur jarak embedding secara hirarkis agar sampel sekelas paling dekat, sampel beda kelas namun **sepolaritas** berada pada margin menengah $\alpha$, dan sampel **beda polaritas** didorong menjauh dengan margin besar $\beta$.
- **Skor di Paper:** Meningkatkan akurasi `+1.4% s.d. +2.86%` pada RAVDESS (`89.25%`) & CREMA-D (`84.57%`) dan memisahkan klaster emosi negatif minoritas di ruang embedding t-SNE.
- **Adopsi di Penelitian Kita:**
  - Diimplementasikan di **Notebook 1** (pemetaan label polaritas 3 kelas pada metadata MELD) dan **Notebook 4 (`S3 full (+SupCon+Lmar+polaritas)`)** sebagai *Auxiliary Sentiment Polarity Head* dan *Polarity-Aware Margin/Contrastive Regularization*.

---

### 3.4. Paper 4: HCAM — Hierarchical Cross Attention Model (Dutta & Ganapathy, *arXiv:2304.06910v2*, 2024)
- **Sitasi Lengkap:** Soumyajit Dutta & Sriram Ganapathy (2024). *"HCAM: Hierarchical Cross Attention Model for Multi-modal Emotion Recognition"*. `arXiv:2304.06910v2` (LEAP Lab, Indian Institute of Science Bangalore).
- **Dataset & Setup:** MELD dan IEMOCAP (5 random seeds, `lr=1e-5`, `batch_size=32`, `grad_clip=0.25`).
- **Inovasi & Rumus Matematis Inti:**
  1. **Pelatihan 3 Tahap (*3-Stage Hierarchical Training*):**
     - **Stage I (Utterance-Level Fine-Tuning):** Melatih `RoBERTa` (teks) dan `wav2vec 2.0` (audio) secara terpisah di level ujaran. Skor MELD Stage I: **Audio = `48.2%`**, **Teks = `63.3%`**.
     - **Stage II (Contextual Bi-GRU + Self-Attention):** Memodelkan urutan ujaran dalam dialog untuk masing-masing modalitas. Skor MELD Stage II: **Audio = `50.1%`**, **Teks = `65.6%`** (tanpa Self-Attention turun ke `65.0%`).
     - **Stage III (Bidirectional Co-Attention Fusion):** Menggabungkan fitur kontekstual Stage II melalui dua cabang simetris (*Audio-to-Text Cross-Attn + Self-Attn* dan *Text-to-Audio Cross-Attn + Self-Attn*). Skor MELD Stage III: **`65.80%` WF1** (jika dilatih sekaligus tanpa hirarki turun ke `65.0%`).
  2. **Cross-Utterance Supervised Contrastive Loss ($\mathcal{L}^{\text{sup-con}}$, Persamaan 7–8):**
     $$\mathcal{L}^{\text{sup-con}} = \sum_{j \in \mathcal{B}} \frac{-1}{|P_j|} \sum_{p \in P_j} \log \frac{\exp(x_j^\top x_p / \tau)}{\sum_{a \in \mathcal{B}} \exp(x_j^\top x_a / \tau)}, \quad \mathcal{L}^{\text{tot}} = \beta\,\text{CE}(y, \hat{y}) + (1 - \beta)\,\mathcal{L}^{\text{sup-con}}$$
     dengan $P_j = \{i \in \mathcal{B} : y_i = y_j\}$, $\beta \in [0.5, 0.6]$, $\tau \in [0.5, 1.0]$ (memberikan kenaikan `+0.3%` WF1 di MELD).
  3. **Stage-Wise Inference-Time Ensembling (Persamaan 9–11):**
     Menggabungkan probabilitas prediksi dari model Stage I, Stage II, dan Stage III menggunakan bobot konveks $\alpha$ yang dicari pada `dev` set:
     $$\hat{y}(x) = \alpha_c p_{\text{Stage3}}(x) + \alpha_a p_{\text{Stage2,A}}(x) + \alpha_t p_{\text{Stage2,T}}(x)$$
- **Adopsi di Penelitian Kita:**
  - Menginspirasi struktur bertahap di **Notebook 4**: **Stage 1 (`S1 utt`) $\rightarrow$ Stage 2 (`S2 text_ctx`, `S2 audio_ctx`, `S2 ctx` dengan BiGRU + Self-Attention) $\rightarrow$ Stage 3 (`S3 spk`, `S3 full` dengan $\mathcal{L}^{\text{sup-con}}$) $\rightarrow$ Stage-Wise Multi-Model Ensemble** pada Cell 16!
  - Menariknya, model `S2 audio_ctx` kita mencapai **`48.19%` WF1** (logit-avg) di atas `wav2vec2` beku, menyamai Stage I Audio HCAM (`48.20%`) yang melakukan *end-to-end fine-tuning*.

---

### 3.5. Paper 5: CM-RoBERTa — Cross-Modal RoBERTa with Self-Canonical Attention (Luo, Phan, & Reiss, *arXiv:2302.02447v1*, 2023)
- **Sitasi Lengkap:** Zhipeng Luo, Huy Phan, & Joshua D. Reiss (2023). *"Cross-Modal RoBERTa for Emotion Recognition in Conversation"*. `arXiv:2302.02447v1` (Queen Mary University of London & Amazon).
- **Dataset & Setup:** MELD (`lr=1e-4`, `weight_decay=3e-4`, `hidden=128`, `batch_size=32`, `patience=15`).
- **Inovasi & Arsitektur Inti:**
  - Menggunakan **7-Cabang Konkatenasi (*7-Branch Aggregation*)** di atas BiLSTM per modalitas dan $N=2$ tumpukan **Self-Canonical Attention (SCA)**:
    $$Z_{\text{CM}} = [H_a^c \,\|\, H_t^c \,\|\, H_a^s \,\|\, H_t^s \,\|\, H_{\text{mid}} \,\|\, H_a^r \,\|\, H_t^r]$$
    yang menggabungkan cabang *Cross-Attention* ($H_a^c, H_t^c$), *Self-Attention* ($H_a^s, H_t^s$), *Mid-Level BiLSTM Fusion* ($H_{\text{mid}}$), serta *Modality-Specific Residual* ($H_a^r, H_t^r$).
- **Skor Lengkap per Kelas di Paper (Tabel II, Hal. 4):**
  - **Audio-Only:** WF1 = **`43.10%`** (`neu 62.9, sur 20.12, fea 0.0, sad 6.7, joy 22.65, dis 0.0, ang 53.21`)
  - **Text-Only:** WF1 = **`63.83%`** (`neu 76.39, sur 60.47, fea 30.5, sad 42.21, joy 63.21, dis 31.74, ang 45.82`)
  - **Bimodal tanpa SCA:** WF1 = **`65.66%`**
  - **Bimodal Penuh (CM-RoBERTa):** WF1 = **`66.28%`** (`neu 78.67, sur 63.42, fea 28.7, sad 42.19, joy 63.65, dis 30.91, ang 53.56`)
- **Adopsi & Perbandingan di Penelitian Kita:**
  - Diuji sebagai baseline `legacy-sca` dan diintegrasikan konsep *multi-branch residual + cross/self-attention*-nya ke dalam `DialogNet` di **Notebook 4**.
  - Model kita **mengungguli CM-RoBERTa pada cabang Audio-Only sebesar +5.09 poin (`48.19%` vs `43.10%`)** dan **mengungguli CM-RoBERTa Bimodal pada kelas `neutral` (`79.1%` vs `78.67%`) serta `anger` (`54.1%` vs `53.56%`)**.

---

### 3.6. Paper 6: EmoBERTa — Speaker-Aware ERC with RoBERTa (Kim & Vossen, *arXiv:2108.12009v1*, 2021)
- **Sitasi Lengkap:** Taewoon Kim & Piek Vossen (2021). *"EmoBERTa: Speaker-Aware Emotion Recognition in Conversation with RoBERTa"*. `arXiv:2108.12009v1` (Vrije Universiteit Amsterdam).
- **Inovasi & Temuan Inti:**
  1. **Pemodelan Konteks Dua Arah (Masa Lalu + Masa Depan) & Identitas Pembicara:**
     - Pada MELD (rata-rata 5 seed): Tanpa konteks = `63.46%`, Hanya konteks masa lalu = `64.55%`, Hanya konteks masa depan = `64.23%`, **Masa lalu + Masa depan = `65.61%` WF1**.
     - Menghapus informasi identitas pembicara menurunkan WF1 dari `65.61%` ke `65.07%` (`-0.54` poin).
  2. **Fokus Atensi pada Pembicara Target:**
     - Pada 100% sampel uji MELD yang terklasifikasi benar, model memberikan bobot atensi tertinggi pada ujaran milik **pembicara yang sama (*intra-speaker state*)**.
  3. **Pemilihan Checkpoint Berbasis Validation WF1:**
     - Memilih checkpoint terbaik berdasarkan **Dev WF1 tertinggi** (bukan semata *unweighted dev loss*) karena *dev loss* sudah naik di epoch awal akibat *overfitting* pada kelas mayoritas `neutral`, sedangkan kelas minoritas baru terpelajari di epoch menengah.
- **Adopsi di Penelitian Kita:**
  - Diimplementasikan pada **Notebook 4 (`S3 spk` & `S3 full`)** melalui **Speaker-State BiGRU** (melacak riwayat ujaran dari pembicara yang sama), **Listener-State BiGRU** (melacak lawan bicara), dan *Speaker-Change Embeddings*, serta kriteria pemilihan checkpoint berbasis **Dev WF1** di seluruh latihan Notebook 4! Hasilnya, `S3 spk` mencapai **`64.70%` WF1** (5-seed logit-avg) dan **`65.11%` WF1** pada seed terbaik (`s0`).

---

### 3.7. Paper 7: WavFusion — Homogeneous Feature Discrepancy Learning (Li, Luo, & Xia, *arXiv:2412.05558v1*, Des 2024)
- **Sitasi Lengkap:** Feng Li, Jiusong Luo, & Wanjun Xia (Desember 2024). *"WavFusion: Towards speeches emotion recognition with multimodal homogeneous feature discrepancy learning"*. `arXiv:2412.05558v1` (Anhui Jianzhu University).
- **Dataset & Skor di Paper:**
  - **MELD (Teks + Audio + Visual):** WF1 = **`66.10%`**, Acc = **`66.93%`**.
  - **IEMOCAP (6 Kelas):** Trimodal (T+A+V) = `70.60%` WF1; **Bimodal (Teks + Audio saja) = `67.45%` WF1**.
- **Inovasi & Rumus Matematis Inti (Sangat Relevan karena RoBERTa Juga Dibekukan):**
  1. **Membekukan RoBERTa & Memotong `wav2vec 2.0` pada Layer 9 (Tabel 6, Hal. 10):**
     - WavFusion membekukan parameter RoBERTa (*frozen feature extractor*) dan membuktikan secara empiris bahwa representasi emosi terbaik pada `wav2vec 2.0` berada pada **Layer 9** (*9 shallow transformer layers*), selaras 100% dengan temuan **Audio Layer Probe Notebook 2 kita** di mana **Layer 9 (`43.31%` Dev WF1)** menempati peringkat #1!
  2. **A-GRU (`GRU -> Self-Attention`) + Channel-Wise Sigmoid Gate (Persamaan 6 & 8–11):**
     - Menyaring derau lintas-modalitas menggunakan gerbang sigmoid $P_* = \sigma(\text{FC}(\dots))$ sehingga $X^F = P_* \odot X^{F1} + (1 - P_*) \odot X^{F2}$.
  3. **Cross-Modal Homogeneous Margin Loss ($\mathcal{L}_{\text{mar}}$, Persamaan 12–15):**
     - Memproyeksikan fitur audio dan teks ke ruang bersama melalui *Shared Linear Encoder* $\text{SD}(\cdot)$, lalu menarik mendekat pasangan **beda modalitas namun beremosi sama** dan mendorong menjauh pasangan **semodalitas namun beda emosi**:
       $$\mathcal{L}_{\text{mar}} = \frac{1}{|M|} \sum_{(i,j,k) \in M} \max\left(0, \; \alpha - \cos\left(X_{\text{com}}^{m[i], c[i]}, X_{\text{com}}^{m[j], c[j]}\right) + \cos\left(X_{\text{com}}^{m[i], c[i]}, X_{\text{com}}^{m[k], c[k]}\right)\right)$$
- **Adopsi di Penelitian Kita:**
  - Digunakan langsung di **Notebook 1 & 2** (pembobotan layer menengah `wav2vec2` berpusat di Layer 8–9) serta di **Notebook 4 (`DialogNet`)**: penggunaan **A-GRU (BiGRU + Local Self-Attention)**, **Gated Modality Fusion**, dan fungsi loss **$\mathcal{L}_{\text{mar}}$** pada `S3 full`.

---

## 4. Rincian Teknis & Hasil Eksperimen per Notebook (NB1 – NB4)

### 4.1. Notebook 1 — `Notebook1_MELD_data_features_v2.ipynb` (Preprocessing & Feature Extraction)
- Mengekstrak fitur dari dua *pretrained backbone* dalam kondisi **100% Beku (*Frozen*)**:
  1. `roberta-large` (4 layer terakhir di-concatenate = **4096-d**).
  2. `facebook/wav2vec2-base` (13 layer $\times$ **768-d** dari audio WAV 16 kHz mono).
- **Format Tensor Cache (`features_utt_emo_ctx.pt` & `features_tok_emo_ctx_m64_a200.pt`):**
  - `text` *(utterance-level)*: `(N, 6, 4096)` float16 — 6 statistik token: `[cls, mean, max, min, first_tok, last_tok]`.
  - `audio` *(utterance-level)*: `(N, 13, 4, 768)` float16 — 13 layer $\times$ 4 statistik frame: `[mean, std, max, min]`.
  - `text_tok` *(token-level)*: `(N, 64, 4096)` float16 + `text_mask` `(N, 64)` bool.
  - `audio_tok` *(frame-level)*: `(N, 200, 768)` float16 + `audio_mask` `(N, 200)` bool.

---

### 4.2. Notebook 2 — `Notebook2_baselines.ipynb` (Utterance-Level Baselines & Audio Layer Probe)

**Hasil Audio Layer Probe (`wav2vec2-base` Layer 0–12 pada Dev Set):**
- **5 Layer Terbaik:** **Layer 9 (`43.31%`)**, **Layer 8 (`43.16%`)**, **Layer 7 (`43.05%`)**, **Layer 6 (`42.12%`)**, **Layer 5 (`41.85%`)**.
- **2 Layer Terburuk:** **Layer 11 (`35.68%`)**, **Layer 12 (`34.77%` — turun `-8.54%` dari Layer 9 karena terlalu spesifik ke ASR)**.

**Tabel Hasil Aktual Notebook 2 (5 Seeds `0..4`):**

| Varian Model (NB2) | Dev WF1 (%) | Test WF1 (Mean ± Std %) | Test Macro-F1 (%) | Test Acc (%) | F1 per Kelas (`neu / sur / fea / sad / joy / dis / ang`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `text-only` | 57.05 | **59.68 ± 0.15** | 38.52 | 62.55 | `78.0 / 51.3 / 3.9 / 27.6 / 54.0 / 9.4 / 45.5` |
| `audio-only (wsum layer)` | 42.89 | **45.55 ± 0.46** | 25.43 | 49.62 | `66.1 / 25.9 / 2.2 / 19.8 / 23.8 / 1.4 / 38.8` |
| `concat text+audio` | 56.30 | **60.38 ± 0.57** | 38.67 | 63.13 | `78.1 / 51.5 / 2.9 / 32.4 / 53.4 / 10.5 / 46.2` |
| `concat text+audio (cw)` | 54.72 | **57.67 ± 0.53** | 40.23 | 56.11 | `70.1 / 52.0 / 16.4 / 36.1 / 50.6 / 14.3 / 42.0` |

---

### 4.3. Notebook 3 — `Notebook3_fusion_CMT.ipynb` (Cross-Modal Transformer Fusion)

**Tabel Hasil Aktual Notebook 3 (3 Seeds `0..2`, Token/Frame-Level CMT):**

| Varian Model (NB3) | Dev WF1 (%) | Test WF1 (Mean ± Std %) | Seed Terbaik (%) | Test Macro-F1 (%) | Test Acc (%) | F1 per Kelas (`neu / sur / fea / sad / joy / dis / ang`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `pooled-concat` *(tanpa CMT)* | 55.51 | **59.39 ± 0.20** | 59.56 | 37.88 | 62.66 | `78.6 / 50.6 / 2.6 / 28.0 / 53.0 / 8.7 / 43.7` |
| `CMT-cls` | 58.60 | **61.17 ± 0.72** | 61.96 | 42.66 | 62.77 | `76.8 / 55.3 / 15.8 / 32.1 / 55.4 / 15.6 / 47.7` |
| `CMT-mean` | 59.29 | **61.25 ± 0.27** | 61.50 | 42.68 | 62.76 | `76.8 / 54.4 / 16.9 / 33.9 / 56.3 / 14.5 / 45.9` |
| **`CMT-max`** | 60.31 | **62.20 ± 0.70** | **62.79** | 42.90 | 63.92 | `78.6 / 54.7 / 13.0 / 32.7 / 57.9 / 18.1 / 47.3` |
| **`CMT-min`** | **60.44** | **62.06 ± 0.80** | **62.87** | **43.43** | **63.95** | `77.9 / 55.7 / 15.9 / 32.4 / 58.2 / 16.4 / 47.6` |

---

### 4.4. Notebook 4 — `Notebook4_dialog_context.ipynb` (Dialog Context, Speaker Modeling & Calibration)

#### A. Tabel Hasil Lengkap Notebook 4 (Seluruh 12 Varian & Ensemble)

| Kelompok | Varian Model (NB4) | Seeds | Dev WF1 Mean (%) | Dev WF1 Logit-Avg (%) | Test WF1 Mean ± Std (%) | Test WF1 Logit-Avg (%) | Test Macro-F1 (%) | Test Acc (%) | Waktu / Seed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Legacy** *(Fitur Lama)* | `legacy-none` | 3 | 57.40 | — | 61.57 ± 0.41 | — | 40.49 | 64.02 | 3.7s |
| **Legacy** *(Fitur Lama)* | `legacy-gru` | 3 | 58.84 | — | 61.46 ± 1.08 | — | 39.79 | 63.87 | 13.7s |
| **Legacy** *(Fitur Lama)* | `legacy-gru_attn` | 3 | 57.82 | — | 61.65 ± 0.90 | — | 40.51 | 63.61 | 15.1s |
| **Legacy** *(Fitur Lama)* | `legacy-sca` | 3 | 57.18 | — | 61.06 ± 0.52 | — | 39.70 | 63.18 | 21.7s |
| **Tahap 1 (Multi-Stat)** | `S1 utt (tanpa konteks)` | 5 | 62.54 | 63.01 | **64.08 ± 0.29** | **64.20** | 44.74 | **65.95** | 39.9s |
| **Tahap 2 (Konteks)** | `S2 text_ctx` *(Teks Saja)* | 5 | 62.56 | 63.07 | **63.38 ± 0.74** | 63.89 | **45.18** | 65.13 | 47.0s |
| **Tahap 2 (Konteks)** | `S2 audio_ctx` *(Audio Saja)* | 5 | 44.39 | 45.45 | **47.25 ± 0.92** | **48.19** | 27.11 | 51.33 | 28.0s |
| **Tahap 2 (Konteks)** | `S2 ctx (audio+teks terpisah)` | 5 | 63.06 | 63.77 | **63.76 ± 0.56** | **64.23** | 44.33 | 65.66 | 50.8s |
| **Tahap 3 (Speaker)** | **`S3 spk (+relasi pembicara)`** | 5 | 63.14 | 64.27 | **63.97 ± 0.70** *(s0: **65.11**)* | **64.70** | 44.50 | 65.43 | 127.6s |
| **Tahap 3 (Speaker)** | `S3 full (CE)` | 5 | **63.53** | **64.43** | **63.62 ± 0.42** | **64.38** | 44.56 | 65.07 | 132.5s |
| **Tahap 3 (Speaker)** | `S3 full (+SupCon+Lmar+pol)` | 5 | 63.30 | 64.41 | **63.72 ± 0.38** | **64.29** | 44.03 | 65.11 | 168.4s |
| **Token CMT (NB3$\to$4)** | `CMT-max (token/frame)` | 3 | 60.31 | 61.36 | **62.20 ± 0.70** | **62.71** | 42.90 | 63.92 | cache |
| **Ensemble Final** | `ensemble: T + bobot` | — | 65.29 *(CV: 63.91)* | — | — | **64.58** | — | — | — |
| **Ensemble Final** | **`ensemble: T + bobot + bias`** | — | **66.62** *(CV: **64.34**)* | — | — | **64.71** | **46.57** | **65.59** | — |

#### B. Rincian F1 per Kelas pada Model Kunci vs CM-RoBERTa (Test Set %)

| Model | `neutral` | `surprise` | `fear` | `sadness` | `joy` | `disgust` | `anger` | **Test WF1** | **Macro-F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NB2 concat text+audio` | 78.1 | 51.5 | 2.9 | 32.4 | 53.4 | 10.5 | 46.2 | 60.38 | 38.67 |
| `NB3 CMT-max` | 78.6 | 54.7 | 13.0 | 32.7 | 57.9 | 18.1 | 47.3 | 62.20 | 42.90 |
| `NB4 S1 utt` (5-seed mean) | **79.5** | **59.3** | 14.3 | 34.7 | 60.1 | 13.9 | 51.4 | 64.08 | 44.74 |
| `NB4 S2 text_ctx` (5-seed mean) | 78.7 | 58.3 | 17.7 | 33.8 | 59.9 | **18.8** | 49.0 | 63.38 | 45.18 |
| `NB4 S2 audio_ctx` (5-seed mean) | 67.0 | 31.0 | 0.0 | 20.6 | 29.0 | 0.0 | 42.2 | 47.25 *(48.19)* | 27.11 |
| `NB4 S3 spk` (5-seed mean) | 78.9 | 58.6 | 13.4 | 36.7 | 59.2 | 11.0 | 53.6 | 63.97 *(64.70)* | 44.50 |
| **`NB4 Ensemble + Kalibrasi`** | **79.1** | **58.7** | **19.3** | **38.7** | **60.4** | **15.7** | **54.1** | **64.71** | **46.57** |
| *Ref: CM-RoBERTa Audio (2023)* | *62.90* | *20.12* | *0.00* | *6.70* | *22.65* | *0.00* | *53.21* | *43.10* | *23.65* |
| *Ref: CM-RoBERTa Text (2023)* | *76.39* | *60.47* | *30.50* | *42.21* | *63.21* | *31.74* | *45.82* | *63.83* | *50.05* |
| *Ref: CM-RoBERTa Bimodal (2023)* | *78.67* | *63.42* | *28.70* | *42.19* | *63.65* | *30.91* | *53.56* | *66.28* | *51.59* |

- **Bobot Ensemble Optimal (di-fit di `dev`):**
  `nb4_s3_full_ce`: `0.465`, `nb4_s3_full_aux`: `0.231`, `nb4_s3_spk`: `0.167`, `nb4s1_cmt_max`: `0.076`, `nb4_s2_audio_ctx`: `0.019`, `nb4_s2_ctx`: `0.017`, `nb4_s2_text_ctx`: `0.015`, `nb4_s1_utt`: `0.009`.
- **Bias Logit Optimal ($\boldsymbol{\delta}$ di-fit di `dev`):**
  `neutral: -0.26`, `surprise: -0.26`, `fear: +0.84`, `sadness: +0.34`, `joy: -0.26`, `disgust: -0.16`, `anger: -0.26`.

---

## 5. Ringkasan Posisi Kompetitif & Diagnosis Teknis Lanjutan

### 5.1. Klaim Keunggulan yang Sudah Terbukti
1. **Melampaui MemoCMT (2025, `62.52%` WF1) sebesar +2.19 poin WF1 (`64.71%`)**, serta melampaui deretan model MELD populer lainnya (**DialogueRNN `60.30%`, DialogXL `62.41%`, DialogueTRM `63.55%`, EmoCaps `64.00%`, SMIN `64.50%`**).
2. **Rekor Audio-Only MELD di Atas Backbone Beku (`47.25%` mean / `48.19%` seed-avg):** Melampaui cabang Audio CM-RoBERTa (`43.10%`) sebesar **+5.09 poin WF1** dan menyamai HCAM Stage I Audio (`48.20%`).
3. **Unggul Per-Kelas atas CM-RoBERTa Bimodal (`66.28%`) pada `neutral` (`79.1%` vs `78.67%`) dan `anger` (`54.1%` vs `53.56%`).**
4. **Sangat Efisien Komputasi (*Green/Frozen Feature Protocol*):** Tanpa *fine-tuning* 355M parameter RoBERTa maupun 95M parameter Wav2Vec2, waktu pelatihan hanya **~40–168 detik per seed** pada 1 GPU T4.

### 5.2. Diagnosis Mengapa Total WF1 Berhenti di `64.71%` (dan Cara Menembus `>66.3%`)
1. **Over-Parameterization pada `DialogNet.encode_text` (`Linear(24576 -> 256)`):**
   - Konkatenasi 6 statistik $\times$ 4096 dimensi menghasilkan satu matriks proyeksi berdimensi `24.576 x 256` (**6,29 juta parameter**). Ini menyebabkan model cepat *overfit* pada `dev` di epoch 5–7 sebelum kelas minoritas (`fear`, `disgust`) matang.
   - *Perbaikan:* Ganti dengan *Shared Low-Rank Bottleneck* per statistik (`4096 -> 128` dibagi antar 6 statistik, lalu `6*128 -> 256`).
2. **Bias Negatif pada `disgust` (`delta = -0.16`) Akibat Ukuran Sampel `dev` Kecil (22 sampel):**
   - *Perbaikan:* Gunakan batasan prior positif $\delta_c \ge 0$ untuk kelas langka (`fear`, `disgust`, `sadness`) berbasis log-frekuensi kelas `train`.
3. **Fitur Teks NB1 Belum Menyertakan Konteks Kalimat Sebelumnya Saat Melewati RoBERTa:**
   - Berbeda dengan EmoBERTa/CM-RoBERTa yang memasukkan beberapa ujaran berurutan ke dalam input token RoBERTa, NB1 mengekstrak tiap kalimat secara terisolasi. Menambahkan ekstraksi *Contextual Window RoBERTa* ($\pm 2$ ujaran beserta nama pembicara) akan langsung menutup sisa selisih ~1.5% pada kelas `surprise`, `joy`, `sadness`, dan `disgust`.
