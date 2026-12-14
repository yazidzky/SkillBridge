# PELET (Pencari Lowongan Efektif & Tepat) — implementasi SkillBridge

PELET adalah implementasi sistem **SkillBridge**: pencocokan CV–lowongan berbasis Sentence-BERT multibahasa yang setiap keputusannya disertai bukti berupa unit **SKKNI** (unit yang sudah tercakup dan unit gap). Nama ilmiah di paper: *SkillBridge: Explainable CV–Job Matching Aligned with the Indonesian National Work Competency Standards*.

## Versi 2 (protokol evaluasi diperbaiki)

Versi pertama melaporkan akurasi 99,06%. Angka itu berasal dari **kebocoran data**: seed acak yang sama untuk setiap CV membuat benchmark hanya berisi 21 lowongan, semuanya muncul di data latih dan data uji, dan judul pekerjaan CV ikut menjadi input padahal label dibuat dari judul. Protokol lama yang dijalankan ulang memberi akurasi 98.2%.

Notebook baru `skillbridge_v2.ipynb`:
- membagi **CV dan lowongan** secara terpisah (80/10/10), sehingga 0% lowongan uji pernah dilihat saat latih;
- menghapus judul pekerjaan dari teks CV;
- memetakan role/judul ke 4 klaster (Programmer, Data, Finance, Cyber Security) dengan daftar kurasi;
- membandingkan 7 model dengan threshold dari data validasi, bootstrap CI, dan metrik ranking.

Hasil pada 1,162 pasangan uji (191 lowongan yang tidak pernah dilihat):

| Model | F1 | ROC-AUC | PR-AUC | P@5 ranking |
|---|---|---|---|---|
| Keyword overlap (ATS) | 0.342 | 0.582 | 0.500 | 0.673 |
| TF-IDF + XGBoost | 0.751 | 0.876 | 0.827 | 0.856 |
| SBERT cosine (tanpa training) | 0.614 | 0.758 | 0.678 | 0.741 |
| SkillBridge-12 (desain lama) | 0.671 | 0.777 | 0.710 | 0.731 |
| SkillBridge-Hybrid | 0.793 | 0.912 | 0.870 | 0.821 |
| **SkillBridge-EW (dipakai API)** | 0.888 | 0.974 | 0.962 | 0.921 |

Model API: **SkillBridge-EW** (`[u, v, |u-v|, u*v]` → MLP 256-128-64-32), dipilih berdasarkan ROC-AUC validasi. Threshold keputusan (0.5044) dan gap threshold SKKNI (0.3671) ada di `model_meta.json`.

## Struktur penting

| File/folder | Isi |
|---|---|
| `main.py` | API FastAPI (match, match-multi, match-topk, mock-interview, fairness-report) |
| `skillbridge_v2.ipynb` / `skillbridge_v2.py` | Training dan evaluasi lengkap (sumber semua angka paper) |
| `skillbridge_savedmodel_v2/`, `skillbridge_v2.keras` | Model terlatih v2 |
| `model_meta.json` | Threshold keputusan dan gap threshold |
| `results/` | Semua metrik (CSV/JSON) dan gambar paper (300 dpi) |
| `logs/fit/` | Log TensorBoard (`tensorboard --logdir logs/fit`) |
| `data/real_cv/` | 43 CV asli teranonimkan + lembar anotasi (lihat di bawah) |
| `skillbridge_savedmodel/`, `skillbridge.keras`, `skillbridege.ipynb` | Versi 1 (arsip, jangan dipakai) |

## Studi CV asli (`data/real_cv/`)

- `realcv_43_anonymized.csv` — 43 CV mahasiswa yang sudah diizinkan pemiliknya; nama, email, telepon, URL, handle, alamat dan nomor identitas diganti tag. Pemetaan ID ↔ file asli disimpan terpisah di luar repo.
- `annotation_jobs.csv` — 12 lowongan asli untuk anotasi.
- `annotation_sheet_TEMPLATE.csv` — 516 pasangan CV × lowongan. Dua anotator mengisi kolom label (2 = cocok, 1 = sebagian, 0 = tidak cocok) secara terpisah, simpan sebagai `annotations_A.csv` dan `annotations_B.csv`, lalu hasil adjudikasi sebagai `annotations_final.csv`. Jalankan ulang notebook: kappa dan metrik CV asli dihitung otomatis.
- `model_scores_HIDDEN_from_annotators.csv` — skor model; **jangan diperlihatkan ke anotator**.

## Menjalankan

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
# buat file .env (JANGAN di-commit):  OPENROUTER_API_KEY=...
uvicorn main:app --reload    # http://127.0.0.1:8000/docs
```

Melatih ulang: `pip install -r requirements-train.txt`, lalu jalankan `skillbridge_v2.ipynb` dari awal (CPU cukup, beberapa menit).

## Keamanan

File `.env` pernah ter-commit (commit `ba51cbf`). API key lama harus dicabut di OpenRouter dan riwayat git dibersihkan (mis. `git filter-repo --path .env --invert-paths`) sebelum repo dipublikasikan.

## Data

Semua dataset, sumber aslinya, lisensi, dan cara melacaknya dijelaskan di [`data/DATA_CARD.md`](data/DATA_CARD.md):

| Dataset | File | Sumber asli |
|---|---|---|
| Resume sintetis (10.000) | `cleaned_training_data.csv` | https://www.kaggle.com/datasets/trendcart/resume-dataset (file `training_data.csv`, MIT) |
| Lowongan Glints (2.516) | `cleaned_job_5.csv` | https://github.com/simaremare/indonesia-job-vacancy-dataset (file `2015-2022/job-vacancy-dataset.csv`, CC0) — tiap baris dilacak lewat `data/job_postings_provenance.csv` |
| Unit SKKNI (662 baris, 412 kode) | `skkni_reference_clean.csv` | https://skkni.kemnaker.go.id — daftar kode di `data/skkni_unit_codes.csv` |
| CV nyata (43, anonim) | `data/real_cv/realcv_43_anonymized.csv` | Dikumpulkan tim dengan izin pemilik |

`skill_mapping_dictionary*.csv` hanya dari prototipe lama dan tidak dipakai model v2.
