# Klasifikasi Pneumonia dari Citra X-ray Dada: ViT vs Swin Transformer

Proyek skripsi: analisis komparatif Vision Transformer (ViT) dan Swin Transformer dengan *fine-tuning* untuk klasifikasi multi-label pada citra X-ray dada (12 label, termasuk pneumonia), disertai aplikasi web Flask dengan visualisasi Grad-CAM.

## Isi

| Folder | Isi |
|---|---|
| `notebooks/` | Eksperimen *baseline* dan *fine-tuning* untuk ViT dan Swin |
| `webapp/` | Aplikasi Flask: unggah X-ray, lihat probabilitas 12 label dan Grad-CAM (model Swin) |

## Hasil model setelah *fine-tuning*

| Metrik | ViT | Swin |
|---|---|---|
| AUC validasi terbaik | 0,775 | 0,783 |
| F1 *micro average* | 0,54 | 0,55 |
| F1 *macro average* | 0,24 | 0,25 |
| Recall kelas Pneumonia | 0,01 | 0,01 |

Swin sedikit lebih unggul. **Keterbatasan penting:** recall kelas Pneumonia sangat rendah pada ambang klasifikasi di notebook, kemungkinan karena data tidak seimbang. Model ini belum layak dipakai untuk mendeteksi pneumonia.

## Eksperimen awal (klasifikasi biner)

`notebooks/eksperimen_awal_vit_swin.ipynb` membandingkan ViT dan Swin untuk dua kelas (Normal dan Pneumonia). Akurasi kedua model pada 430 data uji adalah 95% dan 97%. Eksperimen ini memakai data dan tugas yang berbeda dari tabel 12 label di atas, jadi angkanya tidak bisa dibandingkan langsung.

## Evaluasi dua kelas pada 624 data uji

`notebooks/SKRIPSI_Analisis_Komparatif_..._X-ray_Dada.ipynb` mengevaluasi kedua model untuk kelas Normal dan Pneumonia.

| Model | Akurasi | Recall Pneumonia | F1 *macro* |
|---|---|---|---|
| ViT | 89% | 0,99 | 0,88 |
| Swin | 79% | 1,00 | 0,73 |

Angka tiap eksperimen berbeda karena data dan tugasnya berbeda.

## Menjalankan aplikasi web

Bobot model (`swin_finetune.pth`) tidak disertakan karena ukurannya besar. Latih dengan `notebooks/swin_finetuning.ipynb`, lalu simpan sebagai `webapp/model/swin_finetune.pth`.

```bash
cd webapp
pip install -r requirements.txt
python app.py
```

## Data

Dataset dan gambar X-ray tidak disertakan. Ambil dari penyedia aslinya dan ikuti lisensinya.

> Proyek ini untuk penelitian dan pembelajaran, **bukan alat diagnosis medis**.
