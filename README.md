# AnnGranola

Repositori ini berisi eksperimen pemodelan dan optimasi formula granola menggunakan machine learning. Fokus utamanya adalah memprediksi kualitas fisikokimia, bioavailabilitas, dan preferensi sensori berdasarkan parameter proses seperti suhu panggang, lama fermentasi, dan rasio pemanis.

Project ini memiliki beberapa versi pipeline:

- `Model/` untuk eksperimen utama berbasis dataset dummy/terstruktur.
- `ai_model/` untuk varian model yang lebih sederhana dan patched.
- `model_real/` untuk analisis menggunakan data penelitian riil.

## Tujuan Project

- Membersihkan dan menyeragamkan dataset granola.
- Melatih model prediksi untuk bioavailabilitas dan skor sensori.
- Membandingkan beberapa pendekatan model.
- Mencari kombinasi parameter proses yang paling optimal.
- Menghasilkan file output berupa metrik evaluasi, laporan JSON, CSV hasil optimasi, dan visualisasi.

## Struktur Folder

```text
AnnGranola/
├── Dataset/
├── Model/
│   ├── granola_ann_pipeline.py
│   ├── granola_traditional.py
│   ├── correlation.py
│   ├── dataset.csv
│   ├── results_final/
│   ├── hasil_traditional/
│   └── hasil_korelasi/
├── ai_model/
│   ├── granola_enhanced_patched.py
│   └── dataset.csv
├── model_real/
│   ├── ann.py
│   ├── traditional_enhanced.py
│   ├── analyis.py
│   ├── outputs_balanced/
│   ├── ann/
│   └── linear ridge/
└── README.md
```

## Dependensi

Project ini menggunakan Python 3 dan library data science umum. Dari isi script yang ada, dependensi minimumnya adalah:

- `numpy`
- `pandas`
- `scikit-learn`
- `scipy`
- `matplotlib`
- `seaborn`

Instalasi cepat:

```bash
pip install numpy pandas scikit-learn scipy matplotlib seaborn
```

## Dataset

Beberapa file CSV di repositori ini menggunakan format hasil ekspor tabel dengan header bertingkat, sehingga script sudah menyertakan fungsi pembersihan kolom secara otomatis.

Contoh data yang dipakai:

- `Model/dataset.csv`
- `ai_model/dataset.csv`
- `model_real/Data Riil Penelitian Granola Lokal - Fisikokimia & Bioavailabilitas.csv`
- `model_real/Data Riil Penelitian Granola Lokal - Sensori RATA.csv`

## Cara Menjalankan

### 1. Pipeline ANN robust pada folder `Model`

Script ini memproses dataset, melatih model robust, lalu menyimpan metrik dan hasil optimasi.

```bash
cd Model
python granola_ann_pipeline.py --csv dataset.csv --outdir results_final
```

Output utama:

- `results_final/metrics_robust_fixed.csv`
- `results_final/best_process_robust.csv`
- `results_final/comprehensive_report_robust.json`

### 2. Pipeline model tradisional / linear pada folder `Model`

Script ini memakai pendekatan linear dengan feature selection untuk dataset kecil.

```bash
cd Model
python granola_traditional.py --csv dataset.csv --outdir hasil_traditional
```

Output utama:

- `hasil_traditional/metrics_optimized_linear_selection.csv`
- `hasil_traditional/best_process_optimized_linear_selection.csv`
- `hasil_traditional/comprehensive_report_optimized_linear_selection.json`

### 3. Analisis korelasi

Untuk melihat hubungan antar variabel dan menyimpan plot korelasi:

```bash
cd Model
python correlation.py --csv dataset.csv --outdir hasil_korelasi
```

Contoh output:

- `hasil_korelasi/correlation_analysis.png`

### 4. Model patched pada folder `ai_model`

Versi ini cocok jika ingin mencoba pipeline alternatif yang lebih ringkas.

```bash
cd ai_model
python granola_enhanced_patched.py --csv dataset.csv --outdir results_elasticnet
```

Output utama:

- `results_elasticnet/metrics_elasticnet.csv`
- `results_elasticnet/best_process_elasticnet.csv`
- `results_elasticnet/comprehensive_report_elasticnet.json`

### 5. Data penelitian riil dengan ANN

Script ini memakai dua dataset terpisah: fisikokimia-bioavailabilitas dan sensori.

```bash
cd model_real
python ann.py --bio "Data Riil Penelitian Granola Lokal - Fisikokimia & Bioavailabilitas.csv" --sens "Data Riil Penelitian Granola Lokal - Sensori RATA.csv" --outdir outputs_balanced
```

Output yang umumnya dihasilkan:

- `outputs_balanced/bio_metrics_oof.csv`
- `outputs_balanced/sensory_metrics_oof.csv`
- `outputs_balanced/optimal_formula_ml.csv`
- `outputs_balanced/bio_true_vs_pred.png`
- `outputs_balanced/sensory_true_vs_pred.png`

## Ringkasan Metode

Secara umum pipeline di repositori ini melakukan langkah berikut:

1. Membaca CSV dan membersihkan nama kolom.
2. Mengubah nilai numerik, persen, dan rasio pemanis ke format yang konsisten.
3. Melakukan feature engineering sederhana.
4. Melatih model regresi untuk target fisikokimia, bioavailabilitas, dan sensori.
5. Mengevaluasi performa model dengan metrik seperti `R2`, `MAE`, `RMSE`, Pearson, dan Spearman.
6. Menjalankan optimasi parameter proses untuk memperoleh formula terbaik.

## Catatan

- Beberapa script masih berupa eksperimen dan memiliki gaya penulisan yang berbeda antar folder.
- Nama file di `model_real/` dan `Model/` menunjukkan bahwa project ini berkembang secara bertahap dari data dummy ke data riil.
- Folder output sudah berisi contoh hasil sehingga bisa dipakai sebagai referensi bentuk keluaran program.

## Saran Pengembangan

- Tambahkan `requirements.txt` agar instalasi dependensi lebih konsisten.
- Rapikan penamaan file, misalnya `analyis.py` jika memang dimaksud sebagai `analysis.py`.
- Tambahkan notebook atau dokumentasi metodologi jika project ini akan dipresentasikan atau dipublikasikan.

## Author

README ini disusun berdasarkan struktur dan script yang saat ini ada di repositori `AnnGranola`.
