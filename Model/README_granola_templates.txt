# Granola ANN Templates
Generated on 2025-10-02T07:42:12

## Master File: granola_master_template.csv
Columns:
- suhu (°C) — suhu pemanggangan, contoh: 140
- lama_fermentasi (jam) — contoh: 24
- rasio_pemanis (madu:gula) — angka rasio, misal 1:2 => 0.5; 2:1 => 2.0
- tekstur (1–5)
- pH
- kadar_abu (%)
- kadar_air (%)
- warna (1–5, persepsi panelis)
- bioavailabilitas (%) — hasil uji in vitro
- skor_sensori (1–5) — RATA panelis

## Model 1: granola_model1_template.csv
Inputs: suhu, lama_fermentasi, rasio_pemanis
Targets: tekstur, pH, kadar_abu, kadar_air, warna

## Model 2: granola_model2_template.csv
Inputs: suhu, lama_fermentasi, rasio_pemanis, tekstur, pH, kadar_abu, kadar_air, warna
Targets: bioavailabilitas, skor_sensori

Tips:
- Gunakan satuan konsisten. rasio_pemanis adalah angka (madu:gula), bukan string.
- Boleh mengosongkan kolom yang belum terukur; pipeline di skrip akan melatih model per-target dengan data yang tersedia.
- Minimal 12–15 titik data per target disarankan untuk stabilitas.

python granola_ann_pipeline.py --csv granola_master_from_raw.csv --optimize --verbose
python granola_ann_pipeline_honeyfrac.py --csv granola_master_from_raw_v5.csv --optimize --verbose
python granola_ann_pipeline_honeyfrac.py --csv granola_master_from_raw_v5.csv --optimize --sensory_min 4.5 --auto_bounds --penalty 0.15 --w_bio 0.7 --plots --verbose

Optimasi + simpan 10 kandidat terbaik ke file CSV
python granola_ann_pipeline_honeyfrac_export.py --csv granola_master_from_raw_v5.csv `
  --optimize --auto_bounds --penalty 0.2 --w_bio 0.6 --sensory_min 4.5 `
  --topn 10 --export results_top10.csv --verbose


# 1) Training + ringkasan model (tanpa optimasi)
python granola_ann_pipeline_honeyfrac.py --csv granola_master_from_raw_v5.csv --verbose

# 2) Optimasi + simpan 10 kandidat terbaik
python granola_ann_pipeline_honeyfrac.py --csv granola_master_from_raw_v5.csv `
  --optimize --auto_bounds --penalty 0.2 --w_bio 0.6 --sensory_min 4.5 `
  --topn 10 --export results_top10.csv --verbose

# 3) Uji tanpa intermediates (langsung input -> final)
python granola_ann_pipeline_honeyfrac.py --csv granola_master_from_raw_v5.csv --no_intermediate --optimize --verbose

python granola_enhanced.py --csv dataset.csv --outdir hasil_nonanalisis