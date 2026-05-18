#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Granola Model - Optimized Linear with Feature Selection
"""
import argparse, os, json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, BayesianRidge, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression
from scipy.optimize import differential_evolution
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

def read_and_clean_csv(path):
    raw = pd.read_csv(path, header=None)
    header_row = raw.iloc[1].astype(str).tolist()

    seen = {}
    cols = []
    for n in header_row:
        key = n.strip()
        if key == "" or key.lower() == "nan":
            key = "unnamed"
        count = seen.get(key, 0)
        cols.append(key if count == 0 else f"{key}_{count+1}")
        seen[key] = count + 1

    data = raw.iloc[2:].copy()
    data.columns = cols
    data = data.dropna(axis=1, how="all")

    first = data.iloc[0]
    def choose_name(cur, new):
        if isinstance(new, str) and any(c.isalpha() for c in new):
            return new.strip()
        return cur
    proposed = [choose_name(c, first.iloc[i]) for i, c in enumerate(data.columns)]
    
    seen2 = {}
    outcols = []
    for n in proposed:
        key = n
        count = seen2.get(key, 0)
        outcols.append(key if count == 0 else f"{key}_{count+1}")
        seen2[key] = count + 1
    data = data.iloc[1:].copy()
    data.columns = outcols

    cols = data.columns.tolist()
    if cols.count("Tekstur") >= 2:
        first_idx = cols.index("Tekstur")
        second_idx = first_idx + 1 + cols[first_idx+1:].index("Tekstur")
        cols[second_idx] = "Tekstur_2"
        data.columns = cols

    def to_float(s):
        if isinstance(s, str):
            s = s.strip().replace("%", "").replace(",", ".")
            try:
                return float(s)
            except:
                return np.nan
        return s

    def parse_ratio(s):
        if isinstance(s, str) and ":" in s:
            a, b = s.split(":")
            try:
                return float(a.replace(",", ".")) / float(b.replace(",", "."))
            except:
                return np.nan
        try:
            return float(str(s).replace(",", "."))
        except:
            return np.nan

    rename_map = {
        "Lama Fermentasi": "fermentation_time_h",
        "Suhu Panggang": "bake_temp_C",
        "Rasio Pemanis": "sweetener_ratio_honey_to_sugar",
        "Kadar Air": "moisture_pct",
        "Kadar Abu": "ash_pct",
        "Aktivitas Air": "water_activity",
        "Keasaman": "pH",
        "Tekstur": "instrument_texture",
        "L*": "L_star",
        "a*": "a_star",
        "b*": "b_star",
        "Penampilan": "sens_appearance",
        "Aroma": "sens_aroma",
        "Rasa": "sens_taste",
        "Tekstur_2": "sens_texture",
        "Overall": "sens_overall",
        "Warna cerah": "color_brightness",
        "Kemerataan warna": "color_uniformity",
        "Kilap visual": "color_gloss",
        "Aroma karamel": "aroma_caramel",
        "Aroma madu": "aroma_honey",
        "Off-aroma": "off_aroma",
        "Rasa Manis": "taste_sweetness",
        "Rasa Madu": "taste_honey",
        "Aftertaste": "aftertaste",
        "Crunchiness": "crunchiness",
        "Kekerasan": "hardness",
        "Kering vs lembap": "dry_vs_moist",
        "Bioavailabilitas": "bioavailability_pct"
    }

    for c in ["Lama Fermentasi", "Suhu Panggang"]:
        if c in data.columns:
            data[c] = data[c].apply(to_float)
    if "Rasio Pemanis" in data.columns:
        data["Rasio Pemanis"] = data["Rasio Pemanis"].apply(parse_ratio)

    data = data.rename(columns=rename_map)

    numeric_cols = [
        "bake_temp_C","fermentation_time_h","sweetener_ratio_honey_to_sugar",
        "moisture_pct","ash_pct","water_activity","pH","instrument_texture",
        "L_star","a_star","b_star","sens_appearance","sens_aroma","sens_taste",
        "sens_texture","sens_overall","color_brightness","color_uniformity","color_gloss",
        "aroma_caramel","aroma_honey","off_aroma","taste_sweetness","taste_honey",
        "aftertaste","crunchiness","hardness","dry_vs_moist","bioavailability_pct"
    ]
    for c in numeric_cols:
        if c in data.columns:
            data[c] = data[c].apply(to_float)

    if set(["color_brightness","color_uniformity","color_gloss"]).issubset(data.columns):
        data["sens_color"] = data[["color_brightness","color_uniformity","color_gloss"]].mean(axis=1)

    if "bioavailability_pct" not in data.columns:
        for c in data.columns[::-1]:
            if data[c].astype(str).str.contains("%").any():
                data["bioavailability_pct"] = data[c].apply(to_float)
                break
    
    # Convert ratio back to string format for interpretation
    if "sweetener_ratio_honey_to_sugar" in data.columns:
        data["sweetener_ratio_str"] = data["sweetener_ratio_honey_to_sugar"].apply(
            lambda x: f"{x:.1f}:1" if x >= 1 else f"1:{1/x:.1f}"
        )
    
    return data

def analyze_correlations(df):
    """Analisis korelasi antara fitur sensory dengan sensory overall"""
    print("\n" + "="*70)
    print("ANALISIS KORELASI - HUBUNGAN ANTARA FITUR SENSORY DENGAN SENSORY OVERALL")
    print("="*70)
    
    # Fitur sensory yang akan dianalisis
    sensory_features = [
        'sens_appearance', 'sens_aroma', 'sens_taste', 'sens_texture', 
        'sens_color', 'aroma_caramel', 'aroma_honey', 'taste_sweetness', 
        'taste_honey', 'crunchiness', 'hardness'
    ]
    
    # Filter hanya fitur yang ada di dataset
    available_features = [f for f in sensory_features if f in df.columns]
    
    correlations = {}
    p_values = {}
    
    print(f"{'FEATURE SENSORY':<25} {'KORELASI':<12} {'ARAH':<15} {'MAKNA'}")
    print("-" * 70)
    
    for feature in available_features:
        # Hapus rows dengan missing values
        valid_data = df[[feature, 'sens_overall']].dropna()
        if len(valid_data) < 3:  # Minimal 3 data points untuk korelasi
            continue
            
        corr, p_value = pearsonr(valid_data[feature], valid_data['sens_overall'])
        correlations[feature] = corr
        p_values[feature] = p_value
        
        # Tentukan arah korelasi
        if corr > 0:
            arah = "POSITIF ↑"
            if corr > 0.7:
                makna = "Sangat Kuat"
            elif corr > 0.5:
                makna = "Kuat"
            elif corr > 0.3:
                makna = "Sedang"
            else:
                makna = "Lemah"
        else:
            arah = "NEGATIF ↓"
            if corr < -0.7:
                makna = "Sangat Kuat"
            elif corr < -0.5:
                makna = "Kuat" 
            elif corr < -0.3:
                makna = "Sedang"
            else:
                makna = "Lemah"
        
        # Tanda + untuk positif
        corr_display = f"+{corr:.3f}" if corr > 0 else f"{corr:.3f}"
        
        print(f"{feature:<25} {corr_display:>12} {arah:<15} {makna}")
    
    # Tampilkan kesimpulan
    print("\n" + "="*70)
    print("KESIMPULAN KORELASI:")
    print("="*70)
    
    # Pisahkan korelasi positif dan negatif
    positive_corrs = [(f, c) for f, c in correlations.items() if c > 0]
    negative_corrs = [(f, c) for f, c in correlations.items() if c < 0]
    
    # Urutkan berdasarkan kekuatan (absolute value)
    positive_corrs.sort(key=lambda x: abs(x[1]), reverse=True)
    negative_corrs.sort(key=lambda x: abs(x[1]), reverse=True)
    
    print("KORELASI POSITIF (semakin BAIK fitur, semakin BAIK overall):")
    for feature, corr in positive_corrs[:3]:  # Top 3 positif
        print(f"  ✓ {feature}: {corr:+.3f}")
    
    print("\nKORELASI NEGATIF (semakin BAIK fitur, semakin BURUK overall):")
    for feature, corr in negative_corrs[:3]:  # Top 3 negatif
        print(f"  ⚠ {feature}: {corr:+.3f}")
    
    # Analisis khusus untuk korelasi negatif yang mencurigakan
    strong_negative = [f for f, c in correlations.items() if c < -0.4]
    if strong_negative:
        print(f"\n⚠ PERHATIAN: {len(strong_negative)} fitur memiliki korelasi NEGATIF kuat:")
        for feature in strong_negative:
            print(f"  - {feature}: {correlations[feature]:+.3f}")
        print("  → Perlu dicek: apakah skala penilaian terbalik?")
    
    return correlations, p_values

def create_correlation_plot(df, correlations, output_dir):
    """Buat visualisasi korelasi yang jelas menunjukkan positif/negatif"""
    try:
        # Ambil 4 fitur dengan korelasi terkuat (absolute value)
        sorted_features = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
        features_to_plot = [f[0] for f in sorted_features[:4]]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.ravel()
        
        # Warna berbeda untuk positif vs negatif
        colors = ['green' if correlations[f] > 0 else 'red' for f in features_to_plot]
        
        for i, (feature, color) in enumerate(zip(features_to_plot, colors)):
            if i >= 4:
                break
                
            # Hapus missing values
            valid_data = df[[feature, 'sens_overall']].dropna()
            
            axes[i].scatter(valid_data[feature], valid_data['sens_overall'], 
                          alpha=0.7, s=80, color=color)
            axes[i].set_xlabel(feature, fontweight='bold')
            axes[i].set_ylabel('Sensory Overall', fontweight='bold')
            
            # Judul dengan info korelasi
            corr = correlations[feature]
            direction = "POSITIF" if corr > 0 else "NEGATIF"
            axes[i].set_title(f'{feature}\nKorelasi: {corr:+.3f} ({direction})', 
                            color=color, fontweight='bold')
            
            # Tambah trend line dengan warna sesuai arah
            if len(valid_data) > 1:
                z = np.polyfit(valid_data[feature], valid_data['sens_overall'], 1)
                p = np.poly1d(z)
                axes[i].plot(valid_data[feature], p(valid_data[feature]), 
                           color=color, linestyle='--', alpha=0.8, linewidth=2)
            
            # Tambah grid untuk readability
            axes[i].grid(True, alpha=0.3)
        
        # Sembunyikan axes yang tidak terpakai
        for i in range(len(features_to_plot), 4):
            axes[i].set_visible(False)
        
        plt.suptitle('ANALISIS KORELASI: HUBUNGAN FITUR SENSORY DENGAN SENSORY OVERALL\n'
                    '🟢 Hijau = Korelasi Positif | 🔴 Merah = Korelasi Negatif', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'correlation_analysis.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Visualisasi korelasi disimpan: {os.path.join(output_dir, 'correlation_analysis.png')}")
        
    except Exception as e:
        print(f"Tidak bisa membuat plot korelasi: {e}")

def create_optimized_features(df):
    """Feature engineering yang sangat hati-hati untuk dataset kecil"""
    df = df.copy()
    
    # Hanya fitur dasar + interaksi yang paling meaningful
    base_features = [
        "bake_temp_C", "fermentation_time_h", "sweetener_ratio_honey_to_sugar"
    ]
    
    # Physical-chemical features yang tersedia
    physchem_features = [
        "moisture_pct", "ash_pct", "water_activity", "pH", "instrument_texture"
    ]
    
    # Hanya 2 interaksi paling penting
    df['temp_time'] = df['bake_temp_C'] * df['fermentation_time_h']
    df['temp_sweet'] = df['bake_temp_C'] * df['sweetener_ratio_honey_to_sugar']
    
    # Quadratic terms hanya untuk yang paling penting
    df['temp_squared'] = df['bake_temp_C'] ** 2
    df['sweetener_squared'] = df['sweetener_ratio_honey_to_sugar'] ** 2
    
    interaction_features = ['temp_time', 'temp_sweet', 'temp_squared', 'sweetener_squared']
    
    # Gabungkan semua fitur
    all_features = base_features + [f for f in physchem_features if f in df.columns] + interaction_features
    
    print(f"Total features: {len(all_features)}")
    return df, all_features

def make_optimized_model_with_selection(model_type='ridge', k=8):
    """Model linear dengan feature selection"""
    if model_type == 'ridge':
        return Pipeline([
            ("scaler", StandardScaler()),
            ("selector", SelectKBest(score_func=f_regression, k=k)),
            ("model", Ridge(alpha=2.0, random_state=42))
        ])
    elif model_type == 'bayesian':
        return Pipeline([
            ("scaler", StandardScaler()),
            ("selector", SelectKBest(score_func=f_regression, k=k)),
            ("model", BayesianRidge())
        ])
    elif model_type == 'elasticnet':
        return Pipeline([
            ("scaler", StandardScaler()),
            ("selector", SelectKBest(score_func=f_regression, k=k)),
            ("model", ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42, max_iter=5000))
        ])

def fit_optimized_linear_models_with_selection(df):
    """Training dengan model linear yang dioptimalkan dan feature selection"""
    df, features = create_optimized_features(df)
    
    print(f"Using optimized features: {features}")
    
    # Prepare data
    X = df[features].astype(float).values
    y_bio = df["bioavailability_pct"].astype(float).values
    y_sens = df["sens_overall"].astype(float).values
    
    print(f"Data shape - X: {X.shape}, y_bio: {y_bio.shape}, y_sens: {y_sens.shape}")
    
    # Coba beberapa model linear dan pilih yang terbaik
    model_types = ['ridge', 'bayesian', 'elasticnet']
    best_bio_score = -np.inf
    best_sens_score = -np.inf
    best_bio_model = None
    best_sens_model = None
    best_bio_type = ''
    best_sens_type = ''
    
    # Coba beberapa nilai k untuk feature selection
    k_values = [6, 8, 10]
    
    print("\nComparing linear models with feature selection...")
    
    for model_type in model_types:
        for k in k_values:
            y_true_bio, y_pred_bio = [], []
            y_true_sens, y_pred_sens = [], []
            
            loo = LeaveOneOut()
            
            for train_idx, test_idx in loo.split(X):
                X_train, X_test = X[train_idx], X[test_idx]
                y_bio_train, y_bio_test = y_bio[train_idx], y_bio[test_idx]
                y_sens_train, y_sens_test = y_sens[train_idx], y_sens[test_idx]
                
                # Bioavailability model
                bio_model = make_optimized_model_with_selection(model_type, k)
                bio_model.fit(X_train, y_bio_train)
                bio_pred = bio_model.predict(X_test)
                
                # Sensory model
                sens_model = make_optimized_model_with_selection(model_type, k)
                sens_model.fit(X_train, y_sens_train)
                sens_pred = sens_model.predict(X_test)
                
                y_true_bio.extend(y_bio_test)
                y_pred_bio.extend(bio_pred)
                y_true_sens.extend(y_sens_test)
                y_pred_sens.extend(sens_pred)
            
            bio_r2 = r2_score(y_true_bio, y_pred_bio)
            sens_r2 = r2_score(y_true_sens, y_pred_sens)
            
            print(f"  {model_type:12s} k={k}: Bio R² = {bio_r2:.3f}, Sens R² = {sens_r2:.3f}")
            
            if bio_r2 > best_bio_score:
                best_bio_score = bio_r2
                best_bio_model = make_optimized_model_with_selection(model_type, k)
                best_bio_type = model_type
                best_bio_k = k
                
            if sens_r2 > best_sens_score:
                best_sens_score = sens_r2
                best_sens_model = make_optimized_model_with_selection(model_type, k)
                best_sens_type = model_type
                best_sens_k = k
    
    print(f"\nBest model for bioavailability: {best_bio_type} with k={best_bio_k} (R² = {best_bio_score:.3f})")
    print(f"Best model for sensory: {best_sens_type} with k={best_sens_k} (R² = {best_sens_score:.3f})")
    
    # Train final best models on all data
    best_bio_model.fit(X, y_bio)
    best_sens_model.fit(X, y_sens)
    
    # Final LOO evaluation dengan model terbaik
    y_true_bio_final, y_pred_bio_final = [], []
    y_true_sens_final, y_pred_sens_final = [], []
    
    loo = LeaveOneOut()
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_bio_train, y_bio_test = y_bio[train_idx], y_bio[test_idx]
        y_sens_train, y_sens_test = y_sens[train_idx], y_sens[test_idx]
        
        # Gunakan model terbaik untuk setiap target
        temp_bio_model = make_optimized_model_with_selection(best_bio_type, best_bio_k)
        temp_bio_model.fit(X_train, y_bio_train)
        bio_pred = temp_bio_model.predict(X_test)
        
        temp_sens_model = make_optimized_model_with_selection(best_sens_type, best_sens_k)
        temp_sens_model.fit(X_train, y_sens_train)
        sens_pred = temp_sens_model.predict(X_test)
        
        y_true_bio_final.extend(y_bio_test)
        y_pred_bio_final.extend(bio_pred)
        y_true_sens_final.extend(y_sens_test)
        y_pred_sens_final.extend(sens_pred)
    
    def summarize(name, yt, yp):
        yt = np.array(yt); yp = np.array(yp)
        mae = mean_absolute_error(yt, yp)
        r2 = r2_score(yt, yp)
        
        y_range = np.max(yt) - np.min(yt)
        mae_relative = mae / y_range * 100
        
        print(f"{name:25s}: MAE = {mae:.3f} ({mae_relative:.1f}% of range), R² = {r2:.3f}")
        
        return {
            "target": name,
            "MAE": float(mae),
            "R2": float(r2),
            "y_true_min": float(np.min(yt)),
            "y_true_max": float(np.max(yt)),
            "n_samples": len(yt),
            "mae_relative_percent": float(mae_relative)
        }
    
    print("\n" + "="*50)
    print("FINAL OPTIMIZED LINEAR MODEL WITH FEATURE SELECTION PERFORMANCE")
    print("="*50)
    
    metrics_bio = summarize("bioavailability_pct", y_true_bio_final, y_pred_bio_final)
    metrics_sens = summarize("sens_overall", y_true_sens_final, y_pred_sens_final)
    
    metrics = [metrics_bio, metrics_sens]
    
    return {
        "metrics": metrics,
        "bio_model": best_bio_model,
        "sens_model": best_sens_model,
        "features": features,
        "best_bio_type": best_bio_type,
        "best_sens_type": best_sens_type,
        "best_bio_k": best_bio_k,
        "best_sens_k": best_sens_k
    }

def predict_optimized_with_selection(models, x):
    """Prediksi dengan model teroptimasi dan feature selection"""
    bio_model = models["bio_model"]
    sens_model = models["sens_model"]
    features = models["features"]
    
    # Pastikan input dalam bounds realistis
    temp, time, sweetener = x[0], x[1], x[2]
    temp = max(130, min(150, temp))
    time = max(24, min(72, time))
    sweetener = max(0.5, min(2.0, sweetener))
    
    # Buat feature vector
    feature_vector = []
    for feature in features:
        if feature == "bake_temp_C":
            feature_vector.append(temp)
        elif feature == "fermentation_time_h":
            feature_vector.append(time)
        elif feature == "sweetener_ratio_honey_to_sugar":
            feature_vector.append(sweetener)
        elif feature == "temp_time":
            feature_vector.append(temp * time)
        elif feature == "temp_sweet":
            feature_vector.append(temp * sweetener)
        elif feature == "temp_squared":
            feature_vector.append(temp ** 2)
        elif feature == "sweetener_squared":
            feature_vector.append(sweetener ** 2)
        else:
            # Untuk fitur fisikokimia, gunakan nilai 0 (akan di-scaling)
            feature_vector.append(0.0)
    
    feature_vector = np.array(feature_vector).reshape(1, -1)
    
    # Prediksi
    bio = float(bio_model.predict(feature_vector)[0])
    sens = float(sens_model.predict(feature_vector)[0])
    
    # Apply realistic constraints - lebih ketat
    bio = max(30, min(90, bio))
    sens = max(2.5, min(4.5, sens))
    
    return bio, sens, sweetener

def objective_balanced(models, x):
    """Objective function yang seimbang dengan penalty lebih ketat"""
    bio, sens, _ = predict_optimized_with_selection(models, x)
    bio_norm = (bio - 30) / (90 - 30)
    sens_norm = (sens - 2.5) / (4.5 - 2.5)
    score = 0.5 * bio_norm + 0.5 * sens_norm
    
    # Penalty untuk values yang terlalu ekstrem
    penalty = 0
    temp, time, sweetener = x[0], x[1], x[2]
    if temp > 147: penalty += (temp - 147) * 0.2
    if time > 60: penalty += (time - 60) * 0.1
    if sweetener > 1.6: penalty += (sweetener - 1.6) * 0.3
    
    return -(score - penalty)

def optimize_linear_with_selection(models, bounds):
    """Optimisasi untuk model linear dengan feature selection"""
    best_score = -np.inf
    best_x = None
    rng = np.random.RandomState(42)
    
    for i in range(2000):
        x_candidate = [
            rng.normal(142, 5),
            rng.normal(48, 10),
            rng.normal(1.3, 0.3)
        ]
        
        # Pastikan dalam bounds
        x_candidate[0] = max(bounds[0][0], min(bounds[0][1], x_candidate[0]))
        x_candidate[1] = max(bounds[1][0], min(bounds[1][1], x_candidate[1]))
        x_candidate[2] = max(bounds[2][0], min(bounds[2][1], x_candidate[2]))
        
        try:
            score = -objective_balanced(models, x_candidate)
            
            if score > best_score:
                best_score = score
                best_x = x_candidate.copy()
                
        except Exception as e:
            continue
    
    if best_x is None:
        best_x = [(b[0] + b[1]) / 2 for b in bounds]
    
    bio_opt, sens_opt, ratio_opt = predict_optimized_with_selection(models, best_x)
    return best_x, bio_opt, sens_opt, ratio_opt

def format_ratio(ratio_value):
    """Format rasio menjadi string X:Y yang benar"""
    if ratio_value >= 1:
        return f"{ratio_value:.1f}:1"
    else:
        return f"1:{1/ratio_value:.1f}"
    
def main():
    ap = argparse.ArgumentParser(description='Granola Model - Optimized Linear with Feature Selection')
    ap.add_argument("--csv", required=True, help="Path ke CSV dataset")
    ap.add_argument("--outdir", default="results_optimized_linear_selection", help="Folder output")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("Loading and cleaning data...")
    df = read_and_clean_csv(args.csv)
    print(f"Data shape: {df.shape}")
    
    # TAMBAHAN: Analisis korelasi dengan penekanan pada positif/negatif
    print("\n" + "🔍" * 30)
    print("🔍 ANALISIS KORELASI SENSORY")
    print("🔍" * 30)
    
    correlations, p_values = analyze_correlations(df)
    create_correlation_plot(df, correlations, args.outdir)
    
    print("\nTraining OPTIMIZED LINEAR models with feature selection...")
    models = fit_optimized_linear_models_with_selection(df)
    
    # [BAGIAN LAINNYA TETAP SAMA...]
    # Optimization, reporting, dll.

if __name__ == "__main__":
    main()