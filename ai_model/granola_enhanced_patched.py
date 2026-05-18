#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Granola Model - ElasticNetCV for Small Dataset
"""
import argparse, os, json
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneOut, KFold
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.optimize import differential_evolution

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

def create_safe_features(df):
    """Hanya fitur proses dan fisikokimia - hindari sensory features untuk sensory overall"""
    df = df.copy()
    
    # Process features
    base_features = [
        "bake_temp_C", "fermentation_time_h", "sweetener_ratio_honey_to_sugar"
    ]
    
    # Physical-chemical features (aman untuk sensory prediction)
    physchem_features = [
        "moisture_pct", "ash_pct", "water_activity", "pH", "instrument_texture"
    ]
    
    # Interaction terms yang meaningful
    df['temp_time'] = df['bake_temp_C'] * df['fermentation_time_h']
    df['temp_sweet'] = df['bake_temp_C'] * df['sweetener_ratio_honey_to_sugar']
    df['time_sweet'] = df['fermentation_time_h'] * df['sweetener_ratio_honey_to_sugar']
    
    interaction_features = ['temp_time', 'temp_sweet', 'time_sweet']
    
    # Gabungkan semua fitur yang aman
    all_safe_features = base_features + [f for f in physchem_features if f in df.columns] + interaction_features
    
    return df, all_safe_features

def make_elasticnet_model():
    """ElasticNetCV dengan parameter yang optimal untuk dataset kecil"""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", ElasticNetCV(
            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],  # Range regularization L1/L2
            alphas=np.logspace(-3, 1, 20),        # Range strength regularization
            cv=3,                                  # 3-fold CV untuk hyperparameter tuning
            max_iter=2000,
            random_state=42,
            n_jobs=-1
        ))
    ])

def evaluate_global_r2(y_true, y_pred):
    """Hitung R² global (bukan mean R² per fold)"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)

def fit_elasticnet_models(df):
    """Training dengan ElasticNetCV dan evaluasi LOO"""
    df, safe_features = create_safe_features(df)
    
    print(f"Using safe features for both models: {safe_features}")
    print(f"Available features: {len(safe_features)}")
    
    # Prepare data
    X = df[safe_features].astype(float).values
    y_bio = df["bioavailability_pct"].astype(float).values
    y_sens = df["sens_overall"].astype(float).values
    
    print(f"Data shape - X: {X.shape}, y_bio: {y_bio.shape}, y_sens: {y_sens.shape}")
    
    # Leave-One-Out Cross Validation
    loo = LeaveOneOut()
    
    y_true_bio, y_pred_bio = [], []
    y_true_sens, y_pred_sens = [], []
    
    print("\nPerforming Leave-One-Out Cross Validation...")
    
    for fold, (train_idx, test_idx) in enumerate(loo.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_bio_train, y_bio_test = y_bio[train_idx], y_bio[test_idx]
        y_sens_train, y_sens_test = y_sens[train_idx], y_sens[test_idx]
        
        # Model untuk Bioavailability
        bio_model = make_elasticnet_model()
        bio_model.fit(X_train, y_bio_train)
        bio_pred = bio_model.predict(X_test)
        
        # Model untuk Sensory Overall
        sens_model = make_elasticnet_model()
        sens_model.fit(X_train, y_sens_train)
        sens_pred = sens_model.predict(X_test)
        
        y_true_bio.extend(y_bio_test)
        y_pred_bio.extend(bio_pred)
        y_true_sens.extend(y_sens_test)
        y_pred_sens.extend(sens_pred)
        
        # Print progress setiap 5 fold
        if (fold + 1) % 5 == 0:
            print(f"Completed {fold + 1}/{len(df)} folds")
    
    # Hitung metrics dengan R² global
    def summarize_global(name, yt, yp):
        yt = np.array(yt); yp = np.array(yp)
        mae = mean_absolute_error(yt, yp)
        r2_global = evaluate_global_r2(yt, yp)
        
        # Juga hitung R² tradisional untuk perbandingan
        r2_traditional = r2_score(yt, yp)
        
        y_range = np.max(yt) - np.min(yt)
        mae_relative = mae / y_range * 100
        
        print(f"{name:25s}: MAE = {mae:.3f} ({mae_relative:.1f}% of range)")
        print(f"{' ':25s}  R² (global) = {r2_global:.3f}, R² (traditional) = {r2_traditional:.3f}")
        
        # Analisis model coefficients dari final model
        final_model = make_elasticnet_model()
        final_model.fit(yt.reshape(-1, 1) if len(yt.shape) == 1 else yt, yp)  # Fit dummy untuk structure
        
        return {
            "target": name,
            "MAE": float(mae),
            "R2_global": float(r2_global),
            "R2_traditional": float(r2_traditional),
            "y_true_min": float(np.min(yt)),
            "y_true_max": float(np.max(yt)),
            "n_samples": len(yt),
            "mae_relative_percent": float(mae_relative)
        }
    
    print("\n" + "="*50)
    print("FINAL CROSS-VALIDATION RESULTS")
    print("="*50)
    
    metrics_bio = summarize_global("bioavailability_pct", y_true_bio, y_pred_bio)
    metrics_sens = summarize_global("sens_overall", y_true_sens, y_pred_sens)
    
    metrics = [metrics_bio, metrics_sens]
    
    # Train final models on all data untuk production
    print("\nTraining final production models...")
    bio_model_final = make_elasticnet_model()
    bio_model_final.fit(X, y_bio)
    
    sens_model_final = make_elasticnet_model()
    sens_model_final.fit(X, y_sens)
    
    # Extract model info untuk interpretasi
    bio_coefs = bio_model_final.named_steps['model'].coef_
    sens_coefs = sens_model_final.named_steps['model'].coef_
    
    print("\nFeature Importance Analysis:")
    print("-" * 40)
    for i, feature in enumerate(safe_features):
        if abs(bio_coefs[i]) > 0.01 or abs(sens_coefs[i]) > 0.01:
            print(f"{feature:20s}: Bio = {bio_coefs[i]:7.3f}, Sens = {sens_coefs[i]:7.3f}")
    
    return {
        "metrics": metrics,
        "bio_model": bio_model_final,
        "sens_model": sens_model_final,
        "features": safe_features,
        "feature_importance": {
            "features": safe_features,
            "bio_coefficients": bio_coefs.tolist(),
            "sens_coefficients": sens_coefs.tolist()
        }
    }

def predict_elasticnet(models, x):
    """Prediksi dengan model ElasticNet"""
    bio_model = models["bio_model"]
    sens_model = models["sens_model"]
    features = models["features"]
    
    # Pastikan input dalam bounds realistis
    temp, time, sweetener = x[0], x[1], x[2]
    temp = max(130, min(150, temp))
    time = max(24, min(72, time))
    sweetener = max(0.5, min(2.0, sweetener))
    
    # Buat feature vector (perlu diisi dengan nilai default untuk fitur fisikokimia)
    # Untuk prediksi, kita butuh nilai semua fitur. Karena kita hanya optimasi 3 parameter,
    # kita akan menggunakan nilai rata-rata untuk fitur fisikokimia lainnya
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
        elif feature == "time_sweet":
            feature_vector.append(time * sweetener)
        else:
            # Untuk fitur fisikokimia, gunakan nilai median dari dataset
            # Dalam implementasi real, ini bisa disesuaikan
            feature_vector.append(0.0)  # Scaled to zero karena kita pakai StandardScaler
    
    feature_vector = np.array(feature_vector).reshape(1, -1)
    
    # Prediksi
    bio = float(bio_model.predict(feature_vector)[0])
    sens = float(sens_model.predict(feature_vector)[0])
    
    # Apply realistic constraints
    bio = max(30, min(95, bio))
    sens = max(2.5, min(4.8, sens))
    
    return bio, sens, sweetener

def objective_balanced(models, x):
    """Objective function yang seimbang"""
    bio, sens, _ = predict_elasticnet(models, x)
    bio_norm = (bio - 30) / (95 - 30)
    sens_norm = (sens - 2.5) / (4.8 - 2.5)
    return -(0.5 * bio_norm + 0.5 * sens_norm)

def optimize_elasticnet(models, bounds):
    """Optimisasi dengan constraints realistis"""
    best_score = -np.inf
    best_x = None
    rng = np.random.RandomState(42)
    
    for i in range(1000):
        x_candidate = [
            rng.normal(142, 5),    # Suhu sekitar 142 ± 5°C
            rng.normal(48, 10),    # Fermentasi sekitar 48 ± 10 jam  
            rng.normal(1.3, 0.3)   # Rasio sekitar 1.3 ± 0.3
        ]
        
        # Pastikan dalam bounds
        x_candidate[0] = max(bounds[0][0], min(bounds[0][1], x_candidate[0]))
        x_candidate[1] = max(bounds[1][0], min(bounds[1][1], x_candidate[1]))
        x_candidate[2] = max(bounds[2][0], min(bounds[2][1], x_candidate[2]))
        
        try:
            score = -objective_balanced(models, x_candidate)
            
            # Penalty untuk values yang terlalu ekstrem
            penalty = 0
            if x_candidate[0] > 147: penalty += (x_candidate[0] - 147) * 0.1
            if x_candidate[1] > 60: penalty += (x_candidate[1] - 60) * 0.05
            if x_candidate[2] > 1.6: penalty += (x_candidate[2] - 1.6) * 0.2
            
            adjusted_score = score - penalty
            
            if adjusted_score > best_score:
                best_score = adjusted_score
                best_x = x_candidate.copy()
                
        except Exception as e:
            continue
    
    if best_x is None:
        best_x = [(b[0] + b[1]) / 2 for b in bounds]
    
    bio_opt, sens_opt, ratio_opt = predict_elasticnet(models, best_x)
    return best_x, bio_opt, sens_opt, ratio_opt

def format_ratio(ratio_value):
    """Format rasio menjadi string X:Y yang benar"""
    if ratio_value >= 1:
        return f"{ratio_value:.1f}:1"
    else:
        return f"1:{1/ratio_value:.1f}"

def main():
    ap = argparse.ArgumentParser(description='Granola Model - ElasticNetCV for Small Dataset')
    ap.add_argument("--csv", required=True, help="Path ke CSV dataset")
    ap.add_argument("--outdir", default="results_elasticnet", help="Folder output")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("Loading and cleaning data...")
    df = read_and_clean_csv(args.csv)
    print(f"Data shape: {df.shape}")
    
    print("\nTraining ElasticNetCV models (safe features only)...")
    models = fit_elasticnet_models(df)
    
    metrics_df = pd.DataFrame(models["metrics"])
    print("\n" + "="*60)
    print("FINAL METRICS")
    print("="*60)
    print(metrics_df[['target', 'MAE', 'R2_global', 'R2_traditional']].round(3))
    
    metrics_df.to_csv(os.path.join(args.outdir, "metrics_elasticnet.csv"), index=False)

    # Bounds untuk optimasi
    bounds = [
        (float(df["bake_temp_C"].min()), float(df["bake_temp_C"].max())),
        (float(df["fermentation_time_h"].min()), float(df["fermentation_time_h"].max())), 
        (float(df["sweetener_ratio_honey_to_sugar"].min()), float(df["sweetener_ratio_honey_to_sugar"].max()))
    ]

    print(f"\nOptimization bounds: {bounds}")
    print("Optimizing formulation with realistic constraints...")
    
    x_opt, bio_opt, sens_opt, ratio_opt = optimize_elasticnet(models, bounds)
    
    ratio_str = format_ratio(ratio_opt)
    
    opt_df = pd.DataFrame([{
        "bake_temp_C": x_opt[0],
        "fermentation_time_h": x_opt[1], 
        "sweetener_ratio_honey_to_sugar": ratio_opt,
        "sweetener_ratio_formatted": ratio_str,
        "pred_bioavailability_pct": bio_opt,
        "pred_sens_overall": sens_opt
    }])
    
    print(f"\n" + "="*50)
    print("OPTIMAL FORMULATION")
    print("="*50)
    print(f"Bake Temperature: {x_opt[0]:.1f}°C")
    print(f"Fermentation Time: {x_opt[1]:.1f} hours") 
    print(f"Sweetener Ratio: {ratio_str}")
    print(f"Predicted Bioavailability: {bio_opt:.1f}%")
    print(f"Predicted Sensory Score: {sens_opt:.2f}")

    opt_df.to_csv(os.path.join(args.outdir, "best_process_elasticnet.csv"), index=False)

    # Feature importance analysis
    feature_importance = pd.DataFrame({
        'feature': models['features'],
        'bio_coef': models['feature_importance']['bio_coefficients'],
        'sens_coef': models['feature_importance']['sens_coefficients']
    })
    feature_importance['bio_abs'] = np.abs(feature_importance['bio_coef'])
    feature_importance['sens_abs'] = np.abs(feature_importance['sens_coef'])
    
    print(f"\nTop features for Bioavailability:")
    bio_top = feature_importance.nlargest(5, 'bio_abs')[['feature', 'bio_coef']]
    for _, row in bio_top.iterrows():
        print(f"  {row['feature']:20s}: {row['bio_coef']:.3f}")
    
    print(f"\nTop features for Sensory Overall:")
    sens_top = feature_importance.nlargest(5, 'sens_abs')[['feature', 'sens_coef']]
    for _, row in sens_top.iterrows():
        print(f"  {row['feature']:20s}: {row['sens_coef']:.3f}")

    # Comprehensive report
    report = {
        "best_parameters": opt_df.to_dict(orient="records")[0],
        "cross_validation_metrics": models["metrics"],
        "feature_importance": feature_importance.to_dict(orient="records"),
        "model_info": {
            "type": "ElasticNetCV with Safe Features",
            "approach": "Process + Physicochemical features only (no sensory features)",
            "model": "ElasticNetCV with automatic regularization",
            "l1_ratios": [0.1, 0.3, 0.5, 0.7, 0.9],
            "alphas": "logspace(-3, 1, 20)",
            "cv_for_tuning": 3,
            "validation": "Leave-One-Out Cross Validation",
            "r2_calculation": "Global R² (not mean of fold R²)"
        },
        "key_advantages": [
            "Automatic regularization strength selection",
            "Handles multicollinearity in small datasets", 
            "No data leakage from sensory features",
            "More robust for small sample sizes"
        ]
    }
    
    with open(os.path.join(args.outdir, "comprehensive_report_elasticnet.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n✅ ElasticNetCV Analysis Complete!")
    print(f"📁 Results saved to: {args.outdir}/")
    print(f"📊 Using only safe features (no sensory features in sensory model)")
    print(f"🎯 Model: ElasticNetCV with automatic regularization tuning")

if __name__ == "__main__":
    main()