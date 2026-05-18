#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Granola Model Fixed - Corrected Sensory Prediction and Ratio Output
"""
import argparse, os, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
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

# ------------------------------
# Simple Feature Engineering - FOCUS ON KEY FEATURES
# ------------------------------
def simple_feature_engineering(df):
    """Feature engineering sederhana dan meaningful"""
    df = df.copy()
    
    # Hanya interaksi yang paling meaningful
    df['temp_time_interaction'] = df['bake_temp_C'] * df['fermentation_time_h']
    df['sweetener_moisture'] = df['sweetener_ratio_honey_to_sugar'] * df['moisture_pct']
    
    return df

def create_features_from_input(x):
    """Membuat features dari 3 input utama"""
    x = np.array(x).flatten()
    temp, time, sweetener = x[0], x[1], x[2]
    
    features = np.array([
        temp, time, sweetener,                    # Original features
        temp * time,                              # temp_time_interaction
        sweetener * 10                            # sweetener_moisture (approx)
    ])
    return features

# ------------------------------
# SIMPLIFIED Model Factory - FOCUS ON ROBUSTNESS
# ------------------------------
def make_simple_model(model_type='ridge'):
    """Model sederhana dan robust"""
    if model_type == 'ridge':
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=42))
        ])
    elif model_type == 'rf_simple':
        return RandomForestRegressor(
            n_estimators=50,
            max_depth=3,
            min_samples_split=5,
            random_state=42
        )

def make_sensory_model():
    """Model khusus untuk sensory - menggunakan Ridge untuk stability"""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0, random_state=42))
    ])

# ------------------------------
# SIMPLIFIED Training - BETTER SENSORY PREDICTION
# ------------------------------
def fit_robust_models(df):
    """Training dengan pendekatan yang lebih robust untuk sensory"""
    # Simple feature engineering
    df = simple_feature_engineering(df)
    
    # Process features - hanya yang meaningful
    base_features = ["bake_temp_C", "fermentation_time_h", "sweetener_ratio_honey_to_sugar"]
    engineered_features = ['temp_time_interaction', 'sweetener_moisture']
    process_features = base_features + engineered_features
    
    intermediate_targets = ["sens_texture", "pH", "ash_pct", "moisture_pct", "sens_color"]
    
    # Gunakan HANYA 2-3 fitur sensory yang paling correlated dengan overall
    sensory_input_features = ["sens_texture", "sens_color", "sens_taste"]
    
    final_targets = ["bioavailability_pct", "sens_overall"]

    # Validasi kolom
    available_sensory_features = [f for f in sensory_input_features if f in df.columns]
    print(f"Using sensory features: {available_sensory_features}")

    X = df[process_features].astype(float).values
    Yinter = df[intermediate_targets].astype(float).values
    Yfinal = df[final_targets].astype(float).values
    
    Ysensory_features = df[available_sensory_features].astype(float).values

    print(f"Training data - X shape: {X.shape}, Sensory features shape: {Ysensory_features.shape}")

    # Leave-One-Out Cross Validation untuk data kecil
    from sklearn.model_selection import LeaveOneOut
    loo = LeaveOneOut()
    
    y_true_bio, y_pred_bio = [], []
    y_true_sens, y_pred_sens = [], []

    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        Yinter_train, Yinter_test = Yinter[train_idx], Yinter[test_idx]
        Yfinal_train, Yfinal_test = Yfinal[train_idx], Yfinal[test_idx]
        Ysensory_train, Ysensory_test = Ysensory_features[train_idx], Ysensory_features[test_idx]

        # Model 1: Prediksi variabel antara
        model1 = make_simple_model('ridge')
        model1.fit(X_train, Yinter_train)
        Yinter_pred = model1.predict(X_test)

        # Model 2: Prediksi bioavailability
        X2_bio_train = np.hstack([X_train, Yinter_train])
        X2_bio_test = np.hstack([X_test, Yinter_pred])
        
        model_bio = make_simple_model('ridge')
        model_bio.fit(X2_bio_train, Yfinal_train[:, 0])
        bio_pred = model_bio.predict(X2_bio_test)

        # Model 3: Prediksi sensory overall - SIMPLIFIED
        model_sens = make_sensory_model()
        model_sens.fit(Ysensory_train, Yfinal_train[:, 1])
        sens_pred = model_sens.predict(Ysensory_test)

        y_true_bio.extend(Yfinal_test[:, 0])
        y_pred_bio.extend(bio_pred)
        y_true_sens.extend(Yfinal_test[:, 1])
        y_pred_sens.extend(sens_pred)

    def summarize(name, yt, yp):
        yt = np.array(yt); yp = np.array(yp)
        return {
            "target": name,
            "MAE": float(mean_absolute_error(yt, yp)),
            "R2": float(r2_score(yt, yp)),
            "y_true_min": float(np.min(yt)),
            "y_true_max": float(np.max(yt)),
            "n_samples": len(yt)
        }

    metrics = [
        summarize("bioavailability_pct", y_true_bio, y_pred_bio),
        summarize("sens_overall", y_true_sens, y_pred_sens)
    ]

    # Train final models on all data
    model1_full = make_simple_model('ridge').fit(X, Yinter)
    X_bio_full = np.hstack([X, Yinter])
    model_bio_full = make_simple_model('ridge').fit(X_bio_full, Yfinal[:, 0])
    model_sens_full = make_sensory_model().fit(Ysensory_features, Yfinal[:, 1])

    return {
        "metrics": metrics,
        "model1": model1_full,
        "bio_model": model_bio_full, 
        "sens_model": model_sens_full,
        "process_features": process_features,
        "sensory_input_features": available_sensory_features
    }

# ------------------------------
# Prediction dengan Ratio Format Fix
# ------------------------------
def predict_with_constraints(models, x):
    """Prediksi dengan constraints dan format rasio yang benar"""
    m1 = models["model1"]
    bio_m = models["bio_model"] 
    sens_m = models["sens_model"]
    
    # Create features dari input
    x_input = create_features_from_input(x)
    x_input = x_input.reshape(1, -1)
    
    # Pastikan input dalam bounds realistis
    x_original = np.array(x).flatten()
    x_original[0] = max(130, min(150, x_original[0]))
    x_original[1] = max(24, min(72, x_original[1]))
    x_original[2] = max(0.5, min(2.0, x_original[2]))
    
    # Update features
    temp, time, sweetener = x_original[0], x_original[1], x_original[2]
    x_input[0, 0] = temp
    x_input[0, 1] = time  
    x_input[0, 2] = sweetener
    x_input[0, 3] = temp * time
    x_input[0, 4] = sweetener * 10
    
    # Prediksi variabel antara
    yinter = m1.predict(x_input)
    
    # Prediksi bioavailability
    bio_input = np.hstack([x_input, yinter])
    bio = float(bio_m.predict(bio_input)[0])
    
    # Prediksi sensory features yang diperlukan
    sensory_pred = np.zeros(len(models["sensory_input_features"]))
    
    # Mapping dari intermediate targets ke sensory features
    sensory_mapping = {
        "sens_texture": 0,
        "sens_color": 4,
        "sens_taste": None  # Tidak ada di Yinter, akan kita prediksi
    }
    
    for i, feature in enumerate(models["sensory_input_features"]):
        if feature in sensory_mapping and sensory_mapping[feature] is not None:
            sensory_pred[i] = yinter[0, sensory_mapping[feature]]
        else:
            # Untuk sens_taste, gunakan hubungan dengan sweetener ratio
            if feature == "sens_taste":
                sensory_pred[i] = 2.5 + (sweetener - 1) * 1.0  # Hubungan sederhana
            else:
                sensory_pred[i] = 3.0  # Default
    
    # Prediksi sensory overall
    sens = float(sens_m.predict(sensory_pred.reshape(1, -1))[0])
    
    # APPLY DOMAIN CONSTRAINTS
    if x_original[0] > 145:
        bio = bio * 0.85
    if x_original[1] > 60:  
        bio = bio * 0.80
    if x_original[2] > 1.5:
        bio = bio * 0.90
        sens = sens * 0.95
    
    # Clipping final
    bio = max(30.0, min(95.0, bio))
    sens = max(2.0, min(5.0, sens))
    
    return bio, sens, sweetener

# ------------------------------
# Optimization dengan Ratio Format yang Benar
# ------------------------------
def objective_balanced(models, x):
    """Objective function seimbang"""
    bio, sens, _ = predict_with_constraints(models, x)
    bio_norm = (bio - 30) / (95 - 30)
    sens_norm = (sens - 2) / (5 - 2)
    return -(0.5 * bio_norm + 0.5 * sens_norm)

def optimize_robust(models, bounds, n_samples=1000, seed=42):
    """Optimisasi robust"""
    rng = np.random.RandomState(seed)
    
    # Simple grid search untuk initial point yang baik
    best_score = -np.inf
    best_x = None
    
    for _ in range(n_samples):
        x_candidate = [rng.uniform(b[0], b[1]) for b in bounds]
        try:
            score = -objective_balanced(models, x_candidate)
            if score > best_score and score < 10:
                best_score = score
                best_x = x_candidate
        except:
            continue
    
    if best_x is None:
        best_x = [(b[0] + b[1]) / 2 for b in bounds]
    
    # Differential evolution
    try:
        result = differential_evolution(
            objective_balanced, 
            bounds=bounds, 
            x0=best_x,
            strategy='best1bin',
            maxiter=50,
            popsize=10,
            tol=1e-4,
            seed=seed,
            polish=True
        )
        x_opt = result.x
    except:
        print("Differential evolution failed, using best from random search")
        x_opt = best_x
    
    bio_opt, sens_opt, ratio_opt = predict_with_constraints(models, x_opt)
    
    return x_opt, bio_opt, sens_opt, ratio_opt

# ------------------------------
# Format Rasio yang Benar
# ------------------------------
def format_ratio(ratio_value):
    """Format rasio menjadi string X:Y yang benar"""
    if ratio_value >= 1:
        return f"{ratio_value:.1f}:1"
    else:
        return f"1:{1/ratio_value:.1f}"

# ------------------------------
# Main CLI - FIXED
# ------------------------------
def main():
    ap = argparse.ArgumentParser(description='Granola Model - Robust with Fixed Ratio Output')
    ap.add_argument("--csv", required=True, help="Path ke CSV dataset")
    ap.add_argument("--outdir", default="results_robust", help="Folder output")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("Loading and cleaning data...")
    df = read_and_clean_csv(args.csv)
    print(f"Data shape: {df.shape}")
    
    print("Training robust models...")
    models = fit_robust_models(df)
    
    metrics = pd.DataFrame(models["metrics"])
    print("\n=== ROBUST CROSS-VALIDATION RESULTS ===")
    print(metrics)
    
    metrics.to_csv(os.path.join(args.outdir, "metrics_robust_fixed.csv"), index=False)

    # Bounds untuk optimasi
    p = ["bake_temp_C", "fermentation_time_h", "sweetener_ratio_honey_to_sugar"]
    bounds = [
        (float(df["bake_temp_C"].min()), float(df["bake_temp_C"].max())),
        (float(df["fermentation_time_h"].min()), float(df["fermentation_time_h"].max())), 
        (float(df["sweetener_ratio_honey_to_sugar"].min()), float(df["sweetener_ratio_honey_to_sugar"].max()))
    ]

    print(f"\nOptimization bounds: {bounds}")
    print("Optimizing formulation...")
    
    x_opt, bio_opt, sens_opt, ratio_opt = optimize_robust(models, bounds)
    
    # Format rasio yang benar
    ratio_str = format_ratio(ratio_opt)
    
    # Result analysis
    opt_df = pd.DataFrame([{
        p[0]: x_opt[0],
        p[1]: x_opt[1], 
        p[2]: ratio_opt,
        "sweetener_ratio_formatted": ratio_str,
        "pred_bioavailability_pct": bio_opt,
        "pred_sens_overall": sens_opt
    }])
    
    print(f"\n=== OPTIMAL FORMULATION ===")
    print(f"Bake Temperature: {x_opt[0]:.1f}°C")
    print(f"Fermentation Time: {x_opt[1]:.1f} hours") 
    print(f"Sweetener Ratio: {ratio_str} (madugula)")
    print(f"Predicted Bioavailability: {bio_opt:.1f}%")
    print(f"Predicted Sensory Score: {sens_opt:.2f}")

    opt_df.to_csv(os.path.join(args.outdir, "best_process_robust.csv"), index=False)

    # Comprehensive report
    report = {
        "best_parameters": opt_df.to_dict(orient="records")[0],
        "cross_validation_metrics": models["metrics"],
        "process_bounds": [{"name": p[i], "min": bounds[i][0], "max": bounds[i][1]} for i in range(3)],
        "model_info": {
            "type": "Robust Model with Simplified Features",
            "features_used": len(models["process_features"]),
            "sensory_features_used": len(models["sensory_input_features"]),
            "validation": "Leave-One-Out Cross Validation"
        },
        "notes": "Simplified robust model focusing on key features and proper ratio formatting."
    }
    
    with open(os.path.join(args.outdir, "comprehensive_report_robust.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nResults saved to {args.outdir}/")

if __name__ == "__main__":
    main()