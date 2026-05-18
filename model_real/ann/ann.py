# ann_minimal.py — Essential metrics + OOF + contour (compact)
import os, re, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from inspect import signature
from scipy.stats import pearsonr, spearmanr

from sklearn.model_selection import GroupKFold, KFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures, PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error as sk_mse

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# --------- utils ---------
def read_csv_safely(path):
    for enc in ["utf-8-sig", "utf-8", "latin-1"]:
        try: return pd.read_csv(path, encoding=enc)
        except Exception: pass
    return pd.read_csv(path)

def normalize_columns(df):
    out = df.copy()
    out.columns = (out.columns.str.strip()
                   .str.replace(r"\s+", "_", regex=True)
                   .str.replace(r"[^\w_]", "", regex=True))
    return out

def guess_num_cat(df):
    nums = df.select_dtypes(include=[np.number]).columns.tolist()
    cats = [c for c in df.columns if c not in nums]
    return nums, cats

def find_group_col(df, override=None):
    if override and override in df.columns: return override
    cands = [c for c in df.columns if re.search(r"(sampel|sample|kode|id|batch|run|formulasi)", c, re.I)]
    priority = ["sample_id","sampel_id","samples","sample","sampel","kode_sampel","id","formulasi","batch","run"]
    for p in priority:
        for c in cands:
            if c.lower()==p: return c
    return cands[0] if cands else None

def invert_lower_is_better(df, col):
    df = df.copy()
    if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
        mn, mx = df[col].min(), df[col].max()
        df[col + "_INV"] = (mn + mx) - df[col] if (pd.notnull(mn) and pd.notnull(mx) and mx>mn) else -1.0*df[col]
    return df

def rmse(y, p):
    if "squared" in signature(sk_mse).parameters:
        return sk_mse(y, p, squared=False)
    return np.sqrt(sk_mse(y, p))

def mape(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    m = np.abs(y) > 1e-8
    return float(np.mean(np.abs((y[m]-p[m])/y[m]))*100) if m.any() else np.nan

def save_metrics(y, p, path, label):
    y = np.asarray(y, float); p = np.asarray(p, float)
    row = {
        "label": label,
        "R2": r2_score(y, p),
        "MAE": mean_absolute_error(y, p),
        "RMSE": rmse(y, p),
        "Pearson_r": pearsonr(y, p)[0] if len(y)>1 else np.nan,
        "Spearman_r": spearmanr(y, p).statistic if len(y)>1 else np.nan,
        "MAPE_%": mape(y, p)
    }
    pd.DataFrame([row]).to_csv(path, index=False)
    return row

# --------- feature eng (bio) ---------
def engineer_bio_features(df):
    df = df.copy()
    def pick(patterns):
        for c in df.columns:
            if any(p in c.lower() for p in patterns) and pd.api.types.is_numeric_dtype(df[c]):
                return c
        return None
    col_ca    = pick(["kalsium","ca"])
    col_phyt  = pick(["fitat","phytate","phytic"])
    col_pro   = pick(["protein"])
    col_fiber = pick(["serat","fiber"])
    col_fat   = pick(["lemak","fat"])
    col_carb  = pick(["karbo","carb"])

    nums = [c for c in [col_ca,col_phyt,col_pro,col_fiber,col_fat,col_carb] if c]
    for c in nums:
        df[f"{c}_log1p"] = np.log1p(df[c].clip(lower=0))
        df[f"{c}_sq"] = df[c]**2
    def safe_div(a,b,name): df[name] = df[a] / (np.abs(df[b]) + 1e-6)
    if col_ca and col_phyt: safe_div(col_ca,col_phyt,"Ca_over_Fitat")
    if col_ca and col_pro:  safe_div(col_ca,col_pro,"Ca_over_Protein")
    if col_ca and col_fiber:safe_div(col_ca,col_fiber,"Ca_over_Fiber")
    return df

def pre_num_cat(num_cols, cat_cols, scale=True):
    num_steps=[("imp",SimpleImputer(strategy="median"))]
    if scale: num_steps.append(("sc",StandardScaler()))
    steps=[("num",Pipeline(num_steps),num_cols)]
    if cat_cols:
        steps.append(("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),
                                      ("oh",OneHotEncoder(handle_unknown="ignore"))]),cat_cols))
    return ColumnTransformer(steps, remainder="drop")

# --------- base learners (bio) + stacking ---------
def _sample_weight(y):
    y = np.asarray(y, float); n = (y - y.min())/(y.max()-y.min()+1e-8)
    return 0.5 + 0.5*n

def best_hgb(X,y,groups=None):
    pre = pre_num_cat(*guess_num_cat(X), scale=False)
    hgb = HistGradientBoostingRegressor(random_state=RANDOM_STATE)
    pipe = Pipeline([("prep",pre),("model",hgb)])
    grid = {"model__learning_rate":[0.03,0.06,0.1],
            "model__max_leaf_nodes":[31,63,127],
            "model__max_depth":[None,5,7],
            "model__min_samples_leaf":[10,20,30]}
    cv = GroupKFold(5) if groups is not None else 5
    fitkw = {"model__sample_weight": _sample_weight(y)}
    if groups is not None: fitkw["groups"]=groups
    gs = GridSearchCV(pipe, grid, scoring="r2", cv=cv, n_jobs=1).fit(X,y,**fitkw)
    return gs.best_estimator_

def best_rf(X,y,groups=None):
    pre = pre_num_cat(*guess_num_cat(X), scale=False)
    rf  = RandomForestRegressor(n_estimators=600, random_state=RANDOM_STATE)
    pipe= Pipeline([("prep",pre),("model",rf)])
    grid= {"model__max_depth":[None,8,12],
           "model__min_samples_split":[2,5,10],
           "model__min_samples_leaf":[1,2,4]}
    cv = GroupKFold(5) if groups is not None else 5
    fitkw = {"model__sample_weight": _sample_weight(y)}
    if groups is not None: fitkw["groups"]=groups
    gs = GridSearchCV(pipe, grid, scoring="r2", cv=cv, n_jobs=1).fit(X,y,**fitkw)
    return gs.best_estimator_

def best_enet_poly(X,y,groups=None):
    num,cat = guess_num_cat(X)
    pipe = Pipeline([("prep", pre_num_cat(num,cat,scale=True)),
                     ("poly", PolynomialFeatures(2, include_bias=False)),
                     ("model", ElasticNet(max_iter=4000, random_state=RANDOM_STATE))])
    grid = {"model__alpha":[0.01,0.1,1.0], "model__l1_ratio":[0.1,0.5,0.9]}
    cv = GroupKFold(5) if groups is not None else 5
    fitkw = {"model__sample_weight": _sample_weight(y)}
    if groups is not None: fitkw["groups"]=groups
    gs = GridSearchCV(pipe, grid, scoring="r2", cv=cv, n_jobs=1).fit(X,y,**fitkw)
    return gs.best_estimator_

def train_bio_stacked(df, target_col, group_col=None):
    df = engineer_bio_features(df)
    num,_ = guess_num_cat(df)
    feats = [c for c in num if c!=target_col]
    data = df.dropna(subset=[target_col]).copy()
    X = data[feats]; y = data[target_col].astype(float)
    groups = data[group_col] if group_col else None

    hgb = best_hgb(X,y,groups); rf = best_rf(X,y,groups); en = best_enet_poly(X,y,groups)
    ytrans = PowerTransformer(method="yeo-johnson", standardize=True)

    # OOF stacking
    if groups is not None:
        cv = GroupKFold(5); oof = np.zeros(len(y))
        for tr,vl in cv.split(X,y,groups):
            y_t = ytrans.fit_transform(y.iloc[tr].values.reshape(-1,1)).ravel()
            hgb.fit(X.iloc[tr],y.iloc[tr]); rf.fit(X.iloc[tr],y.iloc[tr]); en.fit(X.iloc[tr],y.iloc[tr])
            B_tr = np.c_[hgb.predict(X.iloc[tr]), rf.predict(X.iloc[tr]), en.predict(X.iloc[tr])]
            B_vl = np.c_[hgb.predict(X.iloc[vl]), rf.predict(X.iloc[vl]), en.predict(X.iloc[vl])]
            meta_model = MLPRegressor(hidden_layer_sizes=(20, 10, 5), activation='relu', solver='adam', alpha=0.001, max_iter=500, random_state=RANDOM_STATE)
            meta = Pipeline([("sc",StandardScaler()),("model", meta_model)]).fit(B_tr,y_t)
            oof[vl] = ytrans.inverse_transform(meta.predict(B_vl).reshape(-1,1)).ravel()
    else:
        cv = KFold(5, shuffle=True, random_state=RANDOM_STATE); oof = np.zeros(len(y))
        for tr,vl in cv.split(X,y):
            y_t = ytrans.fit_transform(y.iloc[tr].values.reshape(-1,1)).ravel()
            hgb.fit(X.iloc[tr],y.iloc[tr]); rf.fit(X.iloc[tr],y.iloc[tr]); en.fit(X.iloc[tr],y.iloc[tr])
            B_tr = np.c_[hgb.predict(X.iloc[tr]), rf.predict(X.iloc[tr]), en.predict(X.iloc[tr])]
            B_vl = np.c_[hgb.predict(X.iloc[vl]), rf.predict(X.iloc[vl]), en.predict(X.iloc[vl])]
            meta_model = MLPRegressor(hidden_layer_sizes=(20, 10), activation='relu', solver='adam', alpha=0.001, max_iter=500, random_state=RANDOM_STATE)
            meta = Pipeline([("sc",StandardScaler()),("model", meta_model)]).fit(B_tr,y_t)
            oof[vl] = ytrans.inverse_transform(meta.predict(B_vl).reshape(-1,1)).ravel()

    # refit final for contour/pred
    hgb.fit(X,y); rf.fit(X,y); en.fit(X,y)
    B = np.c_[hgb.predict(X), rf.predict(X), en.predict(X)]
    y_t_full = ytrans.fit_transform(y.values.reshape(-1,1)).ravel()
    meta_model_full = MLPRegressor(hidden_layer_sizes=(20, 10), activation='relu', solver='adam', alpha=0.001, max_iter=500, random_state=RANDOM_STATE)
    meta_full = Pipeline([("sc",StandardScaler()),("model", meta_model_full)]).fit(B,y_t_full)

    def predict_fn(Xnew):
        Bn = np.c_[hgb.predict(Xnew), rf.predict(Xnew), en.predict(Xnew)]
        yt = meta_full.predict(Bn).reshape(-1,1)
        return ytrans.inverse_transform(yt).ravel()

    return {"X":X, "y":y, "groups":groups, "predict_fn":predict_fn, "oof":oof}

# --------- sensory on bio (for balanced optimization) ---------
def train_sensory_on_bio(merged_df, target_col, group_col=None):
    # Train sensory model using process parameters from bio data
    # merged_df has bio columns + sensory target
    proc_cols = _find_process_cols(merged_df)
    if len(proc_cols) != 3:
        print("⚠️  Cannot train sensory on process parameters, falling back to original sensory training.")
        return None, None

    suhu_col = proc_cols["Suhu"]
    durasi_col = proc_cols["Durasi"]
    rasio_col = proc_cols["Rasio"]

    feats = [suhu_col, durasi_col, rasio_col]
    data = merged_df.dropna(subset=[target_col]).copy()
    X = data[feats]; y = data[target_col].astype(float)
    groups = data[group_col] if group_col else None

    # Simple model for process -> sensory
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)

    # OOF
    if groups is not None:
        cv = GroupKFold(5); oof = np.zeros(len(y))
        for tr,vl in cv.split(X,y,groups):
            model.fit(X.iloc[tr],y.iloc[tr]); oof[vl] = model.predict(X.iloc[vl])
    else:
        cv = KFold(5, shuffle=True, random_state=RANDOM_STATE); oof = np.zeros(len(y))
        for tr,vl in cv.split(X,y):
            model.fit(X.iloc[tr],y.iloc[tr]); oof[vl] = model.predict(X.iloc[vl])

    # refit final
    model.fit(X, y)
    def predict_fn(Xnew):
        return model.predict(Xnew)

    return {"X":X, "y":y, "oof":oof, "predict_fn":predict_fn, "trained_on_process": True}, target_col

# --------- sensory (simple best-of-two) ---------
def train_sensory(df, group_col=None):
    sens = df.copy()
    for col in list(sens.columns):
        cname = re.sub(r"[^\w_]", "", col).lower()
        if cname in {"rasapahit","teksturkeras","aftertastepahit","aftertasteberpasir"}:
            sens = invert_lower_is_better(sens, col)
    # target
    target = None
    for pat in [r"(kesukaan|preference|overall)", r"tingkat_kesukaan", r"kesukaan", r"overall", r"preference"]:
        cands = [c for c in sens.columns if re.search(pat, c, re.I)]
        if cands: target = cands[0]; break
    if not target: return None, None

    num,_ = guess_num_cat(sens)
    feats = [c for c in num if c!=target]
    data = sens.dropna(subset=[target]).copy()
    X = data[feats]; y = data[target].astype(float)
    groups = data[group_col] if group_col else None

    # compare ENet(Poly) vs HGB
    en_pipe = Pipeline([("prep", pre_num_cat(feats,[],scale=True)),
                        ("poly", PolynomialFeatures(2, include_bias=False)),
                        ("model", ElasticNet(max_iter=4000, random_state=RANDOM_STATE))])
    en_gs = GridSearchCV(en_pipe, {"model__alpha":[0.01,0.1,1.0], "model__l1_ratio":[0.1,0.5,0.9]},
                         scoring="r2", cv=GroupKFold(5) if groups is not None else 5, n_jobs=1).fit(
                         X,y,**({"groups":groups} if groups is not None else {}))
    h_pipe = Pipeline([("prep", pre_num_cat(feats,[],scale=False)),
                       ("model", HistGradientBoostingRegressor(random_state=RANDOM_STATE))])
    h_gs = GridSearchCV(h_pipe, {"model__learning_rate":[0.03,0.06,0.1],
                                 "model__max_leaf_nodes":[31,63,127],
                                 "model__max_depth":[None,5,7]},
                        scoring="r2", cv=GroupKFold(5) if groups is not None else 5, n_jobs=1).fit(
                        X,y,**({"groups":groups} if groups is not None else {}))
    best = en_gs.best_estimator_ if en_gs.best_score_ >= h_gs.best_score_ else h_gs.best_estimator_

    # OOF
    if groups is not None:
        cv = GroupKFold(5); oof = np.zeros(len(y))
        for tr,vl in cv.split(X,y,groups):
            best.fit(X.iloc[tr],y.iloc[tr]); oof[vl] = best.predict(X.iloc[vl])
    else:
        cv = KFold(5, shuffle=True, random_state=RANDOM_STATE); oof = np.zeros(len(y))
        for tr,vl in cv.split(X,y):
            best.fit(X.iloc[tr],y.iloc[tr]); oof[vl] = best.predict(X.iloc[vl])

    # refit final for prediction
    best.fit(X, y)
    def predict_fn(Xnew):
        return best.predict(Xnew)

    return {"X":X, "y":y, "oof":oof, "predict_fn":predict_fn}, target

# --------- contour helpers ---------
def _find_process_cols(df, suhu=None, durasi=None, rasio=None):
    # priority: explicit overrides
    found = {}
    if suhu   and suhu   in df.columns and pd.api.types.is_numeric_dtype(df[suhu]):   found["Suhu"]=suhu
    if durasi and durasi in df.columns and pd.api.types.is_numeric_dtype(df[durasi]): found["Durasi"]=durasi
    if rasio  and rasio  in df.columns and pd.api.types.is_numeric_dtype(df[rasio]):  found["Rasio"]=rasio
    if len(found)==3: return found
    # fallback fuzzy
    def norm(s): return re.sub(r"[^a-z0-9]", "", str(s).lower())
    aliases = {"Suhu":["suhu","suhupanggang","temperature","temperatur","oven","panggang"],
               "Durasi":["durasi","durasifermentasi","fermentasi","waktu","lama","fermentation"],
               "Rasio":["rasio","rasiopemanis","ratio","pemanis"]}
    cols_norm = {c:norm(c) for c in df.columns}
    for tgt,keys in aliases.items():
        if tgt in found: continue
        for col,nc in cols_norm.items():
            if any(k in nc for k in keys) and pd.api.types.is_numeric_dtype(df[col]):
                found[tgt]=col; break
    return found

def plot_contour(predict_fn, X, x_col, y_col, out_path, title, raw_df):
    if raw_df[x_col].nunique()<3 or raw_df[y_col].nunique()<3:
        return False
    x_lo,x_hi = np.percentile(raw_df[x_col].dropna(),[5,95])
    y_lo,y_hi = np.percentile(raw_df[y_col].dropna(),[5,95])
    xs = np.linspace(x_lo,x_hi,60); ys = np.linspace(y_lo,y_hi,60)
    XX,YY = np.meshgrid(xs,ys)
    base = raw_df.median(numeric_only=True).to_dict()
    grid=[]
    for yy in ys:
        for xx in xs:
            r=dict(base); r[x_col]=xx; r[y_col]=yy; grid.append(r)
    grid=pd.DataFrame(grid)[raw_df.columns]
    grid = engineer_bio_features(grid)
    Z=predict_fn(grid).reshape(len(ys),len(xs))
    plt.figure(figsize=(6,4.5))
    cs=plt.contourf(XX,YY,Z,levels=15); plt.colorbar(cs,label=title)
    plt.scatter(raw_df[x_col],raw_df[y_col],s=15)
    plt.xlabel(x_col); plt.ylabel(y_col); plt.title(f"{title}: {x_col} vs {y_col}")
    plt.tight_layout(); plt.savefig(out_path); plt.close()
    return True

# --------- main ---------
def run(bio_path, sens_path, outdir, group_bio=None, group_sens=None,
        proc_suhu=None, proc_durasi=None, proc_rasio=None):
    os.makedirs(outdir, exist_ok=True)
    bio = normalize_columns(read_csv_safely(bio_path))
    sens= normalize_columns(read_csv_safely(sens_path))

    # targets
    sens_t=None
    for pat in [r"(kesukaan|preference|overall)", r"tingkat_kesukaan", r"kesukaan", r"overall", r"preference"]:
        cs=[c for c in sens.columns if re.search(pat,c,re.I)]
        if cs: sens_t=cs[0]; break
    bio_t=None
    for pat in [r"(bio|avail|kalsium)", r"bioavailabilitas", r"bioavailability"]:
        cs=[c for c in bio.columns if re.search(pat,c,re.I)]
        if cs: bio_t=cs[0]; break
    if not bio_t: raise ValueError("Kolom target Bioavailability tidak ditemukan.")

    # ---- BIO ----
    gb = find_group_col(bio, group_bio)
    bio_fit = train_bio_stacked(bio, target_col=bio_t, group_col=gb)
    pd.DataFrame({"index": bio_fit["X"].index, "y_true": bio_fit["y"].values,
                  "y_pred_oof": bio_fit["oof"]}).to_csv(os.path.join(outdir,"bio_oof_predictions.csv"), index=False)
    m_b = save_metrics(bio_fit["y"].values, bio_fit["oof"],
                       os.path.join(outdir,"bio_metrics_oof.csv"), "Bio_OOF")
    # Store data for combined plot
    bio_y_true_for_plot = bio_fit["y"].values
    bio_y_pred_for_plot = bio_fit["oof"]



    # Residual plot
    plt.figure()
    residuals = bio_fit["y"].values - bio_fit["oof"]
    plt.scatter(bio_fit["oof"], residuals)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.title("Bioavailability: Residual Plot")
    plt.savefig(os.path.join(outdir, "bio_residuals.png"))
    plt.close()

    # kontur
    proc = _find_process_cols(pd.concat([bio_fit["X"], bio], axis=1),
                               suhu=proc_suhu, durasi=proc_durasi, rasio=proc_rasio)
    for x,y in [("Suhu","Durasi"),("Suhu","Rasio"),("Durasi","Rasio")]:
        if x in proc and y in proc:
            plot_contour(bio_fit["predict_fn"], bio_fit["X"], proc[x], proc[y],
                         os.path.join(outdir, f"bio_contour_{proc[x]}_vs_{proc[y]}.png"),
                         "Predicted Bioavailability", bio)

    # ---- FIND OPTIMAL FORMULA BASED ON PREDICTED BIOAVAILABILITY ----
    print("\n🔍 SEARCHING FOR OPTIMAL FORMULA COMBINATION...")
    proc_cols = _find_process_cols(bio, suhu=proc_suhu, durasi=proc_durasi, rasio=proc_rasio)
    if len(proc_cols) == 3:
        suhu_col = proc_cols["Suhu"]
        durasi_col = proc_cols["Durasi"]
        rasio_col = proc_cols["Rasio"]

        # Create grid of all possible combinations from data
        suhu_vals = sorted(bio[suhu_col].dropna().unique())
        durasi_vals = sorted(bio[durasi_col].dropna().unique())
        rasio_vals = sorted(bio[rasio_col].dropna().unique())

        grid_combinations = []
        for s in suhu_vals:
            for d in durasi_vals:
                for r in rasio_vals:
                    grid_combinations.append({suhu_col: s, durasi_col: d, rasio_col: r})

        if grid_combinations:
            grid_df = pd.DataFrame(grid_combinations)
            # Add median values for other features
            for col in bio.columns:
                if col not in [suhu_col, durasi_col, rasio_col] and pd.api.types.is_numeric_dtype(bio[col]):
                    grid_df[col] = bio[col].median()
                elif col not in [suhu_col, durasi_col, rasio_col]:
                    grid_df[col] = bio[col].mode().iloc[0] if not bio[col].mode().empty else None

            # Engineer features and predict
            grid_engineered = engineer_bio_features(grid_df)
            pred_bio = bio_fit["predict_fn"](grid_engineered)

            # Find optimal combination
            best_idx = np.argmax(pred_bio)
            best_combo = grid_combinations[best_idx]
            best_pred = pred_bio[best_idx]

            print("🏆 OPTIMAL FORMULA BASED ON PREDICTED BIOAVAILABILITY:")
            print(f"  • Fermentasi (Durasi): {best_combo[durasi_col]} jam")
            print(f"  • Suhu Panggang: {best_combo[suhu_col]}°C")
            print(f"  • Rasio Pemanis: {best_combo[rasio_col]}")
            print(f"  • Predicted Bioavailability: {best_pred:.2f}%")

            # Save optimal combinations to CSV
            optimal_df = pd.DataFrame({
                "Durasi_Fermentasi": [best_combo[durasi_col]],
                "Suhu_Panggang": [best_combo[suhu_col]],
                "Rasio_Pemanis": [best_combo[rasio_col]],
                "Predicted_Bioavailability": [best_pred]
            })
            optimal_df.to_csv(os.path.join(outdir, "optimal_formula_ml.csv"), index=False)

            # Show top 5 combinations
            top_indices = np.argsort(pred_bio)[-5:][::-1]
            print("\n📊 TOP 5 PREDICTED COMBINATIONS (Bioavailability):")
            for i, idx in enumerate(top_indices, 1):
                combo = grid_combinations[idx]
                pred = pred_bio[idx]
                print(f"  {i}. {combo[durasi_col]}h / {combo[suhu_col]}°C / R{combo[rasio_col]} → Bio: {pred:.2f}%")
        else:
            print("⚠️  No valid combinations found for optimization.")
    else:
        print("⚠️  Could not identify all process columns (Suhu, Durasi, Rasio) for optimization.")

    # ---- SENS ----
    summaries=[{"task":"Bioavailability", **m_b}]
    sens_fit = None
    if sens_t:
        # Try to merge bio and sens for training sensory on process parameters
        gb_bio = find_group_col(bio, group_bio)
        gs_sens = find_group_col(sens, group_sens)
        if gb_bio and gs_sens and gb_bio in bio.columns and gs_sens in sens.columns:
            merged = bio.merge(sens[[gs_sens, sens_t]], left_on=gb_bio, right_on=gs_sens, how='inner')
            if not merged.empty:
                sens_fit,_ = train_sensory_on_bio(merged, target_col=sens_t, group_col=gb_bio)
            else:
                print("⚠️  Could not merge bio and sensory data for balanced optimization.")
                gs = find_group_col(sens, group_sens)
                sens_fit,_ = train_sensory(sens, group_col=gs)
        else:
            gs = find_group_col(sens, group_sens)
            sens_fit,_ = train_sensory(sens, group_col=gs)

        if sens_fit:
            pd.DataFrame({"index": sens_fit["X"].index, "y_true": sens_fit["y"].values,
                          "y_pred_oof": sens_fit["oof"]}).to_csv(os.path.join(outdir,"sensory_oof_predictions.csv"), index=False)
            m_s = save_metrics(sens_fit["y"].values, sens_fit["oof"],
                               os.path.join(outdir,"sensory_metrics_oof.csv"), "Sensory_OOF")
            summaries.append({"task":"Sensory", **m_s})

            # Data points plot
            plt.figure(figsize=(10, 6))
            plt.plot(sens_fit["y"].values, 'bo-', label='Actual')
            plt.plot(sens_fit["oof"], 'ro-', label='Predicted (OOF)')
            plt.title('Sensory: Actual vs. Predicted Data Points')
            plt.xlabel('Data Point Index')
            plt.ylabel('Sensory Score')
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(outdir, "sensory_datapoints.png"))
            plt.close()

            # Residual plot
            plt.figure()
            residuals = sens_fit["y"].values - sens_fit["oof"]
            plt.scatter(sens_fit["oof"], residuals)
            plt.axhline(y=0, color='r', linestyle='--')
            plt.xlabel("Predicted Values")
            plt.ylabel("Residuals")
            plt.title("Sensory: Residual Plot")
            plt.savefig(os.path.join(outdir, "sensory_residuals.png"))
            plt.close()

            # ---- FIND OPTIMAL FORMULA BALANCING BIOAVAILABILITY & SENSORY ----
            if 'proc_cols' in locals() and len(proc_cols) == 3 and 'grid_combinations' in locals() and grid_combinations:
                print("\n🔍 SEARCHING FOR OPTIMAL FORMULA BALANCING BIOAVAILABILITY & SENSORY...")

                # Predict sensory for each combination
                pred_sens = sens_fit["predict_fn"](grid_engineered)

                # Normalize scores (bio 0-1, sens 0-1)
                bio_norm = (pred_bio - pred_bio.min()) / (pred_bio.max() - pred_bio.min() + 1e-8)
                sens_norm = (pred_sens - pred_sens.min()) / (pred_sens.max() - pred_sens.min() + 1e-8)

                # Weighted score: 60% bio, 40% sensory (adjustable)
                weight_bio = 0.6
                weight_sens = 0.4
                combined_scores = weight_bio * bio_norm + weight_sens * sens_norm

                # Find best combination
                best_idx = np.argmax(combined_scores)
                best_combo = grid_combinations[best_idx]
                best_bio = pred_bio[best_idx]
                best_sens = pred_sens[best_idx]

                print("🏆 OPTIMAL FORMULA BALANCING BIOAVAILABILITY & SENSORY:")
                print(f"  • Fermentasi (Durasi): {best_combo[durasi_col]} jam")
                print(f"  • Suhu Panggang: {best_combo[suhu_col]}°C")
                print(f"  • Rasio Pemanis: {best_combo[rasio_col]}")
                print(f"  • Predicted Bioavailability: {best_bio:.2f}%")
                print(f"  • Predicted Sensory (Kesukaan): {best_sens:.1f}/9")

                # Save to CSV
                balanced_df = pd.DataFrame({
                    "Durasi_Fermentasi": [best_combo[durasi_col]],
                    "Suhu_Panggang": [best_combo[suhu_col]],
                    "Rasio_Pemanis": [best_combo[rasio_col]],
                    "Predicted_Bioavailability": [best_bio],
                    "Predicted_Sensory": [best_sens]
                })
                balanced_df.to_csv(os.path.join(outdir, "optimal_balanced_formula_ml.csv"), index=False)

                # Show top 5 balanced combinations
                top_indices = np.argsort(combined_scores)[-5:][::-1]
                print("\n📊 TOP 5 BALANCED COMBINATIONS:")
                for i, idx in enumerate(top_indices, 1):
                    combo = grid_combinations[idx]
                    bio = pred_bio[idx]
                    sens = pred_sens[idx]
                    print(f"  {i}. {combo[durasi_col]}h / {combo[suhu_col]}°C / R{combo[rasio_col]} → Bio: {bio:.2f}%, Sensory: {sens:.1f}")
            else:
                print("⚠️  Cannot perform balanced optimization without process columns or grid.")

            # Print sensory predictions to terminal (first 10)
            print("\n🔍 SENSORY PREDICTIONS (Kesukaan) - First 10 Samples:")
            for i in range(min(10, len(sens_fit["y"]))):
                actual = sens_fit["y"].iloc[i]
                pred = sens_fit["oof"][i]
                print(f"  Sample {i+1}: Actual={actual:.1f}, Predicted={pred:.1f}")
            if len(sens_fit["y"]) > 10:
                print(f"  ... and {len(sens_fit["y"]) - 10} more samples.")

    pd.DataFrame(summaries).to_csv(os.path.join(outdir,"summary_metrics.csv"), index=False)
    print("Done:", os.path.abspath(outdir))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bio", required=True, type=str)
    ap.add_argument("--sens", required=True, type=str)
    ap.add_argument("--outdir", default="outputs_min", type=str)
    ap.add_argument("--group_bio", type=str, default=None)
    ap.add_argument("--group_sens", type=str, default=None)
    ap.add_argument("--proc_suhu", type=str, default=None)
    ap.add_argument("--proc_durasi", type=str, default=None)
    ap.add_argument("--proc_rasio", type=str, default=None)
    args = ap.parse_args()

    run(args.bio, args.sens, args.outdir,
        group_bio=args.group_bio, group_sens=args.group_sens,
        proc_suhu=args.proc_suhu, proc_durasi=args.proc_durasi, proc_rasio=args.proc_rasio)
