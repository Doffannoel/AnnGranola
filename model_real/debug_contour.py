# debug_contour.py
# Script untuk debug kenapa contour tidak muncul

import pandas as pd
import re

def normalize_columns(df):
    """Normalisasi nama kolom"""
    out = df.copy()
    out.columns = (out.columns
        .str.strip()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace(r"[^\w_]", "", regex=True))
    return out

def debug_column_detection(csv_path):
    """Debug deteksi kolom proses"""
    
    print("="*70)
    print("🔍 DEBUG: DETEKSI KOLOM PROSES UNTUK CONTOUR PLOTS")
    print("="*70)
    
    # Load data
    print(f"\n📂 Loading: {csv_path}")
    df = pd.read_csv(csv_path)
    df = normalize_columns(df)
    
    print(f"   ✅ Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Show all columns
    print(f"\n📋 ALL COLUMNS ({len(df.columns)}):")
    for i, col in enumerate(df.columns, 1):
        dtype = df[col].dtype
        is_numeric = pd.api.types.is_numeric_dtype(df[col])
        print(f"   {i:2d}. {col:30s} | Type: {str(dtype):10s} | Numeric: {is_numeric}")
    
    # Deteksi kolom proses
    print("\n" + "="*70)
    print("🔎 AUTO-DETECTION PROCESS")
    print("="*70)
    
    def norm(s): 
        return re.sub(r"[^a-z0-9]", "", str(s).lower())
    
    aliases = {
        "Suhu":   ["suhu", "suhupanggang", "temperature", "temperatur", "temp", "oven", "panggang", "roasting"],
        "Durasi": ["durasi", "durasifermentasi", "fermentasi", "fermentation", "waktu", "lama", "time", "duration"],
        "Rasio":  ["rasio", "rasiopemanis", "ratio", "pemanis", "sweetener", "sugar"]
    }
    
    cols_norm = {c: norm(c) for c in df.columns}
    found = {}
    
    for target, keywords in aliases.items():
        print(f"\n🔍 Looking for '{target}'...")
        print(f"   Keywords: {keywords}")
        
        matches = []
        for col, ncol in cols_norm.items():
            is_numeric = pd.api.types.is_numeric_dtype(df[col])
            
            for kw in keywords:
                if kw in ncol:
                    status = "✅ MATCH" if is_numeric else "⚠️  NON-NUMERIC"
                    matches.append((col, kw, is_numeric))
                    print(f"   {status}: '{col}' contains '{kw}' | Numeric: {is_numeric}")
                    break
        
        # Pilih yang numeric
        numeric_matches = [m for m in matches if m[2]]
        if numeric_matches:
            chosen = numeric_matches[0][0]
            found[target] = chosen
            print(f"   ✅ SELECTED: '{chosen}'")
        else:
            print(f"   ❌ NOT FOUND (no numeric column matches)")
    
    # Summary
    print("\n" + "="*70)
    print("📊 DETECTION SUMMARY")
    print("="*70)
    
    if found:
        print(f"\n✅ Found {len(found)} process columns:")
        for key, col in found.items():
            sample_vals = df[col].dropna().head(5).tolist()
            print(f"   • {key:10s} → '{col}'")
            print(f"      Sample values: {sample_vals}")
        
        # Possible contour pairs
        print(f"\n🗺️  POSSIBLE CONTOUR PAIRS:")
        pairs = []
        if "Suhu" in found and "Durasi" in found:
            pairs.append((found["Suhu"], found["Durasi"]))
            print(f"   1. {found['Suhu']} vs {found['Durasi']}")
        if "Suhu" in found and "Rasio" in found:
            pairs.append((found["Suhu"], found["Rasio"]))
            print(f"   2. {found['Suhu']} vs {found['Rasio']}")
        if "Durasi" in found and "Rasio" in found:
            pairs.append((found["Durasi"], found["Rasio"]))
            print(f"   3. {found['Durasi']} vs {found['Rasio']}")
        
        if not pairs:
            print(f"   ⚠️  Need at least 2 process columns for contour plots")
    else:
        print(f"\n❌ NO process columns detected!")
        print(f"\n💡 SOLUTIONS:")
        print(f"   1. Check if column names contain expected keywords")
        print(f"   2. Ensure columns are numeric type")
        print(f"   3. Use manual override:")
        print(f"      --proc_suhu 'YourTempColumn' \\")
        print(f"      --proc_durasi 'YourDurationColumn' \\")
        print(f"      --proc_rasio 'YourRatioColumn'")
    
    # Manual override example
    print("\n" + "="*70)
    print("🔧 MANUAL OVERRIDE EXAMPLE")
    print("="*70)
    print(f"\nBased on your columns, try:")
    print(f"\npython ann_v3_jpg_output.py \\")
    print(f"    --bio {csv_path} \\")
    
    # Try to guess appropriate columns
    for target, keywords in aliases.items():
        candidates = [col for col, ncol in cols_norm.items() 
                     if any(kw in ncol for kw in keywords) 
                     and pd.api.types.is_numeric_dtype(df[col])]
        if candidates:
            print(f"    --proc_{target.lower()} '{candidates[0]}' \\")
    
    print(f"    --outdir results")
    
    print("\n" + "="*70)
    print("✅ Debug complete!")
    print("="*70 + "\n")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python debug_contour.py <csv_file>")
        print("\nExample:")
        print("  python debug_contour.py data.csv")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    debug_column_detection(csv_path)