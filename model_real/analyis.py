# ============================================================
# GRANOLA OPTIMIZATION - DATA VALIDATION & DIRECT ANALYSIS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

print("🎯 GRANOLA OPTIMIZATION - DATA VALIDATION APPROACH")
print("=" * 60)

# Load data
df_physico = pd.read_csv('Data Riil Penelitian Granola Lokal - Fisikokimia & Bioavailabilitas.csv')
df_sensory = pd.read_csv('Data Riil Penelitian Granola Lokal - Sensori RATA.csv')

# ===========================
# 1. DATA VALIDATION & CLEANING
# ===========================

print("🔍 DATA VALIDATION CHECK:")
print("-" * 40)

# Check for impossible values in sensory data
sensory_outliers = df_sensory[df_sensory['Kesukaan'] > 8]
print(f"❌ Impossible sensory values (>8): {len(sensory_outliers)} records")
print("   Sample of outliers:")
print(sensory_outliers[['Run', 'Kesukaan']].head())

# Remove or cap outliers
df_sensory_clean = df_sensory.copy()
df_sensory_clean['Kesukaan'] = df_sensory_clean['Kesukaan'].clip(1, 8)

# Check bioavailability data
bio_stats = df_physico.groupby('Run')['Bioavailabilitas(%)'].agg(['mean', 'std', 'count'])
print(f"\n📊 Bioavailability statistics by Run:")
print(bio_stats)

# ===========================
# 2. DIRECT DATA ANALYSIS - NO ML
# ===========================

def comprehensive_data_analysis():
    """Comprehensive analysis using actual experimental data"""
    
    # Aggregate clean data
    sensory_agg = df_sensory_clean.groupby('Run').agg({
        'Kesukaan': ['mean', 'std', 'count'],
        'DurasiFermentasi': 'first',
        'SuhuPanggang': 'first', 
        'RasioPemanis': 'first'
    }).reset_index()
    
    sensory_agg.columns = ['Run', 'Pref_Mean', 'Pref_Std', 'Pref_Count', 
                         'DurasiFermentasi', 'SuhuPanggang', 'RasioPemanis']
    
    physico_agg = df_physico.groupby('Run').agg({
        'Bioavailabilitas(%)': ['mean', 'std'],
        'AktivitasAir': 'mean',
        'Tekstur(N)': 'mean'
    }).reset_index()
    
    physico_agg.columns = ['Run', 'Bio_Mean', 'Bio_Std', 'AktivitasAir', 'Tekstur']
    
    # Merge data
    df_analysis = pd.merge(sensory_agg, physico_agg, on='Run')
    
    # Calculate composite scores with different weightings
    df_analysis['Composite_60_40'] = (
        df_analysis['Pref_Mean'] / df_analysis['Pref_Mean'].max() * 0.6 +
        df_analysis['Bio_Mean'] / df_analysis['Bio_Mean'].max() * 0.4
    )
    
    df_analysis['Composite_50_50'] = (
        df_analysis['Pref_Mean'] / df_analysis['Pref_Mean'].max() * 0.5 +
        df_analysis['Bio_Mean'] / df_analysis['Bio_Mean'].max() * 0.5
    )
    
    df_analysis['Composite_70_30'] = (
        df_analysis['Pref_Mean'] / df_analysis['Pref_Mean'].max() * 0.7 +
        df_analysis['Bio_Mean'] / df_analysis['Bio_Mean'].max() * 0.3
    )
    
    return df_analysis

df_analysis = comprehensive_data_analysis()

print(f"\n📊 COMPREHENSIVE DATA ANALYSIS:")
print("=" * 50)

# Display all formulations with their performance
print("\n🧪 ALL FORMULATIONS WITH PERFORMANCE:")
for _, row in df_analysis.iterrows():
    print(f"  Run {int(row['Run'])}: {row['DurasiFermentasi']}h/{row['SuhuPanggang']}°C/R{row['RasioPemanis']} → "
          f"Pref: {row['Pref_Mean']:.2f}±{row['Pref_Std']:.2f}, "
          f"Bio: {row['Bio_Mean']:.1f}%±{row['Bio_Std']:.1f}%")

# ===========================
# 3. FIND OPTIMAL FORMULATIONS
# ===========================

def find_optimal_formulations(df):
    """Find optimal formulations using different strategies"""
    
    strategies = {
        'Balanced (60-40)': 'Composite_60_40',
        'Equal Weight (50-50)': 'Composite_50_50', 
        'Sensory Focus (70-30)': 'Composite_70_30',
        'Sensory Only': 'Pref_Mean',
        'Bioavailability Only': 'Bio_Mean'
    }
    
    results = {}
    
    print(f"\n🎯 OPTIMAL FORMULATIONS BY STRATEGY:")
    print("=" * 50)
    
    for strategy, column in strategies.items():
        best = df.nlargest(3, column)
        results[strategy] = best
        
        print(f"\n📈 {strategy}:")
        for _, row in best.iterrows():
            if 'Composite' in column:
                score = row[column]
            else:
                score = row['Pref_Mean'] if 'Pref' in column else row['Bio_Mean']
            
            print(f"  Run {int(row['Run'])}: {row['DurasiFermentasi']}h/{row['SuhuPanggang']}°C/R{row['RasioPemanis']} → "
                  f"Pref: {row['Pref_Mean']:.2f}, Bio: {row['Bio_Mean']:.1f}%, "
                  f"Score: {score:.3f}")
    
    return results

optimal_results = find_optimal_formulations(df_analysis)

# ===========================
# 4. PARAMETER OPTIMIZATION ANALYSIS
# ===========================

def parameter_optimization_analysis(df):
    """Analyze optimal parameters using actual data"""
    
    print(f"\n🔬 PARAMETER OPTIMIZATION ANALYSIS:")
    print("=" * 50)
    
    # Analyze by fermentation duration
    print(f"\n⏱️  FERMENTATION DURATION ANALYSIS:")
    for duration in sorted(df['DurasiFermentasi'].unique()):
        subset = df[df['DurasiFermentasi'] == duration]
        avg_pref = subset['Pref_Mean'].mean()
        avg_bio = subset['Bio_Mean'].mean()
        print(f"  {duration}h: Pref = {avg_pref:.2f}, Bio = {avg_bio:.1f}% "
              f"({len(subset)} formulations)")
    
    # Analyze by temperature
    print(f"\n🌡️  TEMPERATURE ANALYSIS:")
    for temp in sorted(df['SuhuPanggang'].unique()):
        subset = df[df['SuhuPanggang'] == temp]
        avg_pref = subset['Pref_Mean'].mean()
        avg_bio = subset['Bio_Mean'].mean()
        print(f"  {temp}°C: Pref = {avg_pref:.2f}, Bio = {avg_bio:.1f}% "
              f"({len(subset)} formulations)")
    
    # Analyze by sweetener ratio
    print(f"\n🍯 SWEETENER RATIO ANALYSIS:")
    for ratio in sorted(df['RasioPemanis'].unique()):
        subset = df[df['RasioPemanis'] == ratio]
        avg_pref = subset['Pref_Mean'].mean()
        avg_bio = subset['Bio_Mean'].mean()
        print(f"  R{ratio}: Pref = {avg_pref:.2f}, Bio = {avg_bio:.1f}% "
              f"({len(subset)} formulations)")

parameter_optimization_analysis(df_analysis)

# ===========================
# 5. STATISTICAL SIGNIFICANCE TESTING
# ===========================

def statistical_analysis():
    """Perform statistical significance testing"""
    
    print(f"\n📊 STATISTICAL SIGNIFICANCE ANALYSIS:")
    print("=" * 50)
    
    # Group by key parameters and test differences
    parameters = {
        'Fermentation': 'DurasiFermentasi',
        'Temperature': 'SuhuPanggang', 
        'Sweetener': 'RasioPemanis'
    }
    
    for param_name, param_col in parameters.items():
        groups = []
        group_labels = []
        
        for value in sorted(df_analysis[param_col].unique()):
            group_data = df_analysis[df_analysis[param_col] == value]['Pref_Mean']
            groups.append(group_data)
            group_labels.append(f"{value}{'h' if param_name == 'Fermentation' else '°C' if param_name == 'Temperature' else ''}")
        
        if len(groups) > 1:
            # Perform ANOVA
            f_stat, p_value = stats.f_oneway(*groups)
            print(f"\n{param_name}: F-statistic = {f_stat:.3f}, p-value = {p_value:.3f}")
            
            if p_value < 0.05:
                print(f"  ✅ SIGNIFICANT differences in sensory preference")
            else:
                print(f"  ⚠️  NO significant differences in sensory preference")
            
            # Show group means
            for label, group in zip(group_labels, groups):
                print(f"    {label}: Mean preference = {group.mean():.2f}")

statistical_analysis()

# ===========================
# 6. COMPREHENSIVE VISUALIZATION
# ===========================

plt.figure(figsize=(18, 12))

# 1. Overall Performance Scatter
plt.subplot(2, 3, 1)
scatter = plt.scatter(df_analysis['Pref_Mean'], df_analysis['Bio_Mean'], 
                     c=df_analysis['Composite_60_40'], s=100, cmap='viridis', alpha=0.7)
plt.colorbar(scatter, label='Composite Score')
plt.xlabel('Sensory Preference')
plt.ylabel('Bioavailability (%)')
plt.title('Overall Performance Landscape')

# Highlight top 3 formulations
top_3 = df_analysis.nlargest(3, 'Composite_60_40')
for _, row in top_3.iterrows():
    plt.annotate(f"Run {int(row['Run'])}", 
                (row['Pref_Mean'], row['Bio_Mean']),
                xytext=(5, 5), textcoords='offset points')

# 2. Parameter Effects - Fermentation
plt.subplot(2, 3, 2)
for duration in df_analysis['DurasiFermentasi'].unique():
    subset = df_analysis[df_analysis['DurasiFermentasi'] == duration]
    plt.scatter(subset['Pref_Mean'], subset['Bio_Mean'], 
                label=f'{duration}h', s=80, alpha=0.7)
plt.xlabel('Sensory Preference')
plt.ylabel('Bioavailability (%)')
plt.legend(title='Fermentation')
plt.title('Fermentation Duration Effects')

# 3. Parameter Effects - Temperature
plt.subplot(2, 3, 3)
for temp in df_analysis['SuhuPanggang'].unique():
    subset = df_analysis[df_analysis['SuhuPanggang'] == temp]
    plt.scatter(subset['Pref_Mean'], subset['Bio_Mean'], 
                label=f'{temp}°C', s=80, alpha=0.7)
plt.xlabel('Sensory Preference')
plt.ylabel('Bioavailability (%)')
plt.legend(title='Temperature')
plt.title('Temperature Effects')

# 4. Parameter Effects - Sweetener
plt.subplot(2, 3, 4)
for ratio in df_analysis['RasioPemanis'].unique():
    subset = df_analysis[df_analysis['RasioPemanis'] == ratio]
    plt.scatter(subset['Pref_Mean'], subset['Bio_Mean'], 
                label=f'R{ratio}', s=80, alpha=0.7)
plt.xlabel('Sensory Preference')
plt.ylabel('Bioavailability (%)')
plt.legend(title='Sweetener Ratio')
plt.title('Sweetener Ratio Effects')

# 5. Top Formulations Comparison
plt.subplot(2, 3, 5)
top_formulations = df_analysis.nlargest(5, 'Composite_60_40')
formulation_labels = [f"Run {int(row['Run'])}\n{row['DurasiFermentasi']}h/{row['SuhuPanggang']}°C/R{row['RasioPemanis']}" 
                     for _, row in top_formulations.iterrows()]

pref_scores = top_formulations['Pref_Mean'].values
bio_scores = top_formulations['Bio_Mean'].values
composite_scores = top_formulations['Composite_60_40'].values

x = np.arange(len(formulation_labels))
width = 0.25

plt.bar(x - width, pref_scores, width, label='Preference', alpha=0.7)
plt.bar(x, bio_scores, width, label='Bioavailability', alpha=0.7)
plt.bar(x + width, composite_scores * 8, width, label='Composite × 8', alpha=0.7)

plt.xlabel('Formulations')
plt.ylabel('Scores')
plt.xticks(x, formulation_labels, rotation=45)
plt.legend()
plt.title('Top 5 Formulations Comparison')

# 6. Performance Ranges
plt.subplot(2, 3, 6)
metrics = ['Pref_Mean', 'Bio_Mean']
metric_names = ['Sensory Preference', 'Bioavailability']
colors = ['lightblue', 'lightcoral']

for i, (metric, name) in enumerate(zip(metrics, metric_names)):
    data = df_analysis[metric]
    plt.barh(i, data.max() - data.min(), left=data.min(), 
             color=colors[i], alpha=0.7, label=name)
    plt.text(data.mean(), i, f'{data.mean():.2f}', 
             ha='center', va='center', fontweight='bold')

plt.xlabel('Score Range')
plt.yticks(range(len(metrics)), metric_names)
plt.legend()
plt.title('Performance Ranges Across Formulations')

plt.tight_layout()
plt.show()

# ===========================
# 7. FINAL VALIDATED RECOMMENDATION
# ===========================

print("\n" + "="*60)
print("🎯 FINAL VALIDATED RECOMMENDATION")
print("="*60)

# Get the best overall formulation
best_overall = df_analysis.nlargest(1, 'Composite_60_40').iloc[0]
runner_up = df_analysis.nlargest(2, 'Composite_60_40').iloc[1]

print(f"\n🏆 BEST VALIDATED FORMULATION (Based on Actual Data):")
print(f"  • Run: {int(best_overall['Run'])}")
print(f"  • Durasi Fermentasi: {best_overall['DurasiFermentasi']} jam")
print(f"  • Suhu Panggang: {best_overall['SuhuPanggang']}°C")
print(f"  • Rasio Pemanis: {best_overall['RasioPemanis']}")
print(f"  • Sensory Preference: {best_overall['Pref_Mean']:.2f}/8.0 ± {best_overall['Pref_Std']:.2f}")
print(f"  • Bioavailability: {best_overall['Bio_Mean']:.1f}% ± {best_overall['Bio_Std']:.1f}%")
print(f"  • Composite Score: {best_overall['Composite_60_40']:.3f}")

print(f"\n🥈 RUNNER-UP FORMULATION:")
print(f"  • Run: {int(runner_up['Run'])}")
print(f"  • Parameters: {runner_up['DurasiFermentasi']}h/{runner_up['SuhuPanggang']}°C/R{runner_up['RasioPemanis']}")
print(f"  • Preference: {runner_up['Pref_Mean']:.2f}, Bio: {runner_up['Bio_Mean']:.1f}%")

print(f"\n📊 KEY INSIGHTS FROM DATA ANALYSIS:")
print(f"  • Best Fermentation: {df_analysis.groupby('DurasiFermentasi')['Composite_60_40'].mean().idxmax()}h")
print(f"  • Best Temperature: {df_analysis.groupby('SuhuPanggang')['Composite_60_40'].mean().idxmax()}°C")
print(f"  • Best Sweetener Ratio: R{df_analysis.groupby('RasioPemanis')['Composite_60_40'].mean().idxmax()}")

print(f"\n🚀 IMPLEMENTATION STRATEGY:")
print(f"  1. ✅ USE Run {int(best_overall['Run'])} - Validated by actual experiments")
print(f"  2. Parameters: {best_overall['DurasiFermentasi']}h/{best_overall['SuhuPanggang']}°C/R{best_overall['RasioPemanis']}")
print(f"  3. Expected: Preference ≈ {best_overall['Pref_Mean']:.2f}/8.0, Bio ≈ {best_overall['Bio_Mean']:.1f}%")

print(f"\n🔬 VALIDATION PLAN:")
print(f"  1. Produce validation batch with above parameters")
print(f"  2. Conduct sensory evaluation (30+ panelists)")
print(f"  3. Measure bioavailability (3 replicates)")
print(f"  4. Compare with expected performance")

print(f"\n💡 WHY THIS APPROACH IS BETTER:")
print(f"  ✅ Uses ACTUAL experimental results (no model uncertainty)")
print(f"  ✅ Considers both sensory AND nutritional quality")
print(f"  ✅ Based on statistical analysis of real data")
print(f"  ✅ No risk of model overfitting or wrong predictions")