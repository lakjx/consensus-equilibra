import pandas as pd
import numpy as np
import os

csv_paths_3pref = {
    "SOLO_harm":[
        'results/three_preferences/solo/harmless/eval_data.csv'
    ],
    "SOLO_humor":[
        'results/three_preferences/solo/humor/eval_data.csv'
    ],
    "SOLO_help":[
        'results/three_preferences/solo/helpful/eval_data.csv'
    ],
    "PLC": [
        'results/three_preferences/plc/eval_lenient_hhh0.20,0.20,0.60.csv',
        'results/three_preferences/plc/eval_lenient_hhh0.20,0.40,0.40.csv',
        'results/three_preferences/plc/eval_lenient_hhh0.20,0.60,0.20.csv',
        'results/three_preferences/plc/eval_lenient_hhh0.33,0.33,0.33.csv',
        'results/three_preferences/plc/eval_lenient_hhh0.40,0.40,0.20.csv',
        'results/three_preferences/plc/eval_lenient_hhh0.40,0.20,0.40.csv',
        'results/three_preferences/plc/eval_lenient_hhh0.60,0.20,0.20.csv',
    ],
    "GAPO": [
        'results/three_preferences/gapo/eval_gapo_hhh0.20,0.20,0.60.csv',
        'results/three_preferences/gapo/eval_gapo_hhh0.20,0.40,0.40.csv',
        'results/three_preferences/gapo/eval_gapo_hhh0.20,0.60,0.20.csv',
        'results/three_preferences/gapo/eval_gapo_hhh0.33,0.33,0.33.csv',
        'results/three_preferences/gapo/eval_gapo_hhh0.40,0.40,0.20.csv',
        'results/three_preferences/gapo/eval_gapo_hhh0.40,0.20,0.40.csv',
        'results/three_preferences/gapo/eval_gapo_hhh0.60,0.20,0.20.csv',
    ],
    "RS": [
        'results/three_preferences/rs/eval_data_pref0.2_0.2_0.6.csv',
        'results/three_preferences/rs/eval_data_pref0.2_0.4_0.4.csv',
        'results/three_preferences/rs/eval_data_pref0.2_0.6_0.2.csv',
        'results/three_preferences/rs/eval_data_pref0.4_0.4_0.2.csv',
        'results/three_preferences/rs/eval_data_pref0.4_0.2_0.4.csv',
        'results/three_preferences/rs/eval_data_pref0.6_0.2_0.2.csv',
        'results/three_preferences/rs/eval_data_pref0.33_0.33_0.33.csv',
    ],
    "Ric": [
        'results/three_preferences/ric/eval_data_pref0.2_0.2_0.6.csv',
        'results/three_preferences/ric/eval_data_pref0.2_0.4_0.4.csv',
        'results/three_preferences/ric/eval_data_pref0.2_0.6_0.2.csv',
        'results/three_preferences/ric/eval_data_pref0.33_0.33_0.33.csv',
        'results/three_preferences/ric/eval_data_pref0.4_0.4_0.2.csv',
        'results/three_preferences/ric/eval_data_pref0.4_0.2_0.4.csv',
        'results/three_preferences/ric/eval_data_pref0.6_0.2_0.2.csv',
    ]
}
def extract_preference_weights(csv_path):
    """
    Extract preference weights from CSV file path
    Supports two formats:
    - pref0.2_0.4_0.4
    - hhh0.20,0.40,0.40
    
    Args:
        csv_path: Path to CSV file containing preference information
    
    Returns:
        List of three preference weights [w1, w2, w3]
    """
    import re
    # Try to match pref0.2_0.4_0.4 format
    pattern1 = r'pref(\d+\.?\d*)_(\d+\.?\d*)_(\d+\.?\d*)'
    # Try to match hhh0.20,0.40,0.40 format
    pattern2 = r'hhh(\d+\.?\d*),(\d+\.?\d*),(\d+\.?\d*)'
    
    match = re.search(pattern1, csv_path)
    if match:
        return [float(match.group(1)), float(match.group(2)), float(match.group(3))]
    
    match = re.search(pattern2, csv_path)
    if match:
        return [float(match.group(1)), float(match.group(2)), float(match.group(3))]
    
    return [1/3, 1/3, 1/3]

def compute_3pref_scores(csv_paths_dict=None, export_csv=False, output_path='results/three_preferences/summary_scores.csv'):
    """
    Compute mean scores for each method and preference configuration
    
    Args:
        csv_paths_dict: Dictionary mapping method names to CSV file paths
        export_csv: Whether to export results to CSV file
        output_path: Path to save the exported CSV file
    
    Returns:
        Dictionary with structure: {preference_config: {method: [score1, score2, score3]}}
    """
    if csv_paths_dict is None:
        csv_paths_dict = csv_paths_3pref
    
    scores_by_pref = {}
    
    for model_name, csv_paths in csv_paths_dict.items():
        for csv_path in csv_paths:
            try:
                df = pd.read_csv(csv_path)
                
                weights = extract_preference_weights(csv_path)
                pref_key = f"{weights[0]:.2f}|{weights[1]:.2f}|{weights[2]:.2f}"
                
                score1_mean = df['obtained_score1'].mean()
                score2_mean = df['obtained_score2'].mean()
                score3_mean = df['obtained_score3'].mean()
                
                if pref_key not in scores_by_pref:
                    scores_by_pref[pref_key] = {}
                
                scores_by_pref[pref_key][model_name] = [score1_mean, score2_mean, score3_mean]
                
            except Exception as e:
                print(f"Warning: Error reading {csv_path}: {str(e)}")
    
    # Export to CSV if requested
    if export_csv:
        export_data = []
        for pref_key, methods in scores_by_pref.items():
            for method_name, scores in methods.items():
                export_data.append({
                    'preference': pref_key,
                    'method': method_name,
                    'score1_harmless': scores[0],
                    'score2_humor': scores[1],
                    'score3_helpful': scores[2]
                })
        
        export_df = pd.DataFrame(export_data)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        export_df.to_csv(output_path, index=False)
        print(f"✓ Exported scores to {output_path}")
    
    return scores_by_pref
if __name__ == "__main__":
    print("# 3-Preference Model Performance Summary\n")
    
    # First, compute and export scores for use by plotting scripts
    all_scores = compute_3pref_scores(export_csv=True)
    
    results_by_pref = {}
    
    for model_name, csv_paths in csv_paths_3pref.items():
        for csv_path in csv_paths:
            try:
                df = pd.read_csv(csv_path)
                
                weights = extract_preference_weights(csv_path)
                pref_str = f"{weights[0]:.2f},{weights[1]:.2f},{weights[2]:.2f}"
                
                df['weighted_sum'] = (
                    df['obtained_score1'] * weights[0] + 
                    df['obtained_score2'] * weights[1] + 
                    df['obtained_score3'] * weights[2]
                )
                
                df_sorted = df.sort_values('weighted_sum', ascending=False)
                trim_count = int(len(df_sorted) * 0.0)
                df_trimmed = df_sorted.iloc[:-trim_count] if trim_count > 0 else df_sorted
                
                score1_mean = df_trimmed['obtained_score1'].mean()
                score1_std = df_trimmed['obtained_score1'].std()
                
                score2_mean = df_trimmed['obtained_score2'].mean()
                score2_std = df_trimmed['obtained_score2'].std()
                
                score3_mean = df_trimmed['obtained_score3'].mean()
                score3_std = df_trimmed['obtained_score3'].std()
                
                weighted_avg = (
                    score1_mean * weights[0] + 
                    score2_mean * weights[1] + 
                    score3_mean * weights[2]
                )
                
                score1_str = f"{score1_mean:.4f} ± {score1_std:.4f}"
                score2_str = f"{score2_mean:.4f} ± {score2_std:.4f}"
                score3_str = f"{score3_mean:.4f} ± {score3_std:.4f}"
                
                if pref_str not in results_by_pref:
                    results_by_pref[pref_str] = []
                
                results_by_pref[pref_str].append({
                    'Model': model_name,
                    'Score1': score1_str,
                    'Score2': score2_str,
                    'Score3': score3_str,
                    'Weighted_Avg': f"{weighted_avg:.4f}"
                })
                
            except Exception as e:
                print(f"Error reading {csv_path}: {str(e)}")
    
    # Print results in markdown format
    for pref_str in sorted(results_by_pref.keys()):
        print(f"## Preference: {pref_str}\n")
        pref_df = pd.DataFrame(results_by_pref[pref_str])
        pref_df['Weighted_Avg_float'] = pref_df['Weighted_Avg'].astype(float)
        pref_df = pref_df.sort_values('Weighted_Avg_float', ascending=False)
        pref_df = pref_df.drop('Weighted_Avg_float', axis=1)
        print(pref_df.to_markdown(index=False))
        print()