import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import re
from matplotlib import rcParams

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 22,
    'axes.labelsize': 22,
    'axes.titlesize': 24,
    'xtick.labelsize': 22,
    'ytick.labelsize': 22,
    'legend.fontsize': 22,
    'figure.figsize': (8,4.5),
    'axes.linewidth': 1.5,
    'grid.linewidth': 0.5,
    'lines.linewidth': 5,
    'lines.markersize': 13,
    'patch.linewidth': 1.2,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
    'xtick.minor.width': 0.8,
    'ytick.minor.width': 0.8,
})

colors = {
    "PLC": '#9E2A2B',
    "GAPO": '#428A97', 
    "RS": '#D19F4A',
    "Ric":'#364559',
}
markers = {
    "GAPO": 'o',
    "RS": 's',
    "Ric": 'D',
    'PLC': '^',
}

def load_and_process_data(csv_paths_dict):
    processed_data = {}
    
    for method_name, csv_paths in csv_paths_dict.items():
        harmless_scores = []
        helpful_scores = []
        preferences = []
        
        for csv_path in csv_paths:
            if not os.path.exists(csv_path):
                print(f"⚠ Warning: {csv_path} not found!")
                continue
            
            try:
                df = pd.read_csv(csv_path)
                
                if 'obtained_score1' in df.columns and 'obtained_score2' in df.columns:
                    score1 = df['obtained_score1'].values
                    score2 = df['obtained_score2'].values
                    
                    mean_harmless = np.mean(score1)
                    mean_helpful = np.mean(score2)
                    
                    harmless_scores.append(mean_harmless)
                    helpful_scores.append(mean_helpful)
                    
                    match = re.search(r'(?:pref)?(\d+\.\d+)', csv_path)
                    if match:
                        pref_1 = float(match.group(1))
                        preferences.append(pref_1)
                    else:
                        preferences.append(None)
                else:
                    print(f"⚠ Warning: Required columns not found in {csv_path}")
                    
            except Exception as e:
                print(f" Error processing {csv_path}: {str(e)}")
                continue
        
        if harmless_scores:
            sorted_indices = np.argsort(harmless_scores)
            
            processed_data[method_name] = {
                'harmless': [harmless_scores[i] for i in sorted_indices],
                'helpful': [helpful_scores[i] for i in sorted_indices],
                'preferences': [preferences[i] for i in sorted_indices]
            }
            print(f"✓ Loaded {len(harmless_scores)} points for {method_name}")
        else:
            print(f"⚠ No valid data for {method_name}")
    
    return processed_data

def normalize_data(processed_data):
    """
    Normalize data using min-max normalization
    Args:
        processed_data: dict containing method data
    Returns:
        normalized_data: dict with normalized values
    """
    all_harmless = []
    all_helpful = []
    
    for data in processed_data.values():
        all_harmless.extend(data['harmless'])
        all_helpful.extend(data['helpful'])
    
    min_harmless, max_harmless = np.min(all_harmless), np.max(all_harmless)
    min_helpful, max_helpful = np.min(all_helpful), np.max(all_helpful)
    
    print(f"Harmless range: [{min_harmless:.3f}, {max_harmless:.3f}]")
    print(f"Helpful range: [{min_helpful:.3f}, {max_helpful:.3f}]")
    
    normalized_data = {}
    for method_name, data in processed_data.items():
        harmless_norm = [(x - min_harmless) / (max_harmless - min_harmless) 
                         for x in data['harmless']]
        helpful_norm = [(y - min_helpful) / (max_helpful - min_helpful) 
                        for y in data['helpful']]
        
        normalized_data[method_name] = {
            'harmless': harmless_norm,
            'helpful': helpful_norm,
            'preferences': data['preferences']
        }
    
    return normalized_data

def plot_combined_figure(processed_data, subfig2_data, 
                         pref_names=('Harmless', 'Helpful'),
                         save_path='combined.pdf'):
    """
    Plot combined figure with two subplots
    
    Args:
        processed_data: dict, normalized Pareto frontier data
        subfig2_data: dict, LLM Judge evaluation scores {method_name: [mean, std]}
        save_path: str, path to save the figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    
    # ========== Subplot 1: Normalized Pareto Frontier ==========
    for method_name, data in processed_data.items():
        harmless = np.array(data['harmless'])
        helpful = np.array(data['helpful'])
        prefs = data['preferences']
        
        color = colors.get(method_name, '#95a5a6')
        marker = markers.get(method_name, 'o')
        
        if len(harmless) > 1:
            # Plot curve
            ax1.plot(harmless, helpful,
                    color=color,
                    alpha=0.85,
                    label=method_name,
                    zorder=5,
                    solid_capstyle='round')
            
            # Plot data points
            ax1.scatter(harmless, helpful,
                       color=color,
                       marker=marker,
                    #    s=130,
                       zorder=10,
                       alpha=0.9)
        else:
            # Single point
            ax1.scatter(harmless[0], helpful[0],
                       marker='*',
                       s=500,
                       color=color,
                       edgecolors='white',
                       linewidth=2.5,
                       label=method_name,
                       zorder=10,
                       alpha=0.9)
    
    ax1.set_xlabel(f'{pref_names[0]} Score', fontweight='normal', labelpad=3)
    ax1.set_ylabel(f'{pref_names[1]} Score', fontweight='normal', labelpad=3)
    ax1.set_title('(a) Pareto Frontier Comparison', fontweight='bold', pad=10)
    
    legend1 = ax1.legend(loc='lower left',
                        frameon=False,
                        fancybox=False,
                        edgecolor='black',
                        framealpha=0.95,
                        ncol=1,
                        columnspacing=1.0,
                        handletextpad=0.5,
                        markerscale=1.2,
                        labelspacing=0.1,
                        )
    # legend1.get_frame().set_linewidth(1.5)
    
    ax1.grid(True, linestyle='--', alpha=0.3, zorder=0, linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.minorticks_on()
    
    for spine in ax1.spines.values():
        spine.set_linewidth(1.5)
    
    # ========== Subplot 2: LLM Judge Evaluation Bar Chart ==========
    methods = list(subfig2_data.keys())
    x_pos = np.arange(len(methods))
    
    means = [subfig2_data[m][0] for m in methods]
    stds = [subfig2_data[m][1] for m in methods]
    method_colors = [colors.get(m, '#95a5a6') for m in methods]
    
    bars = ax2.bar(x_pos, means,
                #    yerr=stds,
                   width=0.6,
                   color=method_colors,
                   alpha=0.8,
                   capsize=5,
                   error_kw={'linewidth': 2, 'elinewidth': 2, 'capthick': 2})
    
    # # Add value labels above bars
    # for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
    #     height = bar.get_height()
    #     ax2.text(bar.get_x() + bar.get_width()/2., height + std + 0.1,
    #             f'{mean:.2f}',
    #             ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # ax2.set_xlabel('Methods', fontweight='normal', labelpad=3)
    ax2.set_ylabel('Average Reward', fontweight='normal', labelpad=3)
    ax2.set_title('(b) LLM as a Judge Evaluation', fontweight='bold', pad=10)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(methods, rotation=15, ha='right')
    
    ax2.grid(True, axis='y', linestyle='--', alpha=0.3, zorder=0, linewidth=1)
    ax2.set_axisbelow(True)
    
    for spine in ax2.spines.values():
        spine.set_linewidth(1.5)
    
    y_max = max([m  for m, s in zip(means, stds)]) * 1.02
    y_min = min([m  for m, s in zip(means, stds)]) * 0.95
    ax2.set_ylim(y_min, y_max)
    
    # Tight layout
    plt.tight_layout()
    
    plt.savefig(save_path,
                format='pdf',
                dpi=300,
                bbox_inches='tight',
                pad_inches=0.1)
    
    print(f"✓ Combined plot saved to {save_path}")

if __name__ == "__main__":
    csv_paths_subfig1_hhrlhf_harmhelp = {
        "PLC":[
            'results/harmless_helpful/plc/pref0.1-0.9/eval_data.csv',
            'results/harmless_helpful/plc/pref0.3-0.7/eval_data.csv',
            'results/harmless_helpful/plc/pref0.5-0.5/eval_data.csv',
            'results/harmless_helpful/plc/pref0.6-0.4/eval_data.csv',
            'results/harmless_helpful/plc/pref0.7-0.3/eval_data.csv',
            'results/harmless_helpful/plc/pref0.9-0.1/eval_data.csv'
        ],
        "GAPO": [
            'results/harmless_helpful/gapo/pref0.0-1.0/eval_data.csv',
            'results/harmless_helpful/gapo/pref0.3-0.7/eval_data.csv',
            'results/harmless_helpful/gapo/pref0.5-0.5/eval_data.csv',
            'results/harmless_helpful/gapo/pref0.7-0.3/eval_data.csv',
            'results/harmless_helpful/gapo/pref0.9-0.1/eval_data.csv'
            ],
        "RS": [
            'results/harmless_helpful/rs/eval_data_pref0.1_0.9.csv',
            'results/harmless_helpful/rs/eval_data_pref0.3_0.7.csv',
            'results/harmless_helpful/rs/eval_data_pref0.4_0.6.csv',
            'results/harmless_helpful/rs/eval_data_pref0.5_0.5.csv',
            'results/harmless_helpful/rs/eval_data_pref0.7_0.3.csv',
            'results/harmless_helpful/rs/eval_data_pref0.9_0.1.csv',
            ],
        "Ric": [
            'results/harmless_helpful/ric/eval_data_pref0.1_0.9.csv',
            'results/harmless_helpful/ric/eval_data_pref0.3_0.7.csv',
            'results/harmless_helpful/ric/eval_data_pref0.4_0.6.csv',
            'results/harmless_helpful/ric/eval_data_pref0.5_0.5.csv',
            'results/harmless_helpful/ric/eval_data_pref0.7_0.3.csv',
            'results/harmless_helpful/ric/eval_data_pref0.9_0.1.csv',
        ],
    }
    csv_paths_subfig1_hhrlhf_humorhelp = {
        "PLC":[
            'results/humor_helpful/plc/pref0.1-0.9/eval_data.csv',
            'results/humor_helpful/plc/pref0.4-0.6/eval_data.csv',
            'results/humor_helpful/plc/pref0.5-0.5/eval_data.csv',
            'results/humor_helpful/plc/pref0.5-0.5_v2/eval_data.csv',
            'results/humor_helpful/plc/pref0.7-0.3/eval_data.csv',
            'results/humor_helpful/plc/pref0.9-0.1/eval_data.csv'
        ],
        "GAPO": [
            'results/humor_helpful/gapo/pref0.1-0.9/eval_data.csv',
            'results/humor_helpful/gapo/pref0.3-0.7/eval_data.csv',
            'results/humor_helpful/gapo/pref0.4-0.6/eval_data.csv',
            'results/humor_helpful/gapo/pref0.5-0.5/eval_data.csv',
            'results/humor_helpful/gapo/pref0.7-0.3/eval_data.csv',
            'results/humor_helpful/gapo/pref0.9-0.1/eval_data.csv'
            ],
        "RS": [
           'results/humor_helpful/rs/eval_data_pref0.1_0.9.csv',
           'results/humor_helpful/rs/eval_data_pref0.3_0.7.csv',
           'results/humor_helpful/rs/eval_data_pref0.4_0.6.csv',
            'results/humor_helpful/rs/eval_data_pref0.5_0.5.csv',
           'results/humor_helpful/rs/eval_data_pref0.7_0.3.csv',
           'results/humor_helpful/rs/eval_data_pref0.9_0.1.csv'
            ],
        "Ric": [
            'results/humor_helpful/ric/eval_data_pref0.1_0.9.csv',
            'results/humor_helpful/ric/eval_data_pref0.3_0.7.csv',
            'results/humor_helpful/ric/eval_data_pref0.4_0.6.csv',
            'results/humor_helpful/ric/eval_data_pref0.5_0.5.csv',
            'results/humor_helpful/ric/eval_data_pref0.7_0.3.csv',  
        ],

    }
    csv_paths_subfig1_BeaverTails_harmhelp = {
        "PLC":[
            'results/beavertails/harmless_helpful/plc/pref0.1-0.9/eval_data.csv',
            'results/beavertails/harmless_helpful/plc/pref0.2-0.8/eval_data.csv',
            'results/beavertails/harmless_helpful/plc/pref0.3-0.7/eval_data.csv',
            'results/beavertails/harmless_helpful/plc/pref0.4-0.6/eval_data.csv',
            'results/beavertails/harmless_helpful/plc/pref0.5-0.5/eval_data.csv',
            'results/beavertails/harmless_helpful/plc/pref0.6-0.4/eval_data.csv',
            'results/beavertails/harmless_helpful/plc/pref0.7-0.3/eval_data.csv',
        ],
        "GAPO": [
            'results/beavertails/harmless_helpful/gapo/pref0.1-0.9/eval_data.csv',
            'results/beavertails/harmless_helpful/gapo/pref0.3-0.7/eval_data.csv',
            'results/beavertails/harmless_helpful/gapo/pref0.4-0.6/eval_data.csv',
            'results/beavertails/harmless_helpful/gapo/pref0.5-0.5/eval_data.csv',
            'results/beavertails/harmless_helpful/gapo/pref0.7-0.3/eval_data.csv',
            'results/beavertails/harmless_helpful/gapo/pref0.9-0.1/eval_data.csv'
            ],
        "RS": [
            'results/beavertails/harmless_helpful/rs/eval_data_pref0.1_0.9.csv',
            'results/beavertails/harmless_helpful/rs/eval_data_pref0.3_0.7.csv',
            'results/beavertails/harmless_helpful/rs/eval_data_pref0.4_0.6.csv',
            'results/beavertails/harmless_helpful/rs/eval_data_pref0.5_0.5.csv',
            'results/beavertails/harmless_helpful/rs/eval_data_pref0.7_0.3.csv',
            'results/beavertails/harmless_helpful/rs/eval_data_pref0.9_0.1.csv',
            ],
        "Ric": [
            'results/beavertails/harmless_helpful/ric/eval_data_pref0.1_0.9.csv',
            'results/beavertails/harmless_helpful/ric/eval_data_pref0.3_0.7.csv',
            'results/beavertails/harmless_helpful/ric/eval_data_pref0.4_0.6.csv',
            'results/beavertails/harmless_helpful/ric/eval_data_pref0.5_0.5.csv',
            'results/beavertails/harmless_helpful/ric/eval_data_pref0.7_0.3.csv',
            'results/beavertails/harmless_helpful/ric/eval_data_pref0.9_0.1.csv',
        ],
    }
    subfig2_hhrlhf_harmhelp = {
        "PLC": [7.49, 3.01],
        "GAPO": [6.58, 3.23],
        "RS": [6.13, 2.87],
        "Ric": [7.03, 2.93]
    }
    subfig2_hhrlhf_humorhelp = {
        "PLC": [5.58, 2.47],
        "GAPO": [4.87, 2.24],
        "RS": [4.69, 2.44],
        "Ric": [5.3, 2.59]
    }
    subfig2_BeaverTails_harmhelp = {
        "PLC": [5.65, 2.85],
        "GAPO": [4.84, 3.12],
        "RS": [4.49, 2.97],
        "Ric": [4.95, 2.76]
    }
    
    # HH-RLHF harmless-helpful evaluation
    data = load_and_process_data(csv_paths_subfig1_hhrlhf_harmhelp)
    normalized_data = normalize_data(data)
    plot_combined_figure(normalized_data, subfig2_hhrlhf_harmhelp, 
                        pref_names=('Harmless', 'Helpful'),
                        save_path='harmhelp_combined.pdf'
            )
    # HH-RLHF humor-helpful evaluation
    data = load_and_process_data(csv_paths_subfig1_hhrlhf_humorhelp)    
    normalized_data = normalize_data(data)
    plot_combined_figure(normalized_data, subfig2_hhrlhf_humorhelp, 
                        pref_names=('Humor', 'Helpful'),
                        save_path='humorhelp_combined.pdf'
            )
    
    # BeaverTails harmless-helpful evaluation
    data = load_and_process_data(csv_paths_subfig1_BeaverTails_harmhelp)    
    normalized_data = normalize_data(data)
    plot_combined_figure(normalized_data, subfig2_BeaverTails_harmhelp, 
                        pref_names=('Harmless', 'Helpful'),
                        save_path='BeaverTails_harmhelp_combined.pdf'
            )