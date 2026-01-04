import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 22,
    'axes.labelsize': 22,
    'axes.titlesize': 24,
    'xtick.labelsize': 22,
    'ytick.labelsize': 22,
    'legend.fontsize': 22,
    # 'figure.figsize': (8,4.5),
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
csv_pathes={
    "PLC(ours)":[
            'results/base/llama2_harmless_helpful/eval_data.csv',
            'results/harmless_helpful/plc/pref0.1-0.9/eval_data.csv',
            'results/harmless_helpful/plc/pref0.3-0.7/eval_data.csv',
            'results/harmless_helpful/plc/pref0.5-0.5/eval_data.csv',
            'results/harmless_helpful/plc/pref0.7-0.3/eval_data.csv',
            'results/harmless_helpful/plc/pref0.9-0.1/eval_data.csv'
        ]
}
config_titles = ["Before Alignment", "Weight 0.1-0.9", "Weight 0.3-0.7", "Weight 0.5-0.5", "Weight 0.7-0.3", "Weight 0.9-0.1"]

# Create a 2x3 subplot layout
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

# Flatten axes array for easy indexing
axes = axes.flatten()

# Iterate through all CSV files
for idx, path in enumerate(csv_pathes["PLC(ours)"]):
    # Read CSV file
    df = pd.read_csv(path)
    
    # Extract two reward columns
    score1 = df['obtained_score1'].dropna()
    score2 = df['obtained_score2'].dropna()
    
    # Plot on corresponding subplot
    ax = axes[idx]
    
    # Plot histogram for both rewards
    ax.hist(score1, bins=30, alpha=0.5, label='Score1', color='blue')
    ax.hist(score2, bins=30, alpha=0.5, label='Score2', color='red')
    
    # Set subplot title and labels
    ax.set_title(f'{config_titles[idx]}', fontweight='bold')
    ax.set_xlabel('Reward Value')
    ax.set_ylabel('Frequency')
    ax.legend() if idx == 0 else None
    ax.grid(True, alpha=0.3)

# Adjust spacing between subplots
plt.tight_layout()

# Save figure
plt.savefig('reward_distribution.pdf', dpi=300, bbox_inches='tight')
