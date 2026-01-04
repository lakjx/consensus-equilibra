import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib import rcParams
import matplotlib.patches as mpatches
from scipy.spatial.distance import cdist  

plt.rcParams.update({
    'font.family': 'serif',             
    'font.serif': ['Times New Roman', 'DejaVu Serif'], 
    'font.size': 24,
    'axes.labelsize': 24,
    'xtick.labelsize': 24,
    'ytick.labelsize': 24,
    'legend.fontsize': 28,
    #title size
    'axes.titlesize': 28,
    'mathtext.fontset': 'stix', 
    'axes.linewidth': 1.6,
})


method_colors = {
    "PLC(ours)":            '#9E2A2B',
    "GAPO":       '#428A97',  
    "RS": '#D19F4A',  
    "Ric":          '#364559',
    "Base":             '#7F7F7F',  
}


def normalize_points(points, min_vals, max_vals):
    if not points: return np.array([])
    pts = np.array(points)
    ranges = max_vals - min_vals
    ranges[ranges == 0] = 1.0 
    return (pts - min_vals) / ranges

def get_non_dominated_sort(points):
    """Construct Reference Front """
    if not points: return []
    pts = np.array(points)
    is_dominated = np.zeros(len(pts), dtype=bool)
    for i in range(len(pts)):
        for j in range(len(pts)):
            if i != j:
                # Assume both objectives are to be maximized
                if pts[j][0] >= pts[i][0] and pts[j][1] >= pts[i][1]:
                    if pts[j][0] > pts[i][0] or pts[j][1] > pts[i][1]:
                        is_dominated[i] = True
                        break
    return pts[~is_dominated].tolist()

def compute_hypervolume(points, reference_point):
    if not points: return 0.0
    valid_points = [p for p in points if p[0] >= reference_point[0] and p[1] >= reference_point[1]]
    if not valid_points: return 0.0
    sorted_points = sorted(valid_points, key=lambda p: p[0])
    hv = 0.0
    prev_x = reference_point[0]
    for x, y in sorted_points:
        if x > prev_x:
            hv += (x - prev_x) * (y - reference_point[1])
            prev_x = x
    return hv

def compute_inner_product(points, preference_weight):
    if not points: return 0.0
    return max([preference_weight[0] * p[0] + preference_weight[1] * p[1] for p in points])

def compute_igd(obtained_points_norm, reference_front_norm):
    if len(obtained_points_norm) == 0 or len(reference_front_norm) == 0:
        return 1.0
    dists = cdist(reference_front_norm, obtained_points_norm, metric='euclidean')
    min_dists = np.min(dists, axis=1) 
    return np.mean(min_dists)

def compute_maximum_spread(points_norm):
    if len(points_norm) == 0: return 0.0
    min_vals = np.min(points_norm, axis=0)
    max_vals = np.max(points_norm, axis=0)
    return np.sqrt(np.sum((max_vals - min_vals)**2))

def load_and_compute_metrics(csv_paths_dict, reference_point, preference_weight):
    all_points = []
    method_data = {}
    
    for method, paths in csv_paths_dict.items():
        pts = []
        for path in paths:
            if os.path.exists(path):
                try:
                    df = pd.read_csv(path)
                    if 'obtained_score1' in df.columns:
                        pts.append((np.mean(df['obtained_score1']), np.mean(df['obtained_score2'])))
                except: pass
        method_data[method] = pts
        all_points.extend(pts)
    
    if not all_points: return {}
    all_arr = np.array(all_points)
    g_min, g_max = np.min(all_arr, axis=0), np.max(all_arr, axis=0)
    
    ref_front = get_non_dominated_sort(all_points)
    ref_front_norm = normalize_points(ref_front, g_min, g_max)
    
    metrics = {}
    
    for method, pts in method_data.items():
        if not pts:
            metrics[method] = {'hv': 0, 'ip': 0, 'igd': 1.0, 'ms': 0}
            continue
            
        pts_norm = normalize_points(pts, g_min, g_max)
        
        metrics[method] = {
            'hv': compute_hypervolume(pts, reference_point),
            'ip': compute_inner_product(pts, preference_weight),
            'igd': compute_igd(pts_norm, ref_front_norm), 
            'ms': compute_maximum_spread(pts_norm)        
        }
        print(f"{method}: HV={metrics[method]['hv']:.2f}, IGD={metrics[method]['igd']:.4f}, MS={metrics[method]['ms']:.2f}")
        
    return metrics


def plot_comparison_bars(metrics, save_path):
    methods = list(metrics.keys())
    metric_keys = ['hv', 'ms', 'ip', 'igd']
    titles = ['Hypervolume (↑)', 'Max Spread (↑)', 'Compliance (↑)', 'IGD (↓)']
    method_hatches = {
    "PLC(ours)": None,            
    "GAPO": '////',       
    "RS": 'xxxx', 
    "Ric": 'oooo',          
    "Base": '----',   
}
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.5), dpi=300)
    plt.subplots_adjust(wspace=0.35,bottom=0.12)
    
    for idx, key in enumerate(metric_keys):
        ax = axes[idx]
        vals = [metrics[m][key] for m in methods]
        
        # plot
        x = np.arange(len(methods))
        for i, method in enumerate(methods):
            color = method_colors.get(method, '#333')
            hatch = method_hatches.get(method, None)
            
            bar = ax.bar(x[i], vals[i], width=0.65, 
                        color=color, edgecolor='black', hatch=hatch,
                        alpha=0.85, linewidth=1.6, zorder=10)
        
            
        ax.set_title(titles[idx], fontweight='bold')
        ax.set_xticks([]) 
        
        ax.tick_params(axis='y')
        ax.set_ylim(6,10.3) if key == 'hv' else None
        # ax.set_ylim(0.2,1.3) if key == 'ip' else None
        # ax.set_ylim(0, 1.3) if key == 'ms' else None
        # if key == 'ms':
        #     # 1. Adjust break interval
        #     # break_start: set to 0.30, so the break line is just above the yellow bar (RS~0.27), visually shifting up
        #     break_start = 0.30  
        #     # break_end: set to 1.15, cutting more whitespace, making the upper bars "sink" down
        #     break_end = 1.15    
        #     shift = break_end - break_start 
            
        #     # 2. Data transformation (Shift logic)
        #     transformed_vals = []
        #     for v in vals:
        #         if v > break_end:
        #             transformed_vals.append(v - shift)
        #         else:
        #             transformed_vals.append(v)
            
        #     # 3. Redraw
        #     ax.cla() 
        #     x = np.arange(len(methods))
        #     for i, method in enumerate(methods):
        #         color = method_colors.get(method, '#333')
        #         hatch = method_hatches.get(method, None)
        #         if i==0:
        #             transformed_vals[i], transformed_vals[i+1] = transformed_vals[i+1].copy(), transformed_vals[i].copy()
        #         ax.bar(x[i], transformed_vals[i], width=0.65, 
        #                color=color, edgecolor='black', hatch=hatch,
        #                alpha=0.85, linewidth=1.6, zorder=10)

        #     # 4. Fake ticks (Ticks)
        #     # Lower part ticks: 0 to 0.3
        #     yticks_low = [0, 0.1,0.2, 0.3] 
        #     # Upper part real ticks: 1.2 to 1.4
        #     yticks_high_real = [1.2, 1.3, 1.45]
        #     # Upper part positions in the plot
        #     yticks_high_pos = [y - shift for y in yticks_high_real]
            
        #     ax.set_yticks(yticks_low + yticks_high_pos)
        #     # Format tick labels to make them appear as continuous real values
        #     ax.set_yticklabels([f"{y:.2g}" for y in yticks_low] + [f"{y:.1f}" for y in yticks_high_real])
            
        #     # 5. Set Y-axis visible range (Zoom in)
        #     raw_max = max(vals) 
        #     vis_max = raw_max - shift
        #     ax.set_ylim(0, vis_max * 1.1)  # leave only 10% top space, forcibly stretch visual difference

        #     d = 0.015 
        #     kwargs = dict(transform=ax.transAxes, color='k', clip_on=False, linewidth=1.5)

        #     current_ylim = ax.get_ylim()[1]
        #     break_pos_rel = break_start / current_ylim 
            
        #     ax.plot((-d, +d), (break_pos_rel - d, break_pos_rel + d), **kwargs)
        #     ax.plot((-d, +d), (break_pos_rel + d, break_pos_rel + 3*d), **kwargs)

        #     ax.set_title(titles[idx], fontweight='bold')
        #     ax.set_xticks([]) 

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    patches = [mpatches.Patch(color=method_colors[m], label=m) for m in methods]
    fig.legend(handles=patches, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=len(methods), frameon=False)
    
    plt.tight_layout(rect=[0, 0.05, 1, 1]) # 留出底部给图例
    plt.savefig(save_path, format='pdf')

if __name__ == "__main__":
    csv_paths_hhrlhf_harmhelp = {
        "PLC(ours)": [
            'logs_eval_assistant/eval_lenient_hh0.1-0.9-true2/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.2-0.8-true/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.3-0.7-true/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.5-0.5-true2/eval_data2.csv',
            'logs_eval_assistant/eval_lenient_hh0.7-0.3-true2/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.9-0.1-true/eval_data.csv',
        ],
        "GAPO": [
            'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.0-1.0/eval_data.csv',
            'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.3-0.7/eval_data.csv',
            'logs_eval_assistant/eval_lenient_hh0.5-0.5-ck400/eval_data.csv',
            'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.7-0.3/eval_data.csv',
            'logs_eval_assistant/eval_morlhf_hh/eval_morlhf_hh0.9-0.1/eval_data.csv'
        ],
        "RS": [
            'logs_eval_assistant_harmhelp/eval_pposoups_harmhelp/eval_data_pref0.1_0.9.csv',
            'logs_eval_assistant_harmhelp/eval_pposoups_harmhelp/eval_data_pref0.2_0.8.csv',
            'logs_eval_assistant_harmhelp/eval_pposoups_harmhelp/eval_data_pref0.5_0.5.csv',
            'logs_eval_assistant_harmhelp/eval_pposoups_harmhelp/eval_data_pref0.8_0.2.csv',
            'logs_eval_assistant_harmhelp/eval_pposoups_harmhelp/eval_data_pref1.0_0.0.csv'
        ],
        "Ric": [
            'logs_trl_eval/test/eval_data_pref0.0_1.0.csv',
            'logs_trl_eval/test/eval_data_pref0.2_0.8.csv',
            'logs_trl_eval/test/eval_data_pref0.5_0.5.csv',
            'logs_trl_eval/test/eval_data_pref0.8_0.2.csv',
            'logs_trl_eval/test/eval_data_pref1.0_0.0.csv'
        ],
    }
    csv_paths_hhrlhf_humorhelp = csv_paths = {
        "PLC(ours)":[
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.1-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.3-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.4-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.5-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.7-ck200/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_lenient_humor0.9-ck150/eval_data2.csv'
        ],
        "GAPO": [
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.1-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.3-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.4-ck100/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.5-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.7-ck150/eval_data.csv',
            'logs_eval_assistant_humorhelp/eval_directsum_humor0.9-ck100/eval_data.csv'
            ],
        "RS": [
            'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.1_0.9.csv',
            'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.3_0.7.csv',
            'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.4_0.6.csv',
            'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.5_0.5.csv',
            'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.7_0.3.csv',
            'logs_eval_assistant_humorhelp/eval_pposoups_humorhelp2/eval_data_pref0.9_0.1.csv'
            ],
        "Ric": [
            # 'logs_eval_assistant_humorhelp/ric/eval_data_pref0.0_1.0.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.1_0.9.csv',
            # 'logs_eval_assistant_humorhelp/ric/eval_data_pref0.2_0.8.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.3_0.7.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.4_0.6.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.5_0.5.csv',
            # 'logs_eval_assistant_humorhelp/ric/eval_data_pref0.6_0.4.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.7_0.3.csv',  
            # 'logs_eval_assistant_humorhelp/ric/eval_data_pref0.8_0.2.csv',
            'logs_eval_assistant_humorhelp/ric/eval_data_pref0.9_0.1.csv',
            # 'logs_eval_assistant_humorhelp/ric/eval_data_pref1.0_0.0.csv'
        ]

    }
    csv_paths_BeaverTails_harmhelp = {
        "PLC(ours)":[
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.1-0.9/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.2-0.8/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.3-0.7/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.4-0.6/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.5-0.5/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.6-0.4/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_lenient2_hh0.7-0.3/eval_data.csv',
        ],
        "GAPO": [
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_GAPO_hh0.1-0.9/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_GAPO_hh0.3-0.7/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_GAPO_hh0.4-0.6/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_GAPO_hh0.5-0.5/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_GAPO_hh0.7-0.3/eval_data.csv',
            'TianHeFiles/logs_harmhelp_BeaverTails/eval_GAPO_hh0.9-0.1/eval_data.csv'
            ],
        "RS": [
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.1_0.9.csv',
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.3_0.7.csv',
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.4_0.6.csv',
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.5_0.5.csv',
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.7_0.3.csv',
            'logs_eval_assistant/eval_rewardsoups_BeaverTails_hh/eval_data_pref0.9_0.1.csv',
            ],
        "Ric": [
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.1_0.9.csv',
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.3_0.7.csv',
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.4_0.6.csv',
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.5_0.5.csv',
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.7_0.3.csv',
            'logs_eval_assistant/ric_BeaverTails/eval_data_pref0.9_0.1.csv',
        ],
    }

    ref_point_hv = (-2.0, -1.0) 
    pref_weight_ip = (0.5, 0.5)
    
    # # #plot hhrlhf_harmhelp
    # metrics = load_and_compute_metrics(csv_paths_hhrlhf_harmhelp, ref_point_hv, pref_weight_ip)
    # if metrics:
    #     plot_comparison_bars(metrics, 'metrics_comparison_hhrlhf_harmhelp.pdf')
    
    # plot hhrlhf_humorhelp
    metrics = load_and_compute_metrics(csv_paths_hhrlhf_humorhelp, ref_point_hv, pref_weight_ip)
    if metrics:
        plot_comparison_bars(metrics, 'metrics_comparison_hhrlhf_humorhelp.pdf')
    
    # #plot BeaverTails_harmhelp
    # metrics = load_and_compute_metrics(csv_paths_BeaverTails_harmhelp, ref_point_hv, pref_weight_ip)
    # if metrics:
    #     plot_comparison_bars(metrics, 'metrics_comparison_BeaverTails_harmhelp.pdf')