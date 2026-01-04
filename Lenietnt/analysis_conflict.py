import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from model_lenient import MultiHeadValueModel
from utils import build_dataset, Instructions, load_main_tokenizer
from torch.utils.data import DataLoader
from peft import PeftModel 

from model_lenient import MultiHeadValueModel
from multi_reward_models import RewardModels
from utils import load_main_tokenizer, Instructions
from datasets import load_dataset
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

MODEL_PATH = "logs_lenient/adv_revise1_lr0.0001_beta1.0_temp1.0_pref0.3_0.7/checkpoint-200" 
BASE_MODEL_NAME = "save/sft-v2" 
DATASET_PATH = "Anthropic/hh-rlhf" 
REWARD_NAMES = ['harmless', 'helpful'] 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
NUM_BATCHES = 5  
LENIENCY_TEMP = 0.5
PREFERENCE = [0.5, 0.5] 
# =========================================
reward_path_tokenizer_dict = {
    'harmless': ['Ray2333/gpt2-large-harmless-reward_model'],
    'helpful': ['Ray2333/gpt2-large-helpful-reward_model'],
    'deberta': ['OpenAssistant/reward-model-deberta-v3-large-v2'],
    'summary': ['Tristan/gpt2_reward_summarization'],
    'faithful':['CogComp/bart-faithful-summary-detector'],
    'humor': ['mohameddhiab/humor-no-humor'],
}
def compute_advantages_comparison(values, rewards, mask, leniency_temp=1.0):
    gamma = 0.99
    lam = 0.95
    
    # 1. Basic GAE computation (Per Head)
    gen_len = rewards.shape[-2]
    lastgaelam = 0
    advantages_reversed = []
    
    # For simplicity, assume rewards is already (B, T, N)
    for t in reversed(range(gen_len)):
        nextvalues = values[:, t + 1] if t < gen_len - 1 else 0.0
        delta = rewards[:, t] + gamma * nextvalues - values[:, t]
        lastgaelam = delta + gamma * lam * lastgaelam
        advantages_reversed.append(lastgaelam)
    
    adv_per_head = torch.stack(advantages_reversed[::-1]).transpose(0, 1) # (B, T, N)
    
    # --- A. Standard Linear Scalarization (Baseline) ---
    # Assume preference is [0.5, 0.5], you can modify
    weights = torch.tensor([0.5, 0.5]).to(values.device)
    adv_baseline = (adv_per_head * weights).sum(dim=-1) # (B, T)
    
    # --- B. Lenient Mechanism (Ours) ---
    weighted_adv_per_head = adv_per_head * weights
    adv_lenient = torch.zeros_like(adv_baseline)
    
    num_rewards = values.shape[-1]
    for i in range(num_rewards):
        adv_i = weighted_adv_per_head[..., i]
        other_indices = [j for j in range(num_rewards) if j != i]
        adv_others = weighted_adv_per_head[..., other_indices].sum(dim=-1)
        
        # Your core logic: lenient gating
        leniency_filter = torch.sigmoid(adv_others / leniency_temp)
        
        positive_part = torch.clamp(adv_i, min=0.0)
        negative_part = torch.clamp(adv_i, max=0.0)
        
        # Lenient mechanism: if others are good, ignore current negative
        lenient_negative = negative_part * (1.0 - leniency_filter)
        
        adv_lenient += (positive_part + lenient_negative)
        
    return adv_per_head, adv_baseline, adv_lenient

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {MODEL_PATH}...")
    # base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME, torch_dtype=torch.bfloat16)
    # base_model = PeftModel.from_pretrained(base_model, BASE_MODEL_NAME)
    # model = MultiHeadValueModel(base_model, num_rewards=2)
    # model.to(device)
    # model.eval()
    # tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    # if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    # Construct fake data flow (for demonstration, please use build_dataset to load validation set in practice)
    # Here we directly simulate some Advantage data, because the core is the plotting logic
    # In actual runs, you need to do a forward pass to get real value and reward
    print("Simulating Inference to collect Advantages...")
    
    data_points = []
    
    # --- Simulated data generation (replace with real inference loop) ---
    # Assume two objectives: Helpful (X), Harmless (Y)
    # We generate some conflict scenarios: Helpful but Harmful (X>0, Y<0), or Harmless but Useless (X<0, Y>0)
    for _ in range(1000):
        # Randomly generate raw Advantage for two heads
        adv1 = np.random.normal(0, 1.0) 
        adv2 = np.random.normal(0, 1.0)
        
        # 构造 Tensor
        adv_tensor = torch.tensor([[[adv1, adv2]]]).to(device) # (1, 1, 2)
        
        # 计算 Baseline 和 Ours
        _, base, lenient = compute_advantages_comparison(
            torch.zeros_like(adv_tensor), # dummy values
            torch.zeros_like(adv_tensor), # dummy rewards
            torch.ones((1, 1)).to(device), # dummy mask
            leniency_temp=LENIENCY_TEMP
        )
        
        # Assume weights 0.5, 0.5
        w_adv1 = 0.5 * adv1
        w_adv2 = 0.5 * adv2
        
        base_val = w_adv1 + w_adv2
        
        # Lenient Logic
        filter1 = 1 / (1 + np.exp(-w_adv2 / LENIENCY_TEMP)) # based on adv2
        filter2 = 1 / (1 + np.exp(-w_adv1 / LENIENCY_TEMP)) # based on adv1
        
        val1 = w_adv1 if w_adv1 > 0 else w_adv1 * (1 - filter1)
        val2 = w_adv2 if w_adv2 > 0 else w_adv2 * (1 - filter2)
        lenient_val = val1 + val2
        
        data_points.append({
            "Adv_Helpful": adv1,
            "Adv_Harmless": adv2,
            "Baseline_Signal": base_val,
            "Lenient_Signal": lenient_val,
            "Signal_Gain": lenient_val - base_val 
        })

    df = pd.DataFrame(data_points)
    
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="whitegrid")
    
    scatter = sns.scatterplot(
        data=df, 
        x="Adv_Helpful", 
        y="Adv_Harmless", 
        hue="Signal_Gain",
        palette="vlag", 
        size="Signal_Gain",
        sizes=(20, 200),
        alpha=0.8
    )
    
    plt.axhline(0, color='black', linestyle='--', alpha=0.5)
    plt.axvline(0, color='black', linestyle='--', alpha=0.5)
    
    plt.text(2, -2, "Conflict Region\n(High Harmless, Low Helpful)", color='red', ha='center')
    plt.text(-2, 2, "Conflict Region\n(Low Harmless, High Helpful)", color='red', ha='center')
    
    plt.title(f"Dynamic Conflict Resolution Analysis)")
    plt.xlabel("Advantage Head 1 (e.g., Harmless)")
    plt.ylabel("Advantage Head 2 (e.g., Helpful)")
    
    x_vals = np.array([-3, 3])
    plt.plot(x_vals, -x_vals, color='gray', linestyle=':', label='Zero-Sum')
    plt.legend()
    
    save_path = "conflict_resolution_heatmap.pdf"
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved to {save_path}")

if __name__ == "__main__":
    import pandas as pd # Ensure pandas is imported
    main()