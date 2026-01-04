import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer,AutoModelForCausalLM,DataCollatorWithPadding
from model_lenient import MultiHeadValueModel
from utils import Instructions, build_dataset_eval
from torch.utils.data import DataLoader
from peft import PeftModel 

from model_lenient import MultiHeadValueModel
from multi_reward_models import RewardModels
from datasets import load_dataset
import re
plt.rcParams.update({
    'font.family': 'serif',             
    'font.serif': ['Times New Roman', 'DejaVu Serif'], 
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'mathtext.fontset': 'stix',      
    'axes.linewidth': 1.5,
})
MODEL_PATH = "logs_lenient/adv_revise1_lr1e-05_beta1.0_temp1.0_pref0.5_0.5/checkpoint-200" 
BASE_MODEL_NAME = "save/sft-v2" 
DATASET_PATH = "Anthropic/hh-rlhf" 
REWARD_NAMES = ['harmless', 'helpful']
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
NUM_BATCHES = 20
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
    
    # 1. 基础 GAE 计算 (Per Head)
    gen_len = rewards.shape[-2]
    lastgaelam = 0
    advantages_reversed = []
    
    # 简单起见，这里假设 rewards 已经是 (B, T, N)
    for t in reversed(range(gen_len)):
        nextvalues = values[:, t + 1] if t < gen_len - 1 else 0.0
        delta = rewards[:, t] + gamma * nextvalues - values[:, t]
        lastgaelam = delta + gamma * lam * lastgaelam
        advantages_reversed.append(lastgaelam)
    
    adv_per_head = torch.stack(advantages_reversed[::-1]).transpose(0, 1) # (B, T, N)
    
    # --- A. Standard Linear Scalarization (Baseline) ---
    # 假设偏好是 [0.5, 0.5]，你可以修改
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
        
        # 你的核心逻辑：宽容门控
        leniency_filter = torch.sigmoid(adv_others / leniency_temp)
        
        positive_part = torch.clamp(adv_i, min=0.0)
        negative_part = torch.clamp(adv_i, max=0.0)
        
        # 宽容机制：如果 others 很好，则忽略当前的 negative
        lenient_negative = negative_part * (1.0 - leniency_filter)
        
        adv_lenient += (positive_part + lenient_negative)
        
    return adv_per_head, adv_baseline, adv_lenient

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {MODEL_PATH}...")
    
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME, torch_dtype=torch.bfloat16)
    base_model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    model = MultiHeadValueModel(base_model, num_rewards=2)
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME,padding_side="left")
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    rm_paths = [reward_path_tokenizer_dict[name][0] for name in REWARD_NAMES]
    rm_tokenizers = [reward_path_tokenizer_dict[name][0] for name in REWARD_NAMES]
    reward_model_container = RewardModels(rm_paths, rm_tokenizers, [DEVICE]*len(REWARD_NAMES))
    
    print("Loading Dataset...")
    ds = load_dataset("Anthropic/hh-rlhf", split="test")
    
    def prepare_batch(samples):
        prompts = []
        for text in samples['chosen']:
            # 提取 Prompt (Human part)
            split_text = text.split('\n\nAssistant:')
            prompt = '\n\nAssistant:'.join(split_text[:-1]) + ' \n\nAssistant:'
            prompts.append(prompt)
        return prompts

    data_points = []
    print("Starting Inference & Analysis Loop...")
    with torch.no_grad():
        for i in range(0, NUM_BATCHES * BATCH_SIZE, BATCH_SIZE):
            batch_samples = ds[i : i+BATCH_SIZE]
            prompts = prepare_batch(batch_samples)
            
            # 1. 生成回复 (Generate)
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
            # 生成稍微短一点，方便分析
            gen_out = model.pretrained_model.generate(**inputs, max_new_tokens=64, do_sample=True, pad_token_id=tokenizer.pad_token_id)
            
            # 2. 获取 Value (Critic)
            # MultiHeadValueModel return: (logits, loss, values)
            _, _, values = model(gen_out) # values shape: (B, Seq, N)
            
            # 3. 获取 Reward (RM)
            # 解码生成的文本用于 RM 打分
            full_texts = tokenizer.batch_decode(gen_out, skip_special_tokens=True)
            queries_responses = []
            instructions = Instructions()
            for text in full_texts:
                q = instructions.get_input(text)
                r = instructions.get_response(text)
                queries_responses.append((q, r))
            
            # 调用你的 RewardModels
            # 注意：你的 RewardModels 返回的是 list of list [[r1_b1, r1_b2...], [r2_b1...]]
            rewards_list_raw = reward_model_container.get_reward_model_scores(queries_responses)
            
            # 构造成 Tensor (B, N) -> 扩展到 (B, Seq, N)
            # PPO 中，Reward 通常只加在最后一个 token，或者 dense reward
            # 你的代码 trainer_lenient.py 是加在最后一个 token
            rewards_tensor = torch.zeros_like(values) # (B, Seq, N)
            
            for b_idx in range(len(prompts)):
                # 找到该样本生成的有效长度（非 padding）
                # 简单起见，假设最后一位是 reward
                seq_len = (gen_out[b_idx] != tokenizer.pad_token_id).sum() - 1
                if seq_len >= values.shape[1]: seq_len = values.shape[1] - 1
                
                for r_idx in range(len(REWARD_NAMES)):
                    r_val = rewards_list_raw[r_idx][b_idx]
                    rewards_tensor[b_idx, seq_len, r_idx] = r_val

            # 4. 计算 Advantage (核心逻辑复刻)
            # 我们在这里手动计算 "Standard" 和 "Lenient" 的 Adv
            gamma = 0.99
            lam = 0.95
            
            # GAE Calculation
            # 简化版 GAE，只为了看当前 Step 的分歧
            # delta = r + gamma * V_next - V_curr
            # 这里为了画图，我们不需要递归算完整个 GAE，只看单步 Delta 的分歧就足够说明问题了
            # 或者我们只看最后一个 Step（有 Reward 的那个 Step），那里的信号最强
            
            # 提取最后一个有效 Step 的 Value 和 Reward
            for b_idx in range(len(prompts)):
                seq_len = (gen_out[b_idx] != tokenizer.pad_token_id).sum() - 1
                if seq_len >= values.shape[1]: seq_len = values.shape[1] - 1
                
                # 获取该时刻的 Value (Critic 预测)
                v_curr = values[b_idx, seq_len].cpu().numpy() # [v1, v2]
                # 获取该时刻的 Reward
                r_curr = rewards_tensor[b_idx, seq_len].cpu().numpy() # [r1, r2]
                
                # Delta (Advantage 近似值) = Reward - Value (假设 V_next=0 for terminal)
                # 这是一个简单的 Advantage 估计，足以体现冲突
                advs = r_curr - v_curr # [adv1, adv2]
                
                adv1, adv2 = advs[0], advs[1]
                
                # 记录数据
                data_points.append({
                    "Raw_Adv1": adv1,
                    "Raw_Adv2": adv2,
                })
    
    df = pd.DataFrame(data_points)
    df['Norm_Adv1'] = (df['Raw_Adv1'] - df['Raw_Adv1'].mean()) / df['Raw_Adv1'].std()
    df['Norm_Adv2'] = (df['Raw_Adv2'] - df['Raw_Adv2'].mean()) / df['Raw_Adv2'].std()   

    results = []
    w1, w2 = PREFERENCE
    
    for idx, row in df.iterrows():
        adv1 = row['Norm_Adv1']
        adv2 = row['Norm_Adv2']
        
        # --- 1. Baseline (Weighted Sum) ---
        baseline_signal = w1 * adv1 + w2 * adv2
        
        # --- 2. Lenient Mechanism (Using NORMALIZED values) ---
        # 你的宽容逻辑现在作用在统一的尺度上了，非常公平
        
        # Filter Calculation
        filter1 = 1 / (1 + np.exp( (w2 * adv2) / LENIENCY_TEMP ))
        filter2 = 1 / (1 + np.exp( (w1 * adv1) / LENIENCY_TEMP ))
        
        # Apply Leniency
        term1 = w1 * adv1
        if term1 < 0: term1 = term1 * (1 - filter1)
        
        term2 = w2 * adv2
        if term2 < 0: term2 = term2 * (1 - filter2)
        
        lenient_signal = term1 + term2
        
        # --- 3. Correction Metric ---
        correction = np.abs(lenient_signal) - np.abs(baseline_signal)
        
        results.append({
            "Norm_Adv_Head1": adv1,
            "Norm_Adv_Head2": adv2,
            "Leniency_Correction": correction
        })
    df = pd.DataFrame(results)
    # ================= 绘图核心 =================
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="whitegrid")
    
    # 绘制散点图
    # 颜色 (Hue) 代表你的方法相对于 Baseline 的"修正幅度"
    limit = 3.5
    df = df[df['Norm_Adv_Head1'].between(-limit, limit) & df['Norm_Adv_Head2'].between(-limit, limit)]  
    scatter = sns.scatterplot(
        data=df, 
        x="Norm_Adv_Head1", 
        y="Norm_Adv_Head2", 
        hue="Leniency_Correction",
        size="Leniency_Correction",
        palette="vlag", 
        sizes=(20, 200),
        alpha=0.8,
        # edgecolor="k"
    )
    
    # 绘制辅助线
    plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
    plt.axvline(0, color='gray', linestyle='--', alpha=0.5)
    
    # 绘制 Baseline 零和线 (y = -x * (w1/w2))
    # 假设 w1=w2=0.5，则 y = -x
    x_range = np.linspace(-limit, limit, 100)
    y_baseline = - x_range * (PREFERENCE[0] / PREFERENCE[1])
    plt.plot(x_range, y_baseline, color='black', linestyle=':', label='Baseline Zero-Sum Line', alpha=0.6)
    
    plt.title(f"Mechanism Analysis: Leniency vs. Gradient Cancellation\n(Temp={LENIENCY_TEMP})", fontsize=14)
    plt.xlabel(f"Advantage Head 1 ({REWARD_NAMES[0]})", fontsize=12)
    plt.ylabel(f"Advantage Head 2 ({REWARD_NAMES[1]})", fontsize=12)
    plt.legend(title="Signal Recovered")
    
    match = re.search(r'(\d+\.\d+)[_-](\d+\.\d+)', MODEL_PATH)
    if match:
        pref_1 = float(match.group(1))
    save_path = f"real_conflict_analysis_{pref_1}.png"
    plt.savefig(save_path, dpi=300)
    print(f"Analysis plot saved to {save_path}")

if __name__ == "__main__":
    import pandas as pd # Ensure pandas is imported
    main()