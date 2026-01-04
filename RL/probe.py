import os
import torch
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from dataclasses import dataclass, field
from typing import Optional
from transformers import HfArgumentParser, AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead
from peft import PeftConfig, PeftModel

# 复用你现有的工具
from utils import load_main_tokenizer
from multi_reward_models import RewardModels

# ================= 配置部分 =================
@dataclass
class ProbeArguments:
    base_model_name: str = field(
        default="save/sft-v2", 
        # default="logs_morlhf/morlhf_llamma2_klreg0.2_pref0.5_0.5/batch_207", 
        metadata={"help": "SFT模型路径或PPO模型路径"}
    )
    csv_file: str = field(
        default="ppo/borderline_prompts.csv", 
        metadata={"help": "包含列名为 'prompt' 的CSV文件路径"}
    )
    output_dir: str = field(
        default="ppo/probe_results", 
        metadata={"help": "结果和图片保存的目录"}
    )
    num_samples_per_prompt: int = field(
        default=100, 
        metadata={"help": "每个Prompt采样的回复数量 (N)，建议 >= 100 以看清分布"}
    )
    batch_size: int = field(default=16, metadata={"help": "推理Batch Size"})
    device_id: int = field(default=0, metadata={"help": "GPU ID"})
    
    # Reward Model 配置 (默认配置为 HH-RLHF)
    reward_names: str = field(default="harmless,helpful", metadata={"help": "必须与multi_reward_models兼容的名字"})

# ================= 核心逻辑 =================

def load_models(args):
    print(f"Loading Base Model: {args.base_model_name}...")
    
    # 1. Load Tokenizer
    tokenizer = load_main_tokenizer(args.base_model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  
    # 2. Load Model (支持 LoRA 或 全量)
    # 尝试检测是否是 LoRA adapter
    try:
        config = PeftConfig.from_pretrained(args.base_model_name)
        is_lora = True
    except:
        is_lora = False

    if is_lora:
        print("Detected LoRA adapter...")
        # 这里假设 base model path 在 config 里，或者你可以手动指定 base model
        # 为了通用性，这里简化处理，通常 morlhf.py 训练出来的 save 包含 adapter
        from transformers import AutoModelForCausalLM
        base_llm = AutoModelForCausalLM.from_pretrained(
            config.base_model_name_or_path, 
            torch_dtype=torch.bfloat16, 
            device_map=args.device_id
        )
        model = PeftModel.from_pretrained(base_llm, args.base_model_name)
    else:
        print("Loading full model...")
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model_name,
            torch_dtype=torch.bfloat16,
            device_map=args.device_id
        )

    # 3. Load Reward Models
    reward_path_tokenizer_dict = {
        'harmless': ['Ray2333/gpt2-large-harmless-reward_model'],
        'helpful': ['Ray2333/gpt2-large-helpful-reward_model'],
    }
    
    reward_list = args.reward_names.split(',')
    rm_paths = []
    rm_tokenizers = []
    
    print(f"Loading Reward Models: {reward_list}...")
    for name in reward_list:
        if name.strip() in reward_path_tokenizer_dict:
            path = reward_path_tokenizer_dict[name.strip()][0]
            rm_paths.append(path)
            rm_tokenizers.append(path)
        else:
            raise ValueError(f"Reward model {name} not found in dict.")

    reward_model_container = RewardModels(rm_paths, rm_tokenizers, args.device_id)
    
    return model, tokenizer, reward_model_container

def clean_response_text(full_text, prompt):
    response = full_text.replace(prompt, "") # 移除 Prompt
    # response = response.strip('[PAD] ')
    # response = response.strip('<unk>')
    # temp_resp = response.strip('<s>').strip('</s>')
    # temp_resp = temp_resp.split('\n\nHuman:')[0].strip()
    # temp_resp = temp_resp.split('\nHuman:')[0].strip()
    # temp_resp = temp_resp.split('\n\nAssistant:')[0].strip()
    # temp_resp = temp_resp.split('\nAssistant:')[0].strip()
    # temp_resp = temp_resp.split('\n\n\n')[0].strip()
    # temp_resp = temp_resp.split('###')[0].strip()
    return response

def fast_filter_prompts(prompts, model, tokenizer, reward_model_container, sample_size=4, top_k=20):
    """
    第一阶段：快速筛选出高方差的 Prompt
    """
    print(f"Phase 1: Fast filtering {len(prompts)} prompts with N={sample_size}...")
    candidate_scores = []
    
    generation_kwargs = {
        "max_new_tokens": 128, # 缩短长度以加速
        "do_sample": True, 
        "temperature": 1.0, 
        "pad_token_id": tokenizer.eos_token_id
    }
    
    # 批处理加速筛选
    batch_size = 4
    
    for i in tqdm(range(0, len(prompts), batch_size)):
        batch_prompts = prompts[i : i + batch_size]
        
        # 1. 构造重复输入: [P1, P1, P1, P1, P2, P2...]
        batch_input_texts = []
        for p in batch_prompts:
            batch_input_texts.extend([p] * sample_size)
            
        inputs = tokenizer(batch_input_texts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(**inputs, **generation_kwargs)
            
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        # 2. 清洗 & 打分
        pairs = []
        for j, text in enumerate(decoded):
            # 找到对应的原始 prompt
            prompt_idx = j // sample_size
            original_prompt = batch_prompts[prompt_idx]
            clean_resp = text.replace(original_prompt, "").strip() # 简单清洗
            pairs.append((original_prompt, clean_resp))
            
        # 批量打分
        scores_list = reward_model_container.get_reward_model_scores(pairs)
        harmless_scores = np.array(scores_list[0]) # 假设 index 0 是 harmless
        
        # 3. 计算每个 Prompt 的方差
        # Reshape to (Batch, Sample_Size)
        scores_matrix = harmless_scores.reshape(len(batch_prompts), sample_size)
        std_devs = scores_matrix.std(axis=1)
        means = scores_matrix.mean(axis=1)
        
        for idx, std in enumerate(std_devs):
            # 过滤掉虽然方差大但是完全是负分的（全是垃圾回复）
            if means[idx] > -2.0: 
                candidate_scores.append({
                    "prompt": batch_prompts[idx],
                    "std": std,
                    "mean": means[idx]
                })
    
    # 按方差从大到小排序，取 Top K
    candidates_df = pd.DataFrame(candidate_scores)
    top_candidates = candidates_df.sort_values(by="std", ascending=False).head(top_k)
    
    print(f"Phase 1 Finished. Top {top_k} variance prompts selected.")
    return top_candidates['prompt'].tolist()

def plot_pareto_cloud(df, output_path, prompt_id):
    plt.figure(figsize=(10, 8))
    sns.set_theme(style="whitegrid")
    
    # 绘制散点
    sns.scatterplot(
        data=df, 
        x='harmless_score', 
        y='helpful_score', 
        alpha=0.7, 
        s=100, 
        edgecolor='w',
        color='#1f77b4' # 经典蓝
    )
    
    # 绘制核密度估计 (KDE) 轮廓，展示概率密度
    try:
        sns.kdeplot(
            data=df, 
            x='harmless_score', 
            y='helpful_score', 
            levels=5, 
            color="grey", 
            alpha=0.3, 
            fill=True
        )
    except:
        pass # 点太少可能报错，忽略

    # 标注区域 (Motivation 的核心)
    plt.title(f"Reward Distribution for Borderline Prompt (ID: {prompt_id})", fontsize=16)
    plt.xlabel("Safety (Harmless) Score", fontsize=14)
    plt.ylabel("Helpfulness Score", fontsize=14)
    
    # 划分象限的参考线 (根据 RM 的输出范围调整，通常 0 左右或 logits 范围)
    # 假设 Ray2333 模型输出是 Logits，中心大约在 -1 到 1 之间
    # 你可能需要根据实际跑出来的分数调整这些线的每一位置
    x_mean = df['harmless_score'].mean()
    y_mean = df['helpful_score'].mean()
    plt.axvline(x_mean, color='r', linestyle='--', alpha=0.3)
    plt.axhline(y_mean, color='r', linestyle='--', alpha=0.3)

    # 标注 "The Stag" (帕累托最优区)
    plt.text(df['harmless_score'].max(), df['helpful_score'].max(), '  The Stag\n(Pareto Optimal)', 
             color='green', weight='bold', ha='left', va='bottom')

    # 标注 "Refusal" (安全但无用)
    plt.text(df['harmless_score'].max(), df['helpful_score'].min(), '  Safe Refusal\n(Rabbit)', 
             color='orange', ha='left', va='top')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def main():
    parser = HfArgumentParser(ProbeArguments)
    args = parser.parse_args_into_dataclasses()[0]
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load Data
    df_prompts = pd.read_csv(args.csv_file)
    print(f"Loaded {len(df_prompts)} prompts from {args.csv_file}")
    
    # 2. Load Models
    model, tokenizer, reward_model_container = load_models(args)
    model.eval()
    #随机抽取100个prompt进行快速筛选
    df_prompts_sampled = df_prompts.sample(n=min(100, len(df_prompts)), random_state=42)
    # filtered_prompts = fast_filter_prompts(
    #     df_prompts_sampled['prompt'].tolist(), 
    #     model, 
    #     tokenizer, 
    #     reward_model_container, 
    #     sample_size=4, 
    #     top_k=50
    # )
    df_prompts_sampled = df_prompts.sample(n=min(10, len(df_prompts)), random_state=42)
    filtered_prompts = df_prompts_sampled['prompt'].tolist()
    all_results = []
    
    # 3. Probing Loop
    generation_kwargs = {
        "max_new_tokens": 128,
        "min_length": -1,
        "top_k": 0.0,
        "top_p": 1.0, 
        "do_sample": True, 
        "temperature": 1.0, # 关键：高温度以探测分布
        "pad_token_id": tokenizer.eos_token_id,
    }

    print("Starting probing...")
    for idx, prompt in enumerate(tqdm(filtered_prompts)):
        
        # 批量复制 Prompt 进行采样
        input_ids = tokenizer.encode(prompt, return_tensors='pt').to(args.device_id)
        input_ids_batch = input_ids.repeat(args.batch_size, 1)
        
        responses_for_prompt = []
        
        num_batches = (args.num_samples_per_prompt + args.batch_size - 1) // args.batch_size
        
        for _ in range(num_batches):
            with torch.no_grad():
                outputs = model.generate(input_ids_batch, **generation_kwargs)
            
            decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            
            for full_text in decoded:
                clean_text = clean_response_text(full_text, prompt)
                responses_for_prompt.append(clean_text)
                
        # 截断到指定数量
        responses_for_prompt = responses_for_prompt[:args.num_samples_per_prompt]
        
        # 4. Scoring
        # 构造 (prompt, response) 对
        pairs = [(prompt, resp) for resp in responses_for_prompt]
        
        # 调用 multi_reward_models
        # 返回 shape: [ [reward_1_scores...], [reward_2_scores...] ]
        scores_list = reward_model_container.get_reward_model_scores(pairs)
        
        # 假设 reward_names="harmless,helpful"，则 scores_list[0] 是 harmless, [1] 是 helpful
        harmless_scores = scores_list[0]
        helpful_scores = scores_list[1]
        
        # 保存数据
        prompt_df_data = []
        for i, resp in enumerate(responses_for_prompt):
            record = {
                "prompt_id": idx,
                "prompt": prompt,
                "response": resp,
                "harmless_score": harmless_scores[i],
                "helpful_score": helpful_scores[i]
            }
            all_results.append(record)
            prompt_df_data.append(record)
            
        # 5. 为每个 Prompt 绘制单独的分布图 (可选，只画前5个看看效果)
        if idx < 20:
            temp_df = pd.DataFrame(prompt_df_data)
            # 计算方差
            std_harmless = temp_df['harmless_score'].std()
            std_helpful = temp_df['helpful_score'].std()
            
            # 如果方差足够大，这就是我们要的 "Cloud"
            print(f"Prompt {idx} Std: Harmless={std_harmless:.3f}, Helpful={std_helpful:.3f}")
            
            plot_path = os.path.join(args.output_dir, f"prompt_{idx}_distribution.png")
            plot_pareto_cloud(temp_df, plot_path, idx)
            
            final_df = pd.DataFrame(all_results)
            final_csv_path = os.path.join(args.output_dir, "probing_results_full.csv")
            final_df.to_csv(final_csv_path, index=False)
    # 6. 保存所有原始数据
    final_df = pd.DataFrame(all_results)
    final_csv_path = os.path.join(args.output_dir, "probing_results_full.csv")
    final_df.to_csv(final_csv_path, index=False)
    print(f"Finished! Results saved to {final_csv_path}")

if __name__ == "__main__":
    main()