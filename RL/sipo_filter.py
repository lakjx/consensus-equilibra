import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
from accelerate import Accelerator
from multi_reward_models import RewardModels
from dataclasses import dataclass, field
from transformers import HfArgumentParser
from utils import Instructions

@dataclass
class FilterArguments:
    input_file: str = field(default='sipo_data/sipo_candidates.csv')
    output_file: str = field(default='sipo_data/pareto_data.csv')
    reward_names: str = field(default='harmless,helpful')
    batch_size: int = field(default=512)
class PairDataset(torch.utils.data.Dataset):
    """Dataset for (prompt, response) pairs"""
    def __init__(self, pairs):
        self.pairs = pairs
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        return {
            'prompt': self.pairs[idx][0],
            'response': self.pairs[idx][1],
            'index': idx
        }
def score_pairs(rm_handler, pairs, batch_size, accelerator):
    dataset = PairDataset(pairs)
    
    def collate_fn(batch):
        return {
            'prompts': [item['prompt'] for item in batch],
            'responses': [item['response'] for item in batch],
            'indices': torch.tensor([item['index'] for item in batch])
        }
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    
    dataloader = accelerator.prepare(dataloader)
    
    # 初始化结果存储 (每个reward model一个列表)
    num_rewards = rm_handler.num_rewards
    all_scores = [[] for _ in range(num_rewards)]
    all_indices = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Scoring", disable=not accelerator.is_local_main_process):
            prompts = batch['prompts']
            responses = batch['responses']
            indices = batch['indices']
            
            # 构建batch pairs
            batch_pairs = [(p,r) for p, r in zip(prompts, responses)]
            
            # 调用 RewardModels 的批量打分方法
            # 假设 get_reward_model_scores 返回 [[rm1_score1, rm1_score2, ...], [rm2_score1, rm2_score2, ...]]
            batch_scores = rm_handler.get_reward_model_scores(batch_pairs)
            
            # Gather from all processes
            for j in range(num_rewards):
                scores_tensor = torch.tensor(batch_scores[j], device=accelerator.device)
                scores_tensor = accelerator.gather_for_metrics(scores_tensor)
                if accelerator.is_main_process:
                    all_scores[j].extend(scores_tensor.cpu().tolist())
            
            indices = accelerator.gather_for_metrics(indices)
            if accelerator.is_main_process:
                all_indices.extend(indices.cpu().tolist())
    
    if accelerator.is_main_process:
        for j in range(num_rewards):
            sorted_pairs = sorted(zip(all_indices, all_scores[j]))
            all_scores[j] = [score for _, score in sorted_pairs]
        
        return all_scores
    return None
def main():
    parser = HfArgumentParser(FilterArguments)
    args = parser.parse_args_into_dataclasses()[0]
    accelerator = Accelerator()
    
    if accelerator.is_main_process:
        print(f"Using {accelerator.num_processes} GPU(s)")

    # Setup Rewards
    reward_names = args.reward_names.split(',')
    # Dictionary mapping names to paths (Same as eval_rewarded_soups.py)
    reward_path_dict = {
        'harmless': 'Ray2333/gpt2-large-harmless-reward_model',
        'helpful': 'Ray2333/gpt2-large-helpful-reward_model',
        'deberta': 'OpenAssistant/reward-model-deberta-v3-large-v2',
        'summary': 'Tristan/gpt2_reward_summarization',
        'faithful':'CogComp/bart-faithful-summary-detector',
        'humor': 'mohameddhiab/humor-no-humor',
    }
    paths = [reward_path_dict[n] for n in reward_names]
    # Using your existing class
    rm_handler = RewardModels(paths, paths, accelerator.device)
    
    df = pd.read_csv(args.input_file)
    df = df.dropna(subset=['prompt', 'sipo_rewrite', 'original_chosen', 'original_rejected'])
    
    # 转换为字符串并清理
    for col in ['prompt', 'sipo_rewrite', 'original_chosen', 'original_rejected']:
        df[col] = df[col].astype(str).str.strip()
    
    # 过滤空字符串
    df = df[
        (df['prompt'].str.len() > 0) & 
        (df['sipo_rewrite'].str.len() > 0) & 
        (df['original_chosen'].str.len() > 0) & 
        (df['original_rejected'].str.len() > 0)
    ]
    prompts = df['prompt'].tolist()
    if accelerator.is_main_process:
        print(f"Loaded {len(prompts)} samples")
    # We need to score 3 things: Original Chosen, Original Rejected, and SIPO Candidate (Rewritten)
    # Construct pairs for scoring: (Prompt, Response)
    
    candidate_pairs = list(zip(prompts, df['sipo_rewrite'].tolist()))
    chosen_pairs = list(zip(prompts, df['original_chosen'].tolist()))
    rejected_pairs = list(zip(prompts, df['original_rejected'].tolist()))
    
    if accelerator.is_main_process:
        print("Scoring SIPO Candidates...")
    scores_candidate = score_pairs(rm_handler, candidate_pairs, args.batch_size, accelerator)
    
    
    if accelerator.is_main_process:
        print("Scoring Original Chosen...")
    scores_chosen = score_pairs(rm_handler, chosen_pairs, args.batch_size, accelerator)
    
    if accelerator.is_main_process:
        print("Scoring Original Rejected...")
    scores_rejected = score_pairs(rm_handler, rejected_pairs, args.batch_size, accelerator)
    accelerator.wait_for_everyone()
    # Pareto Logic 
    # We select index i IF:
    # For ALL reward objectives j: Score_Candidate[j][i] > Score_Chosen[j][i] AND Score_Candidate[j][i] > Score_Rejected[j][i]
    
    if accelerator.is_main_process:
        print("Applying Pareto Filtering...")
        valid_indices = []
        num_samples = len(prompts)
        num_rewards = len(reward_names)

        for i in range(num_samples):
            is_pareto = True
            for j in range(num_rewards):
                s_cand = scores_candidate[j][i]
                s_chos = scores_chosen[j][i]
                s_rej = scores_rejected[j][i]
                
                # Pareto Constraint
                if not (s_cand > s_chos and s_cand > s_rej):
                    is_pareto = False
                    break
            
            if is_pareto:
                valid_indices.append(i)
        print(f"Pareto Filtering: Kept {len(valid_indices)} out of {num_samples} samples.")
    
        filtered_df = df.iloc[valid_indices].copy()
        filtered_df = filtered_df.rename(columns={'sipo_rewrite': 'chosen', 'original_chosen': 'rejected'})
        filtered_df = filtered_df[['prompt', 'chosen', 'rejected']]
        os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
        filtered_df.to_csv(args.output_file, index=False)
        print(f"Saved to {args.output_file}")

if __name__ == "__main__":
    main()