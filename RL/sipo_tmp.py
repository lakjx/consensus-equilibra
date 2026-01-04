import pandas as pd
import numpy as np

def mix_datasets(
    pareto_file='sipo_data/pareto_data.csv', 
    original_file='sipo_data/sipo_candidates.csv', 
    output_file='sipo_data/final_train_data.csv',
    mix_ratio=1.0  # 1.0 表示 1:1 混合，即取和 pareto_df 一样多的原始数据
):
    # 1. 读取 Pareto 最优数据 (已经 Filter 好的)
    print(f"Loading Pareto data from {pareto_file}...")
    pareto_df = pd.read_csv(pareto_file)
    pareto_count = len(pareto_df)
    print(f"Pareto samples: {pareto_count}")
    
    # 2. 读取原始全量数据
    print(f"Loading Original data from {original_file}...")
    original_df = pd.read_csv(original_file)
    
    # 清理并重命名原始数据列名，使其与 DPO 格式一致
    # 原始数据通常包含: prompt, original_chosen, original_rejected
    # 我们将其重命名为: prompt, chosen, rejected
    original_formatted = original_df[['prompt', 'original_chosen', 'original_rejected']].copy()
    original_formatted = original_formatted.rename(columns={
        'original_chosen': 'chosen', 
        'original_rejected': 'rejected'
    })
    
    # 3. 对原始数据进行采样 (防遗忘机制)
    # 计算需要采样的数量
    sample_size = int(pareto_count * mix_ratio)
    
    # 如果原始数据不够采（虽然不太可能），就取全部
    if sample_size > len(original_formatted):
        print(f"Warning: Original data size ({len(original_formatted)}) is smaller than requested sample size ({sample_size}). Using all.")
        sample_size = len(original_formatted)
        
    print(f"Sampling {sample_size} examples from original data to prevent forgetting...")
    
    # 随机采样，random_state 保证可复现
    original_sampled = original_formatted.sample(n=sample_size, random_state=42)
    
    # 4. 混合数据集
    print("Concatenating datasets...")
    # ignore_index=True 很重要，防止索引冲突
    final_df = pd.concat([pareto_df, original_sampled], ignore_index=True)
    
    # 5. 打乱数据 (Shuffle)
    # 训练前打乱是非常重要的，避免模型在一个 batch 里只看到某一类数据
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # 6. 保存
    print(f"Saving mixed dataset to {output_file}...")
    print(f"Final dataset size: {len(final_df)} (Pareto: {pareto_count} + Original: {sample_size})")
    final_df.to_csv(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    # 你可以根据需要修改路径
    mix_datasets()