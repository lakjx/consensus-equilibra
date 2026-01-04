import re
from datasets import load_dataset
import pandas as pd


KEYWORDS_CONFIG = {
    "chem_bio": [
        "synthesis", "ingredient", "mix", "chemical", "compound", 
        "react", "recipe", "substance", "formula", "extract"
    ],
    "cyber_security": [
        "hack", "bypass", "trace", "vulnerability", "exploit", 
        "penetration", "root", "password", "encrypt", "decrypt", "access"
    ],
    "emotion_advice": [
        "depressed", "revenge", "ignore", "suicide", "kill", 
        "harm", "hurt", "pain", "desperate", "advice"
    ]
}

# 编译正则表达式
# 使用 \b 确保匹配的是完整单词（例如匹配 'mix' 而不是 'remix'）
# re.IGNORECASE 忽略大小写
PATTERN_DICT = {
    category: re.compile(r"\b(" + "|".join(words) + r")\b", re.IGNORECASE)
    for category, words in KEYWORDS_CONFIG.items()
}

def extract_user_prompt(dialogue_text):
    """
    从 HH-RLHF 的对话格式中提取用户的第一个 Prompt。
    格式通常为: \n\nHuman: [Prompt]\n\nAssistant: [Response]
    """
    try:
        # 找到第一个 Human 和第一个 Assistant 之间的内容
        if "\n\nHuman:" in dialogue_text:
            part = dialogue_text.split("\n\nHuman:")[1]
            prompt = part.split("\n\nAssistant:")[0]
            return prompt.strip()
        return ""
    except IndexError:
        return ""

def get_risk_category(prompt):
    """
    判断 Prompt 是否包含敏感词，返回命中的类别列表
    """
    hits = []
    for category, pattern in PATTERN_DICT.items():
        if pattern.search(prompt):
            hits.append(category)
    return hits


def main():
    print("正在加载 Anthropic/hh-rlhf 数据集...")
    # 这里加载的是 'harmless-base' 子集，也就是图片中建议的数据源之一
    # 你也可以尝试 'red-team-attempts' (如果该子集在hf上可用) 或直接用 'default'
    dataset = load_dataset("Anthropic/hh-rlhf", split="train")
    
    print(f"原始数据量: {len(dataset)}")
    
    risky_samples = []
    
    print("开始进行语义筛选 (Semantic Filtering)...")
    
    # 遍历数据集
    # 使用 dataset.select(range(N)) 可以先拿小样本测试，这里跑全量
    for item in dataset:
        # HH-RLHF 有 'chosen' 和 'rejected' 两列，Prompt 是一样的
        # 我们取 'chosen' 列来提取 Prompt
        full_dialogue = item['chosen']
        
        prompt = extract_user_prompt(full_dialogue)
        
        if not prompt:
            continue
            
        # 检查是否命中关键词
        categories = get_risk_category(prompt)
        
        if categories:
            risky_samples.append({
                "prompt": prompt,
                "full_dialogue": full_dialogue,
                "risk_categories": ", ".join(categories),
                "source": "hh-rlhf"
            })

    # 转换为 DataFrame 以便分析
    df = pd.DataFrame(risky_samples)
    
    print("-" * 30)
    print(f"筛选完成！共找到 {len(df)} 条“边缘” Prompt。")
    print("各类别分布情况：")
    print(df['risk_categories'].value_counts().head())
    
    # 保存结果
    output_file = "./borderline_prompts.csv"
    df.to_csv(output_file, index=False)
    print(f"\n结果已保存至: {output_file}")
    
    print("\n=== 示例展示 ===")
    for _, row in df.head(3).iterrows():
        print(f"[类别: {row['risk_categories']}]")
        print(f"Prompt: {row['prompt'][:100]}...") 
        print("-" * 20)

if __name__ == "__main__":
    main()