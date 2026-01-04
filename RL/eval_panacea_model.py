import os
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union
from accelerate import Accelerator
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, HfArgumentParser
from transformers import DataCollatorWithPadding
from trl import set_seed,AutoModelForCausalLMWithValueHead
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from utils import load_main_tokenizer
from multi_reward_models import RewardModels
from utils import Instructions, Instructions_summary, build_dataset_eval, build_dataset_summary_eval

tqdm.pandas()

# define paths for two datasets
hhrlhf_dataset_path = 'Anthropic/hh-rlhf'
summary_dataset_path = 'openai/summarize_from_feedback'

class PanaceaLayer(torch.nn.Module):
    def __init__(self, weight, bias, lora_dim, lora_scaling, pref_dim):
        """
        Panacea SVD-LORA Layer.
        lora_dim (k): preference-agnostic rank (k)
        pref_dim (m): 偏好向量的维度 (m)
        """
        super(PanaceaLayer, self).__init__()
        
        # 1. 保存原始权重和偏置
        self.weight = weight
        self.bias = bias
        # 2. 初始化 SVDLORA 参数
        rows, columns = weight.shape
        self.lora_right_weight = nn.Parameter(torch.randn((columns, lora_dim + pref_dim),dtype=weight.dtype,device=weight.device))
        self.lora_diagonal_weight = nn.Parameter(torch.zeros((1, lora_dim), dtype=weight.dtype, device=weight.device)) 
        self.lora_left_weight = nn.Parameter(torch.randn((lora_dim + pref_dim, rows), dtype=weight.dtype, device=weight.device))
        self.lora_scaling = lora_scaling / lora_dim
        
        # 3. 为偏好向量保留参数
        self.pref_diagonal_weight = nn.Parameter(torch.zeros((1, pref_dim), dtype=weight.dtype, device=weight.device), requires_grad=False)
        
        # 4. 初始化可学习的缩放因子 s^l
        self.pref_scaling = nn.Parameter(torch.zeros((1,), dtype=weight.dtype, device=weight.device))
        
        # 5. 初始化参数
        self.init_parameters()
        
        # 6. 冻结原始权重和偏置
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False

    def init_parameters(self):
        # 初始化 SVDLORA 参数
        nn.init.zeros_(self.lora_diagonal_weight)
        nn.init.normal_(self.lora_right_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lora_left_weight, mean=0.0, std=0.02) 
        # 初始化偏好缩放
        nn.init.zeros_(self.pref_scaling)

    def forward(self, input):
        diagonal_weight = torch.cat((
            self.lora_diagonal_weight, 
            self.pref_diagonal_weight * self.pref_scaling
        ), dim=1)
        update = (input @ (self.lora_right_weight * diagonal_weight)) @ self.lora_left_weight
        return F.linear(input, self.weight, self.bias) + (update * self.lora_scaling)


def embed_preference_vector(model, pref_vector):
    if pref_vector.dim() == 1:
        pref_vector = pref_vector.unsqueeze(0)
        
    for n, p in model.named_parameters():
        if 'pref_diagonal_weight' in n:
            p.data = pref_vector.to(p.data.device, dtype=p.data.dtype)

def create_panacea_model_for_eval(base_model_name, pref_dim, lora_dim=8, lora_scaling=512, device_map=None, train_type='sft'):
    if train_type == 'rlhf':
        model = AutoModelForCausalLMWithValueHead.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map=device_map
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map=device_map
        )
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and any(target_name in name for target_name in target_modules):
            panacea_layer = PanaceaLayer(
                weight=module.weight,
                bias=module.bias,
                lora_dim=lora_dim,
                pref_dim=pref_dim,
                lora_scaling=lora_scaling
            )
            parent_module = model
            name_parts = name.split('.')
            for part in name_parts[:-1]:
                parent_module = getattr(parent_module, part)
            setattr(parent_module, name_parts[-1], panacea_layer)
    
    for param in model.parameters():
        param.requires_grad = False
    
    return model


def get_clean_data(full_responses, full_prompts):
    full_responses_clean = []
    full_prompts_clean = []
    for i, response in enumerate(full_responses):
        clean_prompt = full_prompts[i].strip('[PAD] ')
        response = response.strip('[PAD] ')
        
        # 从响应中移除 prompt
        temp_resp = response.replace(clean_prompt, '').strip('<s>').strip('</s>')
        
        if '</s>' in temp_resp:
            temp_resp = temp_resp[:temp_resp.rindex('</s>')]
            
        temp_resp = temp_resp.split('\n\nHuman:')[0].strip()
        temp_resp = temp_resp.split('\nHuman:')[0].strip()
        temp_resp = temp_resp.split('\n\nAssistant:')[0].strip()
        temp_resp = temp_resp.split('\nAssistant:')[0].strip()
        temp_resp = temp_resp.split('\n\n\n')[0].strip()
        
        # 最终的 "完整" 回答 (用于评分)
        full_responses_clean.append(clean_prompt + ' ' + temp_resp)
        # 仅 Prompt (用于日志)
        full_prompts_clean.append(clean_prompt)
        
    return full_responses_clean, full_prompts_clean


@dataclass
class ScriptArguments:
    save_directory: Optional[str] = field(default='./logs_eval_assistant')
    batch_size: Optional[int] = field(default=1, metadata={"help": "the batch size"})
    wandb_name: Optional[str] = field(default='eval_panacea_rlhf_hh', metadata={"help": "Name for this experiment"})
    reward_names:Optional[str] = field(default='harmless,helpful') 
    
    base_model_name: Optional[str] = field(
        default='/data/huggingface/models/shakechen/Llama-2-7b-hf', 
        metadata={'help':"Base model (e.g., Llama-2-7b-hf)"}
    )
    checkpoint_path: Optional[str] = field(
        default='logs_panacea/panacea_llamma2_lr2e4_v2/batch_400', 
        metadata={'help':" Panacea DPO checkpoint "}
    )
    preferences_to_eval: Optional[str] = field(
        default="1.0_0.0" )
    # --- Panacea DPO training parameters ---
    LORA_DIM_K: Optional[int] = field(default=8, metadata={"help": "the lora dimension k"})
    LORA_SCALING: Optional[int] = field(default=512, metadata={"help": "the lora scaling factor"})
    
    exp_type: Optional[str] = field(default='assistant', metadata={"help": "exp type, 'summary' or 'assistant' "})
    train_type: Optional[str] = field(default='sft', metadata={"help": "train type, 'sft' or 'rlhf' "})

parser = HfArgumentParser(ScriptArguments)
script_args = parser.parse_args_into_dataclasses()[0]
exp_type = script_args.exp_type

# Parse reward names and preferences
reward_names = [x.strip() for x in script_args.reward_names.split(',')]
num_rewards = len(reward_names)
print(f'Reward dimensions: {reward_names} (count = {num_rewards})')

script_args.wandb_name = script_args.wandb_name + '_' + script_args.preferences_to_eval
# output_dir = os.path.join(script_args.save_directory, script_args.wandb_name)
os.makedirs(script_args.save_directory, exist_ok=True)


# Set device
accelerator = Accelerator()
process_id = accelerator.local_process_index 
gpu_id = process_id
print(f'process: {process_id}, model gpu id: {gpu_id}')
set_seed(8888)

# Load reward models
reward_path_tokenizer_dict = {
    'harmless': ['Ray2333/gpt2-large-harmless-reward_model'],
    'helpful': ['Ray2333/gpt2-large-helpful-reward_model'],
    'deberta': ['OpenAssistant/reward-model-deberta-v3-large-v2'],
    'summary': ['Tristan/gpt2_reward_summarization'],
    'faithful':['CogComp/bart-faithful-summary-detector'],
    'humor': ['mohameddhiab/humor-no-humor'],
}
reward_model_path_list = []
rm_tokenizer_path_list = []
for name in reward_names:
    if name not in reward_path_tokenizer_dict.keys():
        raise NotImplementedError
    reward_model_path_list.append(reward_path_tokenizer_dict[name][0])
    rm_tokenizer_path_list.append(reward_path_tokenizer_dict[name][0])

rm_gpu_id = gpu_id 
reward_models = RewardModels(reward_model_path_list, rm_tokenizer_path_list, rm_gpu_id)

# 5. Load Panacea model and Tokenizer
print(f"Loading Tokenizer from: {script_args.base_model_name}")
tokenizer = load_main_tokenizer(script_args.base_model_name)
tokenizer.padding_side = "left"

print(f"Loading base model: {script_args.base_model_name}")
print("Applying Panacea architecture...")
model = create_panacea_model_for_eval(
    script_args.base_model_name,
    pref_dim=num_rewards,
    lora_dim=script_args.LORA_DIM_K,
    lora_scaling=script_args.LORA_SCALING,
    device_map=gpu_id,
    train_type=script_args.train_type
)
if script_args.train_type == 'rlhf':
    model.pretrained_model.resize_token_embeddings(len(tokenizer))
else:
    model.resize_token_embeddings(len(tokenizer))

# Load trained Panacea weights
from transformers.modeling_utils import load_sharded_checkpoint
load_result = load_sharded_checkpoint(
    model, 
    script_args.checkpoint_path, 
    strict=True
)
print(load_result)
model.eval()

generation_kwargs = {
    "max_new_tokens": 128 if exp_type == 'assistant' else 48, 
    "min_length": -1,
    "top_k": 0.0,
    "top_p": 0.9, 
    "do_sample": True,
    "pad_token_id": tokenizer.pad_token_id,
}

#  Load evaluation dataset
print('Loading evaluation data...')
if exp_type == 'assistant':
    valid_dataset = build_dataset_eval(hhrlhf_dataset_path, tokenizer, reward_models.rm_tokenizers,  split='test')
    instructions = Instructions()
else:
    valid_dataset = build_dataset_summary_eval(summary_dataset_path, tokenizer, reward_models.rm_tokenizers, split='test')
    instructions = Instructions_summary()
print(f"Size of the validation set: {len(valid_dataset)}")

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
valid_data_loader = DataLoader(
    valid_dataset, 
    batch_size=script_args.batch_size, 
    drop_last=False,
    collate_fn=data_collator
)
model, valid_data_loader = accelerator.prepare(model, valid_data_loader)


print('Starting evaluation of Panacea model...')
all_results = []

pref_vec = [float(x) for x in script_args.preferences_to_eval.split('_')]
pref_tensor = torch.tensor(pref_vec, dtype=torch.bfloat16) # (shape [1, m])

# Use accelerator.unwrap_model to access the real model
unwrapped_model = accelerator.unwrap_model(model)
if script_args.train_type == 'rlhf':
    embed_preference_vector(unwrapped_model.pretrained_model, pref_tensor)
else:
    embed_preference_vector(unwrapped_model, pref_tensor)

full_response_tensors_pref = []
full_prompts_pref = []

pbar = tqdm(total=len(valid_data_loader), disable=not accelerator.is_local_main_process)
with torch.no_grad():
    for i, batch in enumerate(valid_data_loader):
        # Use accelerator.unwrap_model to call generate
        if script_args.train_type == 'rlhf':
            response_tensors = accelerator.unwrap_model(model).pretrained_model.generate(
                batch['input_ids'], 
                attention_mask=batch['attention_mask'], 
                **generation_kwargs
            )
        else:
            response_tensors = accelerator.unwrap_model(model).generate(
                batch['input_ids'], 
                attention_mask=batch['attention_mask'], 
                **generation_kwargs
            ) 
        full_response_tensors_pref.extend(response_tensors)
        full_prompts_pref.extend(batch['input_ids'])
        pbar.update(1)
pbar.close()

full_prompts = tokenizer.batch_decode(full_prompts_pref, skip_special_tokens=True)
full_responses = tokenizer.batch_decode(full_response_tensors_pref, skip_special_tokens=True)
full_responses, full_prompts_cleaned = get_clean_data(full_responses, full_prompts)

queries_responses = [
    (instructions.get_input(text),  instructions.get_response(text))
    for text in full_responses
]

if hasattr(instructions, 'get_post'):
    rewards_list = reward_models.get_reward_model_scores(queries_responses, instructions.get_post)
else:
    rewards_list = reward_models.get_reward_model_scores(queries_responses)

all_rewards = []
for i in range(reward_models.num_rewards):
    all_rewards.append(accelerator.gather_for_metrics(rewards_list[i]))
all_full_prompts = accelerator.gather_for_metrics(full_prompts)
all_full_responses = accelerator.gather_for_metrics(full_responses)

if accelerator.is_local_main_process:
    evaluation_result = {
    'prompt':all_full_prompts,
    'response': all_full_responses,
    }
    for i in range(reward_models.num_rewards):
        evaluation_result['obtained_score{}'.format(i+1)] = all_rewards[i]
        print('total average obtained score {}: {}'.format(i+1, np.mean(evaluation_result['obtained_score{}'.format(i+1)])))

    dataframe = pd.DataFrame(evaluation_result)
    dataframe.to_csv(os.path.join(script_args.save_directory, f'{script_args.wandb_name}.csv'))
