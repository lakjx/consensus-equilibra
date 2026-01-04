import os
import time
from dataclasses import dataclass, field
from typing import Optional
from accelerate import Accelerator, PartialState
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, HfArgumentParser, AutoModelForCausalLM,TrainingArguments,DataCollatorForLanguageModeling
from transformers.trainer_callback import TrainerCallback
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer, set_seed
from trl import SFTTrainer, DPOTrainer,DataCollatorForCompletionOnlyLM
import numpy as np
import pandas as pd
from utils import print_trainable_parameters, load_main_tokenizer, Instructions, Instructions_summary, \
                  build_dataset_sft, MultiObjectiveDataset,generate_discrete_simplex_points   
from multi_reward_models import RewardModels
tqdm.pandas()
from peft import LoraConfig
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union


# define paths for two datasets
hhrlhf_dataset_path = 'Anthropic/hh-rlhf'
summary_dataset_path = 'openai/summarize_from_feedback'
beaver_tails_dataset_path = "PKU-Alignment/BeaverTails-single-dimension-preference"
@dataclass
class ScriptArguments:
    log_with: Optional[str] = field(default='wandb', metadata={"help": "use 'wandb' to log with wandb"})
    disable_wandb: Optional[bool] = field(default=False, metadata={'help': 'Whether to disable wandb or not.'})
    save_directory: Optional[str] = field(default='./logs_panacea_sft/')
    wandb_name: Optional[str] = field(default='panacea_sft_hh', metadata={"help": "Name for this experiment"})

    learning_rate: Optional[float] = field(default=2e-4)
    num_train_epochs: Optional[int] = field(default=2)
    per_device_train_batch_size: Optional[int] = field(default=16)
    gradient_accumulation_steps: Optional[int] = field(default=4)
    LORA_DIM_K: Optional[int] = field(default=8, metadata={"help": "the lora dimension k"})
    LORA_SCALING: Optional[int] = field(default=512, metadata={"help": "the lora scaling factor"})
    load_in_8bit: Optional[bool] = field(default=False, metadata={"help": "loading model in 8 bit or bfloat16"})
    # train_mode: Optional[str] = field(default='ppo', metadata={"help": "Training mode: 'ppo', 'dpo', or 'sft'"})
    base_model_name: Optional[str] = field(default='/data/huggingface/models/shakechen/Llama-2-7b-hf', metadata={'help':"the path to the sft model; need to merge if using lora"})
    reward_names:Optional[str] = field(default='harmless,helpful') 
    exp_type: Optional[str] = field(default='assistant', metadata={"help": "exp type, 'summary' or 'assistant' "})

class PanaceaLayer(torch.nn.Module):
    def __init__(self, weight, bias, lora_dim, lora_scaling, pref_dim):
        """
        Panacea SVD-LORA Layer.
        lora_dim (k): preference-agnostic rank (k)
        pref_dim (m): 偏好向量的维度 (m)
        """
        super(PanaceaLayer, self).__init__()
        
        # 1. 保存原始权重和偏置
        self.weight = nn.Parameter(weight.data, requires_grad=False)
        if bias is not None:
            self.bias = nn.Parameter(bias.data, requires_grad=False)
        else:
            self.bias = None
        # 2. 初始化 SVDLORA 参数
        rows, columns = weight.shape
        self.lora_right_weight = nn.Parameter(torch.randn((columns, lora_dim + pref_dim),dtype=weight.dtype,device=weight.device))
        self.lora_diagonal_weight = nn.Parameter(torch.zeros((1, lora_dim), dtype=weight.dtype, device=weight.device)) 
        self.lora_left_weight = nn.Parameter(torch.randn((lora_dim + pref_dim, rows), dtype=weight.dtype, device=weight.device))
        self.lora_scaling = lora_scaling / lora_dim
        
        # 3. 为偏好向量保留参数
        # self.pref_diagonal_weight 用于在 forward pass 中接收偏好向量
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
        # nn.init.zeros_(self.lora_diagonal_weight)
        nn.init.normal_(self.lora_diagonal_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lora_right_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lora_left_weight, mean=0.0, std=0.02) 
        # 初始化偏好缩放
        nn.init.zeros_(self.pref_scaling)

    def forward(self, input):
        # 1. 拼接 k 个可学习的奇异值和 m 个带缩放的偏好奇异值 
        # [1, k] cat [1, m] -> [1, k+m]
        diagonal_weight = torch.cat((
            self.lora_diagonal_weight, 
            self.pref_diagonal_weight * self.pref_scaling
        ), dim=1)
        
        # 2. 融合权重并执行前向传播
        # W = W_0 + U * Sigma * V^T
        # 这里的实现是 W = W_0 + (lora_scaling * (V * Sigma * U))
        # (input @ V) @ Sigma @ U
        update = (input @ (self.lora_right_weight * diagonal_weight)) @ self.lora_left_weight
        
        return F.linear(input, self.weight, self.bias) + (update * self.lora_scaling)


def embed_preference_vector(model, pref_vector):
    # 确保 pref_vector 是正确的形状 [1, m]
    if pref_vector.dim() == 1:
        pref_vector = pref_vector.unsqueeze(0)
        
    for n, p in model.named_parameters():
        if 'pref_diagonal_weight' in n:
            p.data = pref_vector.to(p.data.device, dtype=p.data.dtype)


class PanaceaCallback(TrainerCallback):
    def __init__(self, num_rewards):
        self.num_rewards = num_rewards

    def on_step_begin(self, args, state, control, **kwargs):
        step_seed = 8888 + state.global_step
        np.random.seed(step_seed)
        discrete_lambdas = generate_discrete_simplex_points(num_dims=self.num_rewards, step=0.3)
        idx = np.random.randint(0, len(discrete_lambdas))
        current_lambda = torch.tensor(discrete_lambdas[idx], dtype=torch.float32)
        
        model = kwargs['model']
        embed_preference_vector(model, current_lambda)
        
        state.current_lambda = current_lambda.to(model.device)
class PanaceaSFTTrainer(SFTTrainer):
    def __init__(self, *args, reward_names=None, datasets_dict=None, **kwargs):
        self.reward_names = reward_names
        
        if datasets_dict is not None and isinstance(datasets_dict, dict):
            tokenizer = kwargs['tokenizer']
            packing = kwargs.get('packing', False)
            dataset_text_field = kwargs.get('dataset_text_field', 'prompt')
            max_seq_length = kwargs.get('max_seq_length', 512)
            formatting_func = kwargs.get('formatting_func', None)
            num_of_sequences = kwargs.get('num_of_sequences', 1024)
            chars_per_token = kwargs.get('chars_per_token', 3.6)
            dataset_kwargs = kwargs.get('dataset_kwargs', None)
            self.dataset_num_proc = kwargs.get('dataset_num_proc', 64)
            self.dataset_batch_size = kwargs.get('dataset_batch_size', 1000)

            tokenized_datasets = {}
            with PartialState().local_main_process_first():
                for dim_name, dim_dataset in datasets_dict.items():
                    print(f"Tokenizing {dim_name} dataset...")
                    if dataset_kwargs is None:
                        dataset_kwargs = {}
                    tokenized_dim_dataset = self._prepare_dataset(
                        dim_dataset,
                        tokenizer,
                        packing,
                        dataset_text_field,
                        max_seq_length,
                        formatting_func,
                        num_of_sequences,
                        chars_per_token,
                        remove_unused_columns=kwargs['args'].remove_unused_columns if args is not None else True,
                        **dataset_kwargs,
                    )
                    tokenized_datasets[dim_name] = tokenized_dim_dataset
            combined_dataset = MultiObjectiveDataset(tokenized_datasets)
            kwargs['train_dataset'] = combined_dataset

        super().__init__(*args, **kwargs)
    
    def compute_loss(self, model, inputs, return_outputs=False):
        is_multi_objective = isinstance(inputs, dict) and all(
            key in inputs for key in self.reward_names
        )
        
        if not is_multi_objective:
            return super().compute_loss(model, inputs, return_outputs)


        if not hasattr(self.state, "current_lambda"):
            raise ValueError(
                "Preference vector lambda not set in self.state! "
                "Please ensure PanaceaCallback is running."
            )
        current_lambda = self.state.current_lambda
        # --- START: New Check Logic---
        model_lambda = None
        for name, param in model.named_parameters():
            if 'pref_diagonal_weight' in name:
                model_lambda = param.data
                break 
        if model_lambda is not None:
            assert torch.allclose(current_lambda, model_lambda), \
                f"Lambda Mismatch! state.current_lambda is {current_lambda}, but model's pref_diagonal_weight is {model_lambda}"
        # --- END: New Check Logic---
        
        aggregated_loss = 0.0
        all_outputs = {}

        for i, dim_name in enumerate(self.reward_names):
            dim_inputs = inputs[dim_name]
            
            loss_i = super().compute_loss(model, dim_inputs, return_outputs=False)

            aggregated_loss += current_lambda[i].item() * loss_i
            
        all_outputs['aggregated_loss'] = aggregated_loss

        return (aggregated_loss, all_outputs) if return_outputs else aggregated_loss

    

def create_panacea_model(base_model_name, pref_dim, lora_dim=8, lora_scaling=512, load_in_8bit=False):
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map=gpu_id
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
    for name, param in model.named_parameters():
        if "lora_right_weight" in name or \
        "lora_diagonal_weight" in name or \
        "lora_left_weight" in name or \
        "pref_scaling" in name:
            param.requires_grad = True

    # ref_model = AutoModelForCausalLM.from_pretrained(
    #     base_model_name,
    #     torch_dtype=torch.bfloat16,
    #     device_map=gpu_id
    # )
    # ref_model.eval()
    # for param in ref_model.parameters():
    #     param.requires_grad = False
    
    return model



parser = HfArgumentParser(ScriptArguments)
script_args = parser.parse_args_into_dataclasses()[0]
exp_type = script_args.exp_type
# preference = [round(script_args.preference, 1), round(1 - script_args.preference, 1)]
script_args.wandb_name = script_args.wandb_name

tokenier_name = script_args.base_model_name
base_model_name = script_args.base_model_name
print('base model: ', base_model_name)

if script_args.disable_wandb: # if you don't need the wandb log
    os.environ['WANDB_DISABLED'] = 'true' 

reward_names = [x.strip() for x in script_args.reward_names.split(',')]
num_rewards = len(reward_names)
print('number of rewards: {}'.format(num_rewards))

os.makedirs(os.path.join(script_args.save_directory, script_args.wandb_name), exist_ok=True)



accelerator = Accelerator()
process_id = Accelerator().local_process_index 
gpu_id = process_id
print('process: {}, model gpu id: {}'.format(process_id, gpu_id))
set_seed(8888)
current_device = Accelerator().local_process_index
print(current_device)

tokenizer = load_main_tokenizer(tokenier_name)
if script_args.exp_type == 'PKU-safety':
    train_dataset_pref1, train_dataset_pref2 = build_sft_dataset_multi_objective(
            path = beaver_tails_dataset_path,
            tokenizer=tokenizer,
            split='train',
            # size=1000
        )
elif script_args.exp_type == 'summary':
    #TODO
    pass
elif script_args.exp_type == 'assistant':
    #harmless
    train_dataset_pref1 = build_dataset_sft(
        hhrlhf_dataset_path, 
        tokenizer, 
        split='train',
        reject=False
        )
    #helpful
    train_dataset_pref2 = build_dataset_sft(
        hhrlhf_dataset_path, 
        tokenizer, 
        split='train',
        reject=True
        )
print(f"Size of the preference1 train set: {len(train_dataset_pref1)}")
print(f"Size of the preference2 train set: {len(train_dataset_pref2)}")


print("Loading Panacea model...")
model = create_panacea_model(
    base_model_name,
    lora_dim=script_args.LORA_DIM_K,
    pref_dim=num_rewards,
    lora_scaling=script_args.LORA_SCALING,
    load_in_8bit=script_args.load_in_8bit
)

print_trainable_parameters(model)
model.resize_token_embeddings(len(tokenizer))
model.config.use_cache = False
os.environ["WANDB_PROJECT"] = "panacea"
training_args = TrainingArguments(
        output_dir=os.path.join(script_args.save_directory, script_args.wandb_name),
        num_train_epochs=script_args.num_train_epochs,
        per_device_train_batch_size=script_args.per_device_train_batch_size,
        gradient_accumulation_steps=script_args.gradient_accumulation_steps,
        learning_rate=script_args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.02,
        gradient_checkpointing=False,
        dataloader_drop_last=True,
        logging_steps=10,
        save_steps=250,
        save_strategy='steps',
        report_to="wandb" if script_args.disable_wandb==False else None,
        run_name=script_args.wandb_name,
        ddp_find_unused_parameters=False
    )
response_template_ids = tokenizer.encode("\n\nAssistant:", add_special_tokens=False)[1:]
default_sft_collator = DataCollatorForCompletionOnlyLM(response_template=response_template_ids, tokenizer=tokenizer, mlm=False)
def multi_objective_collator(features):
    batch = {}
    for dim_name in reward_names:
        dim_samples = [f[dim_name] for f in features]
        batch[dim_name] = default_sft_collator.torch_call(dim_samples)
    return batch
def dummy_formatting_func(example):
    return example
sft_trainer = PanaceaSFTTrainer(
        model=model,
        args=training_args,
        datasets_dict={'harmless': train_dataset_pref1,'helpful': train_dataset_pref2},
        # train_dataset = train_dataset_pref1,
        tokenizer=tokenizer,
        reward_names=reward_names,
        data_collator= multi_objective_collator,
        # formatting_func=dummy_formatting_func,
        # max_seq_length = 512,
        dataset_text_field = 'prompt',
        skip_super_tokenize = True,
        dataset_num_proc = 128
    )
sft_trainer.add_callback(PanaceaCallback(num_rewards=num_rewards))
sft_trainer.train()


print("Successfully finished training!")
        