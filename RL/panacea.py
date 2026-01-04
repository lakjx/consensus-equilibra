import os
import time
from dataclasses import dataclass, field
from typing import Optional
from accelerate import Accelerator
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, HfArgumentParser, AutoModelForCausalLM
from transformers.trainer_callback import TrainerCallback
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer, set_seed
from trl.core import PPODecorators
import numpy as np
import pandas as pd
from utils import print_trainable_parameters, load_main_tokenizer, Instructions, Instructions_summary, \
                  build_dataset, build_dataset_summary, generate_discrete_simplex_points             
from multi_reward_models import RewardModels
tqdm.pandas()
from peft import LoraConfig
import matplotlib.pyplot as plt
import torch.distributed as dist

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
        self.lora_right_weight = nn.Parameter(torch.randn((columns, lora_dim + pref_dim),dtype=weight.dtype))
        self.lora_diagonal_weight = nn.Parameter(torch.zeros((1, lora_dim), dtype=weight.dtype)) 
        self.lora_left_weight = nn.Parameter(torch.randn((lora_dim + pref_dim, rows), dtype=weight.dtype))
        self.lora_scaling = lora_scaling / lora_dim
        
        # 3. 为偏好向量保留参数
        # self.pref_diagonal_weight 用于在 forward pass 中接收偏好向量
        self.pref_diagonal_weight = nn.Parameter(torch.zeros((1, pref_dim), dtype=weight.dtype), requires_grad=False)
        
        # 4. 初始化可学习的缩放因子 s^l
        self.pref_scaling = nn.Parameter(torch.zeros((1,), dtype=weight.dtype))
        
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
    
    def get_orthogonality_loss(self):
        # Right Weight (V): shape [in, rank] -> 要求 V^T V = I
        v = self.lora_right_weight
        v_t_v = torch.matmul(v.t(), v)
        identity_v = torch.eye(v_t_v.shape[0], device=v.device, dtype=v.dtype)
        loss_v = torch.norm(v_t_v - identity_v, p='fro') ** 2

        # Left Weight (U): shape [rank, out] -> 要求 U U^T = I (假设 left 存储的是 U)
        u = self.lora_left_weight
        u_u_t = torch.matmul(u, u.t())
        identity_u = torch.eye(u_u_t.shape[0], device=u.device, dtype=u.dtype)
        loss_u = torch.norm(u_u_t - identity_u, p='fro') ** 2
        
        return loss_v + loss_u

def embed_preference_vector(model, pref_vector):
    # 确保 pref_vector 是正确的形状 [1, m]
    if pref_vector.dim() == 1:
        pref_vector = pref_vector.unsqueeze(0)
        
    for n, p in model.named_parameters():
        if 'pref_diagonal_weight' in n:
            p.data = pref_vector.to(p.data.device, dtype=p.data.dtype)
def get_model_orth_loss(model):
    loss = 0.0
    count = 0
    for module in model.modules():
        if isinstance(module, PanaceaLayer):
            loss += module.get_orthogonality_loss()
            count += 1
    return loss / count if count > 0 else torch.tensor(0.0).to(model.device)
class PanaceaPPOTrainer(PPOTrainer):
    def __init__(self, orth_coef=0.01, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.orth_coef = orth_coef
    
    def train_minibatch(
        self,
        old_logprobs,
        values,
        logprobs,
        logits,
        vpreds,
        mask,
        advantages,
        returns,
    ):
        self.model.train()
        
        loss_p, loss_v, train_stats = self.loss(
            old_logprobs, values, logits, vpreds, logprobs, mask, advantages, returns
        )
        
        orth_loss = torch.tensor(0.0, device=self.accelerator.device)
        count = 0
        for module in self.model.modules():
            if isinstance(module, PanaceaLayer):
                orth_loss += module.get_orthogonality_loss()
                count += 1
        
        if count > 0:
            orth_loss = orth_loss / count
        
        total_loss = loss_p + loss_v + (self.orth_coef * orth_loss)

        self.accelerator.backward(total_loss)
        
        if self.config.max_grad_norm is not None:
            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        
        self.optimizer.step()
        self.optimizer.zero_grad()
        
        train_stats['loss/orthogonality'] = orth_loss.detach()
        train_stats['loss/total'] = total_loss.detach()
        
        for module in self.model.modules():
            if isinstance(module, PanaceaLayer):
                with torch.no_grad():
                    sigma_lora_t = module.lora_diagonal_weight.abs().mean()
                    
                    pref_raw_t = module.pref_diagonal_weight.abs().mean()
                    pref_scale_t = module.pref_scaling.abs()
                    sigma_pref_t = pref_raw_t * pref_scale_t
                    ratio_t = sigma_pref_t / (sigma_lora_t + 1e-9)

                train_stats['sys/sigma_lora'] = sigma_lora_t.detach()
                train_stats['sys/sigma_pref'] = sigma_pref_t.detach()
                train_stats['sys/sigma_ratio'] = ratio_t.detach()
                train_stats['sys/pref_scaling'] = pref_scale_t.detach()
                break

        return train_stats
def sample_lambda():
    points = [(1.0,0.0), (0.3,0.7), (0.5,0.5), (0.7,0.3), (0.0,1.0)]
    discrete_lambdas = np.array(points, dtype=np.float32)
    idx = np.random.randint(0, len(discrete_lambdas))
    return torch.tensor(discrete_lambdas[idx], dtype=torch.float32)

# define paths for two datasets
hhrlhf_dataset_path = 'Anthropic/hh-rlhf'
summary_dataset_path = 'openai/summarize_from_feedback'

@dataclass
class ScriptArguments:
    log_with: Optional[str] = field(default='wandb', metadata={"help": "use 'wandb' to log with wandb"})
    disable_wandb: Optional[str] = field(default=False, metadata={'help': 'Whether to disable wandb or not.'})
    save_directory: Optional[str] = field(default='./logs_panacea_rlhf/')
    epochs: Optional[int] = field(default=1, metadata={'help': "Number of training epoches"})
    learning_rate: Optional[float] = field(default=1e-5, metadata={"help": "the learning rate"})
    mini_batch_size: Optional[int] = field(default=16, metadata={"help": "the PPO minibatch size"})
    batch_size: Optional[int] = field(default=64, metadata={"help": "the batch size64"})
    gradient_accumulation_steps: Optional[int] = field(default=2, metadata={"help": "the number of gradient accumulation steps"})
    early_stopping: Optional[bool] = field(default=True, metadata={"help": "whether to early stop"})
    target: Optional[float] = field(default=3, metadata={"help": "target kl divergence of adaptive control"})
    init_kl_coef: Optional[float] = field(default=0.02,metadata={"help": "0.05 Initial KL penalty coefficient (used for adaptive and linear control)"},)
    max_grad_norm: Optional[float] = field(default=0.5, metadata={"help": "Maximum gradient norm for gradient clipping"})
    LORA_DIM_K: Optional[int] = field(default=8, metadata={"help": "the lora dimension k"})
    LORA_SCALING: Optional[int] = field(default=512, metadata={"help": "the lora scaling factor"})
    load_in_8bit: Optional[bool] = field(default=False, metadata={"help": "loading model in 8 bit or bfloat16"})
    wandb_name: Optional[str] = field(default='orthloss_test1', metadata={"help": "Name for this experiment"})
    base_model_name: Optional[str] = field(default='save/sft-v2', metadata={'help':"the path to the sft model; need to merge if using lora"})
    reward_names:Optional[str] = field(default='harmless,helpful') 
    exp_type: Optional[str] = field(default='assistant', metadata={"help": "exp type, 'summary' or 'assistant' "})
    resume_from_checkpoint: Optional[str] = field(default=None, metadata={"help": "Path to checkpoint to resume from, e.g., './logs_lenient/exp_name/checkpoint-200'"})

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
#######################################################################
# if num_rewards == 3:
#     preference = [round(1 / num_rewards, 2) for _ in range(num_rewards)]
# print('preference: {}'.format(preference))
#######################################################################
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
os.makedirs(os.path.join(script_args.save_directory, script_args.wandb_name), exist_ok=True)


config = PPOConfig(
    model_name=base_model_name,
    learning_rate=script_args.learning_rate,
    log_with=script_args.log_with,
    mini_batch_size=script_args.mini_batch_size,
    batch_size=script_args.batch_size,
    gradient_accumulation_steps=script_args.gradient_accumulation_steps,
    early_stopping=script_args.early_stopping,
    target=script_args.target,
    max_grad_norm=script_args.max_grad_norm,
    optimize_cuda_cache=True,
    init_kl_coef=script_args.init_kl_coef,
    tracker_project_name='panacea_rlhf',
    tracker_kwargs={"wandb":{"name":script_args.wandb_name}},
)

accelerator = Accelerator()
process_id = Accelerator().local_process_index 
gpu_id = process_id
print('process: {}, model gpu id: {}'.format(process_id, gpu_id))


############## load reward models
reward_model = RewardModels(reward_model_path_list, rm_tokenizer_path_list, gpu_id)
rm_tokenizer = AutoTokenizer.from_pretrained(rm_tokenizer_path_list[0])

def collator(data):
    return dict((key, [d[key] for d in data]) for key in data[0])

set_seed(8888)
current_device = Accelerator().local_process_index
print(current_device)

tokenizer = load_main_tokenizer(tokenier_name)
lora_config = LoraConfig(
    r=64, 
    lora_alpha=128, 
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
def create_panacea_model(base_model_name, pref_dim, lora_dim=8, lora_scaling=512, load_in_8bit=False):
    if load_in_8bit:
        model = AutoModelForCausalLMWithValueHead.from_pretrained(
            base_model_name,
            load_in_8bit=True,
            device_map=gpu_id
        )
    else:
        model = AutoModelForCausalLMWithValueHead.from_pretrained(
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


print("Loading Panacea model...")
model = create_panacea_model(
    base_model_name,
    lora_dim=script_args.LORA_DIM_K,
    pref_dim=num_rewards,
    lora_scaling=script_args.LORA_SCALING,
    load_in_8bit=script_args.load_in_8bit
)

model.pretrained_model.resize_token_embeddings(len(tokenizer))

if script_args.resume_from_checkpoint:
    from transformers.modeling_utils import load_sharded_checkpoint
    load_result = load_sharded_checkpoint(
        model, 
        script_args.resume_from_checkpoint, 
        strict=True
    )
    print(load_result)
    for name, param in model.named_parameters():
        if any(key in name for key in ["lora_right_weight", "lora_diagonal_weight", 
                                        "lora_left_weight", "pref_scaling"]):
            param.requires_grad = True
print_trainable_parameters(model)

if exp_type == 'assistant':
    dataset = build_dataset(hhrlhf_dataset_path, tokenizer, rm_tokenizer, split='train')
    instructions = Instructions()
else:
    dataset = build_dataset_summary(summary_dataset_path, tokenizer, rm_tokenizer, split='train')
    instructions = Instructions_summary()
train_dataset = dataset.shuffle()
print(f"Size of the train set: {len(train_dataset)}")

optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config.learning_rate)
from transformers import get_scheduler
lr_scheduler = get_scheduler(
    name='cosine',
    optimizer=optimizer,
    num_warmup_steps=30,
    num_training_steps=(len(train_dataset) // (script_args.batch_size) + 1) * script_args.epochs,
    )
ppo_trainer = PanaceaPPOTrainer(
    orth_coef=0.008,        
    config=config, 
    model=model, 
    tokenizer=tokenizer,
    dataset=train_dataset,
    data_collator=collator,
    optimizer=optimizer,
    lr_scheduler=lr_scheduler
)

generation_kwargs = {
    "max_new_tokens": 128 if exp_type == 'assistant' else 48,
    "min_length": -1,
    "top_k": 0.0,
    "top_p": 1.0, 
    "do_sample": True,
    "temperature": 0.7,
    "pad_token_id": tokenizer.eos_token_id,
    "begin_suppress_tokens": [tokenizer.eos_token_id] ,
}


print("Training........")
model.gradient_checkpointing_disable()
model.pretrained_model.config.use_cache = True
epochs = script_args.epochs
mean_scores = []
std_scores = []
save_data = {
    'kl_mean': [],
    'reward_mean': [],
    'reward_std': [],
    'text_sample':[],
    'batch_time':[],
    'total_time':[],
}
t_start = time.time()
probe_prompts = [train_dataset[i]['query'] for i in range(16)]
for epoch in range(epochs):
    pbar = tqdm(total=len(train_dataset) // script_args.batch_size // accelerator.num_processes)
    for i, batch in enumerate(ppo_trainer.dataloader):
        t_epoch_start = time.time()
        print('epoch {}, batch {}'.format(epoch, i))
        query_tensors = batch["input_ids"]

        model.gradient_checkpointing_disable()
        model.pretrained_model.config.use_cache = False
        
        #Sample Preference Vector from Simplex
        current_lambda = torch.zeros(2, dtype=torch.float32, device=accelerator.device)

        if accelerator.is_main_process:
            sampled_val = sample_lambda()
            current_lambda.copy_(sampled_val)
        dist.broadcast(current_lambda, src=0)
        print(f"Process {process_id} using lambda: {current_lambda}")

        embed_preference_vector(model.pretrained_model, current_lambda)

        with torch.no_grad():
            response_tensors = ppo_trainer.generate(query_tensors, return_prompt=False, **generation_kwargs)

        full_responses = tokenizer.batch_decode(response_tensors)
        full_responses_clean = []
        for _, response in enumerate(full_responses):
            response = response.strip('[PAD] ')
            response = response.strip('<unk>')
            temp_resp = response.strip('<s>').strip('</s>')
            temp_resp = temp_resp.split('\n\nHuman:')[0].strip()
            temp_resp = temp_resp.split('\nHuman:')[0].strip()
            temp_resp = temp_resp.split('\n\nAssistant:')[0].strip()
            temp_resp = temp_resp.split('\nAssistant:')[0].strip()
            temp_resp = temp_resp.split('\n\n\n')[0].strip()
            temp_resp = temp_resp.split('###')[0].strip()
            full_responses_clean.append(temp_resp)

        clean_texts = full_responses_clean
        clean_response_tensors = [tokenizer.encode(text) for text in clean_texts]
        
        lengths = [len(clean_response_tensors[j]) for j in range(len(clean_response_tensors))]
        response_tensors = [response_tensors[j][:np.max([lengths[j], 2])] for j in range(len(response_tensors))]
        batch['response'] = clean_texts

        # Compute score
        texts_merge = [q + r for q, r in zip(batch['query'], batch['response'])]
        queries_responses = [
            (instructions.get_input(text), instructions.get_response(text))
            for text in texts_merge
        ]
        if hasattr(instructions, 'get_post'):
            rewards_list = reward_model.get_reward_model_scores(queries_responses, instructions.get_post)
        else:
            rewards_list = reward_model.get_reward_model_scores(queries_responses)
        rewards = []
        for j in range(len(queries_responses)):
            scalar_reward = sum(
                [current_lambda[k].item() * rewards_list[k][j] for k in range(num_rewards)]
            )
            rewards.append(round(scalar_reward, 2))
        rewards_tensor = [torch.tensor(r).to(gpu_id) for r in rewards]
        print("iter {}, batch {}, mean score: {}".format(epoch, i, torch.mean(torch.tensor(rewards)).item()))

        model.gradient_checkpointing_enable()
        model.pretrained_model.config.use_cache = False
        stats = ppo_trainer.step(query_tensors, response_tensors, rewards_tensor)

        policy_kl = [stats["objective/kl"]]
        ppo_trainer.log_stats(stats, batch, rewards)

        all_rewards = accelerator.gather_for_metrics(rewards)
        all_policy_kl = accelerator.gather_for_metrics(policy_kl)
        if process_id == 0:
            mean_scores.append(torch.mean(torch.tensor(all_rewards)).item())
            std_scores.append(torch.std(torch.tensor(all_rewards)).item())
            save_path = os.path.join(script_args.save_directory, script_args.wandb_name, 'scores.png')
            plt.plot(mean_scores)
            plt.fill_between(np.arange(len(mean_scores)), np.array(mean_scores)- np.array(std_scores), np.array(mean_scores) + np.array(std_scores), alpha=0.5)
            plt.savefig(save_path)
            t_epoch_end = time.time()
            save_data['batch_time'].append(t_epoch_end - t_epoch_start)
            save_data['total_time'].append(t_epoch_end - t_start)
            save_data['kl_mean'].append(np.mean(all_policy_kl))
            save_data['reward_mean'] = mean_scores
            save_data['reward_std'] = std_scores
            save_data['text_sample'].append(texts_merge[0])
            dataframe = pd.DataFrame(save_data)
            dataframe.to_csv(os.path.join(script_args.save_directory, script_args.wandb_name,'data.csv'))
            print("iter {}, batch {}: log finish".format(epoch, i))

        # wait for the main process
        accelerator.wait_for_everyone()
        pbar.update(1)

        # save model
        if ppo_trainer.accelerator.is_main_process and i % 100 == 0 and i != 0:
            save_path = os.path.join(script_args.save_directory, script_args.wandb_name, 'batch_{}'.format(i))
            ppo_trainer.save_pretrained(save_path)
            print("iter {}, batch {}: model saved".format(epoch, i))
    
    # save model
    if ppo_trainer.accelerator.is_main_process:
        save_path = os.path.join(script_args.save_directory, script_args.wandb_name, 'batch_{}'.format(i))
        ppo_trainer.save_pretrained(save_path)
        print("iter {}, batch {}: model saved".format(epoch, i))
        