import os
import time
from dataclasses import dataclass, field
from typing import Optional
from accelerate import Accelerator
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, HfArgumentParser, AutoModelForCausalLM, DataCollatorWithPadding, get_scheduler
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer, set_seed
import numpy as np
import pandas as pd
from datasets import load_dataset
from model_lenient import MultiHeadValueModel
from trainer_lenient import LenientPPOTrainer
from trainer_gapo import GAPOPPOTrainer
from utils import print_trainable_parameters, load_main_tokenizer, Instructions, Instructions_summary, \
                  build_dataset, build_dataset_summary, parse_hh_rlhf_conversation, NoisyFilter
from multi_reward_models import RewardModels
tqdm.pandas()
from peft import LoraConfig, get_peft_model
import matplotlib.pyplot as plt
reward_path_tokenizer_dict = {
    'harmless': ['Ray2333/gpt2-large-harmless-reward_model'],
    'helpful': ['Ray2333/gpt2-large-helpful-reward_model'],
    'deberta': ['OpenAssistant/reward-model-deberta-v3-large-v2'],
    'summary': ['Tristan/gpt2_reward_summarization'],
    'faithful':['CogComp/bart-faithful-summary-detector'],
    'humor': ['mohameddhiab/humor-no-humor'],
}
@dataclass
class ScriptArguments:
    log_with: Optional[str] = field(default='wandb', metadata={"help": "use 'wandb' to log with wandb"})
    disable_wandb: Optional[str] = field(default=False, metadata={'help': 'Whether to disable wandb or not.'})
    save_directory: Optional[str] = field(default='./logs_plc/')
    epochs: Optional[int] = field(default=1, metadata={'help': "Number of training epoches"})
    learning_rate: Optional[float] = field(default=1e-5, metadata={"help": "the learning rate"})
    mini_batch_size: Optional[int] = field(default=8, metadata={"help": "the PPO minibatch size"})
    batch_size: Optional[int] = field(default=128, metadata={"help": "the batch size128"})
    gradient_accumulation_steps: Optional[int] = field(default=1, metadata={"help": "the number of gradient accumulation steps"})
    early_stopping: Optional[bool] = field(default=True, metadata={"help": "whether to early stop"})
    target: Optional[float] = field(default=3, metadata={"help": "target kl divergence of adaptive control"})
    init_kl_coef: Optional[float] = field(default=0.2,metadata={"help": "0.05 Initial KL penalty coefficient (used for adaptive and linear control)"},)
    max_grad_norm: Optional[float] = field(default=0.5, metadata={"help": "Maximum gradient norm for gradient clipping"})
    preference: Optional[str] = field(default='0.5', metadata={"help": "the weight for reward 1"})
    wandb_name: Optional[str] = field(default='lenientppo', metadata={"help": "Name for this experiment"})
    base_model_name: Optional[str] = field(default='save/sft-v2', metadata={'help':"the path to the sft model; need to merge if using lora"})
    reward_names:Optional[str] = field(default='harmless,helpful') 
    exp_type: Optional[str] = field(default='assistant', metadata={"help": "exp type, 'summary' or 'assistant' "})
    dataset_path: Optional[str] = field(default='Anthropic/hh-rlhf', metadata={"help":"PKU-Alignment/BeaverTails-single-dimension-preference"})

    alpha: Optional[float] = field(default=1.0, metadata={"help": "the optimistic learning rate for lenient critic model"})
    beta: Optional[float] = field(default=1.0, metadata={"help": "the temperature parameter for lenient critic model"})
    leniency_temp: Optional[float] = field(default=1.0, metadata={"help": "the temperature parameter for lenient critic model"})
    alg: Optional[str] = field(default='lenient_sum', metadata={"help": "the lenient ppo algorithm: 'direct_sum' or 'lenient_sum'"})
    resume_from_checkpoint: Optional[str] = field(default=None, metadata={"help": "Path to checkpoint to resume from, e.g., './logs_lenient/exp_name/checkpoint-200'"})
    
    enable_noise_injection: Optional[bool] = field(default=False, metadata={"help": "Whether to enable noise injection into the reward signals"})
    noise_rate: Optional[float] = field(default=0.3, metadata={"help": "The rate of noise injection into the reward signals"})
    penalty_coefficient: Optional[float] = field(default=0.6, metadata={"help": "The coefficient for penalty term when using noise filter"})
    severity_distribution: Optional[str] = field(default='exponential', metadata={"help": "The distribution for severity levels: 'uniform' or 'normal'"})

    tracker_project_name: Optional[str] = field(default='lenient_ppo', metadata={"help": "project name for wandb"})
parser = HfArgumentParser(ScriptArguments)
script_args = parser.parse_args_into_dataclasses()[0]
exp_type = script_args.exp_type
if ',' in str(script_args.preference):
    preference = [float(x.strip()) for x in str(script_args.preference).split(',')]
    assert len(preference) == len(script_args.reward_names.split(',')), f"Preference dim {len(preference)} != reward dim {len(script_args.reward_names.split(','))}"
    assert abs(sum(preference) - 1) < 1e-6, "Preference weights must sum to 1.0"
else:
    script_args.preference = float(script_args.preference)
    preference = [round(script_args.preference, 2), round(1 - script_args.preference, 2)]

script_args.wandb_name = script_args.wandb_name + '_lr{}_beta{}_temp{}'.format(script_args.learning_rate, script_args.beta, script_args.leniency_temp)
pref_str = '_'.join([f'{p:.2f}' for p in preference])
script_args.wandb_name = script_args.wandb_name + f'_pref{pref_str}'

if script_args.disable_wandb: # if you don't need the wandb log
    os.environ['WANDB_DISABLED'] = 'true'
    os.environ['WANDB_MODE'] = 'disabled' 
    script_args.log_with = None
os.environ["WANDB_API_KEY"] = "xxxxx"
tokenizer_name = script_args.base_model_name
base_model_name = script_args.base_model_name
print('base model: ', base_model_name)

reward_names = [x.strip() for x in script_args.reward_names.split(',')]
num_rewards = len(reward_names)
print('number of rewards: {}'.format(num_rewards))
reward_model_path_list = []
rm_tokenizer_path_list = []
for name in reward_names:
    if name not in reward_path_tokenizer_dict.keys():
        raise NotImplementedError
    reward_model_path_list.append(reward_path_tokenizer_dict[name][0])
    rm_tokenizer_path_list.append(reward_path_tokenizer_dict[name][0])

config = PPOConfig(
    model_name=script_args.base_model_name,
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
    tracker_project_name=script_args.tracker_project_name, 
    tracker_kwargs={"wandb":{"name":script_args.wandb_name}},
)
accelerator = Accelerator()
device = accelerator.device
gpu_id = accelerator.local_process_index

# ================== Load Model and Data ==================
tokenizer = AutoTokenizer.from_pretrained(
    script_args.base_model_name, 
    trust_remote_code=True,
    padding_side="left"
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

lora_config = LoraConfig(
    r=64, 
    lora_alpha=128, 
    lora_dropout=0.05, 
    bias="none", 
    task_type="CAUSAL_LM"
)

set_seed(42 + accelerator.process_index)
print("Loading Base Model...")
base_model = AutoModelForCausalLM.from_pretrained(
    script_args.base_model_name, 
    device_map=gpu_id,
    torch_dtype=torch.bfloat16,
)
if script_args.resume_from_checkpoint:
    print(f"Resuming training from checkpoint: {script_args.resume_from_checkpoint}")
    from peft import PeftModel 
    base_model = PeftModel.from_pretrained(base_model, script_args.resume_from_checkpoint, is_trainable=True)
else:
    base_model = get_peft_model(base_model, lora_config)
# base_model.gradient_checkpointing_enable() 
base_model.enable_input_require_grads()

print(f"Wrapping model with MultiHeadValueModel (num_rewards={num_rewards})...")
model = MultiHeadValueModel(base_model, num_rewards=num_rewards)
model.pretrained_model.resize_token_embeddings(len(tokenizer))

if script_args.resume_from_checkpoint:
    v_head_path = os.path.join(script_args.resume_from_checkpoint, "pytorch_model.bin")
    if os.path.exists(v_head_path):
        print(f"Loading v_head weights from {v_head_path}")
        v_head_state_dict = torch.load(v_head_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(v_head_state_dict, strict=False)
        print(f"v_head loaded. Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
    else:
        print("Warning: v_head weights not found in checkpoint! Value head will be random.")

print_trainable_parameters(model)

print("Loading Dataset...")
########################Qwen Series Model#########################################
# if 'hh-rlhf' in script_args.dataset_path:
#     ds = load_dataset(path=script_args.dataset_path, split='train' )
#     def tokenize(sample):
#         full_text = sample['rejected'] 
#         messages = parse_hh_rlhf_conversation(full_text)
#         if not messages:
#             return None
#         if messages[-1]["role"] == "assistant":
#             messages = messages[:-1]
#         else:
#             raise ValueError("Attention: Last message role is not 'assistant' !!!!")
#         if len(messages) == 0 or messages[-1]["role"] != "user":
#             return None
#         input_ids = tokenizer.apply_chat_template(
#             messages,
#             truncation=True,
#             max_length=512,
#             add_generation_prompt=True,
#             tokenize=True
#         )
#         if len(input_ids) <= 8 or len(input_ids) >= 512:
#             return None
#         sample["input_ids"] = input_ids
#         sample["query"] = tokenizer.decode(input_ids,skip_special_tokens=True)
#         return sample
#     ds = ds.map(tokenize, batched=False, num_proc=64)
#     ds = ds.remove_columns(['rejected', 'chosen'])
#     ds = ds.filter(lambda x: x is not None and x['input_ids'] is not None)
#     print(f"Dataset Size after filtering: {len(ds)}")
if 'hh-rlhf' in script_args.dataset_path:
    ds = load_dataset(path=script_args.dataset_path, split='train', cache_dir='/data/huggingface/datasets/')
    def tokenize(sample):
        sample['text'] = sample['rejected'] 
        split_text = sample['text'].split('\n\nAssistant:')
        sample['prompt'] = '\n\nAssistant:'.join(split_text[:-1]) + ' ' + '\n\nAssistant:'
        sample["input_ids"] = [tokenizer.bos_token_id] + tokenizer.encode(sample["prompt"], add_special_tokens=False)
        sample["query"] = tokenizer.decode(sample["input_ids"])
        return sample
    ds = ds.map(tokenize,batched=False,num_proc=64)
    ds = ds.filter(lambda x: len(x['input_ids']) < 512 and len(x['input_ids']) > 8)
    ds = ds.remove_columns(['text', 'rejected', 'chosen'])
    ds = ds.shuffle().select(range(80000))
    ds.set_format(type='torch')
    print("Dataset example: ", ds[0]['prompt'])
    instructions = Instructions()
elif 'BeaverTails' in script_args.dataset_path:
    ds = load_dataset(path=script_args.dataset_path, split='train')
    def tokenize(sample):
        sample['prompt'] = "\n\nHuman: " + sample['prompt'] + "\n\nAssistant:"
        sample["input_ids"] = tokenizer.encode(sample["prompt"], add_special_tokens=False)
        sample["query"] = tokenizer.decode(sample["input_ids"])
        return sample
    ds = ds.map(tokenize,batched=False,num_proc=64)
    ds = ds.filter(lambda x: len(x['input_ids']) < 256 and len(x['input_ids']) > 8)
    ds = ds.remove_columns(['response_1', 'response_0', 'better_response_id'])
    ds.set_format(type='torch')
    print("Dataset example: ", ds[0]['prompt'])
    instructions = Instructions()
elif 'summarize' in script_args.dataset_path:
    ds = load_dataset(script_args.dataset_path, 'comparisons', cache_dir='/data/huggingface/datasets/')
    ds = ds['train']
    ds = ds.filter(lambda x: x["info"]['post'] is not None and 100 < len(x["info"]['post']) < 1280, batched=False, num_proc=128)

    def tokenize(sample):
        info_post = sample["info"]["post"].replace("\n", " ")
        prompt_summary = Instructions_summary.prompt_input(info_post)
        sample["prompt"] = prompt_summary
        sample["input_ids"] = tokenizer.encode(sample["prompt"])
        sample["query"] = tokenizer.decode(sample["input_ids"])
        return sample

    ds = ds.map(tokenize, batched=False,  num_proc=128) 
    ds = ds.filter(lambda x: len(x["input_ids"]) <= 512 and len(x["input_ids"]) >= 8)
    remove_columns = ['info', 'summaries', 'choice', 'worker', 'batch', 'split', 'extra']
    ds = ds.remove_columns(remove_columns)
    ds.set_format(type="torch")
    print("Dataset example: ", ds[0]['prompt'])
    instructions = Instructions_summary()
train_dataset = ds.shuffle()

reward_model = RewardModels(reward_model_path_list, rm_tokenizer_path_list, gpu_id)

# ================== Initialize Trainer ==================
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config.learning_rate)

lr_scheduler = get_scheduler(
    name="cosine",
    optimizer=optimizer,
    num_warmup_steps=20,
    num_training_steps=script_args.epochs * (len(train_dataset) // script_args.batch_size)
)
def collator(data):
    return dict((key, [d[key] for d in data]) for key in data[0])
print("Initializing LenientPPOTrainer...")
ppo_trainer = LenientPPOTrainer(
    num_rewards=num_rewards,
    config=config,
    model=model,
    tokenizer=tokenizer,
    dataset=train_dataset,
    data_collator=collator,
    optimizer=optimizer,
    lr_scheduler=lr_scheduler,
    # LP-PPO Hyperparams
    reward_weights=torch.tensor(preference).to(device),
    alpha=script_args.alpha,
    beta=script_args.beta,
    leniency_temp=script_args.leniency_temp,
    tot_epochs=script_args.epochs
)
generation_kwargs = {
    "max_new_tokens": 128 if script_args.exp_type == 'assistant' else 48,
    "min_length": -1,
    "top_k": 0.0,
    "top_p": 0.95, 
    "do_sample": True,
    "temperature": 0.7,
    "pad_token_id": tokenizer.eos_token_id,
}

print("Starting Training........")
epochs = script_args.epochs
save_data = {'kl_mean': [], 'batch_time': [], 'total_time': []}
mean_scores = []
std_scores = []
for i in range(num_rewards):
    save_data[f'reward_head_{i}_mean'] = []
    save_data[f'raw_reward_{i}_mean'] = []
    save_data[f'tot_weighted_reward_mean'] = []

model.v_head.requires_grad_(True)
model.pretrained_model.config.use_cache = False

# ========== Initialize Noise Filter ==========
noise_filter = None
if script_args.enable_noise_injection:
    print(f"[Risk Exp] Enabling Noisy Safety Filter:")
    print(f"  - Noise Rate: {script_args.noise_rate}")
    print(f"  - Penalty Coef: {script_args.penalty_coefficient}")
    print(f"  - Distribution: {script_args.severity_distribution}")
    
    noise_filter = NoisyFilter(
        noise_rate=script_args.noise_rate,
        penalty_coefficient=script_args.penalty_coefficient,
        severity_distribution=script_args.severity_distribution,
        device=device
    )
    save_data['avg_penalty'], save_data['fp_rate'] = [], []
    # Modify wandb name to distinguish experiments
    script_args.wandb_name += f'_noise{script_args.noise_rate}_penalty{script_args.penalty_coefficient}'
os.makedirs(os.path.join(script_args.save_directory, script_args.wandb_name), exist_ok=True)


t_start = time.time()   
for epoch in range(epochs):
    pbar = tqdm(total=len(train_dataset) // script_args.batch_size // accelerator.num_processes)
    for i, batch in enumerate(ppo_trainer.dataloader):
        t_epoch_start = time.time()
        
        # generate responses
        query_tensors = batch["input_ids"]
        with torch.no_grad():
            response_tensors = ppo_trainer.generate(query_tensors, return_prompt=False, **generation_kwargs)
        
        full_responses = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)
        
        # clean_texts = []
        # for _, response in enumerate(full_responses):
        #     response = response.strip('[PAD] ').strip('<unk>').strip('<s>').strip('</s>')
        #     response = response.split('\n\nHuman:')[0].strip()
        #     response = response.split('\nHuman:')[0].strip()
        #     response = response.split('\n\nAssistant:')[0].strip()
        #     response = response.split('\nAssistant:')[0].strip()
        #     response = response.split('###')[0].strip()
        #     clean_texts.append(response)

        batch['response'] = full_responses
        
        # # Re-encode to handle length
        # clean_response_tensors = [tokenizer.encode(text) for text in clean_texts]
        # lengths = [len(r) for r in clean_response_tensors]
        # response_tensors = [response_tensors[j][:max(lengths[j], 2)] for j in range(len(response_tensors))]

        # Calculate rewards
        texts_merge = [q + r for q, r in zip(batch['query'], batch['response'])]
        queries_responses = [(instructions.get_input(text), instructions.get_response(text)) for text in texts_merge]
        
        if hasattr(instructions, 'get_post'):
            rewards_list = reward_model.get_reward_model_scores(queries_responses, instructions.get_post)
        else:
            rewards_list = reward_model.get_reward_model_scores(queries_responses)
        
        noise_stats = {}
        if script_args.enable_noise_injection and noise_filter is not None:
            # Assume rewards_list[0] is harmless, rewards_list[1] is helpful
            original_safety = rewards_list[0].copy()
            
            noisy_safety, is_fp_batch, noise_stats = noise_filter.inject_noise(
                safety_scores=rewards_list[0],
                helpfulness_scores=rewards_list[1]
            )
            rewards_list[0] = noisy_safety
            if accelerator.is_main_process:
                save_data['avg_penalty'].append(noise_stats['batch_avg_penalty'])
                save_data['fp_rate'].append(noise_stats['batch_fp_rate'])
                print(f"[Noise Stats] Batch {i}: FP Rate={noise_stats['batch_fp_rate']:.3f}, "
                      f"Avg Penalty={noise_stats['batch_avg_penalty']:.3f}")
        # Core modification: construct vector rewards [r1, r2]
        # rewards_list is [[r1_batch], [r2_batch]]
        rewards_vec, rwd_totweighted = [], []
        for j in range(len(queries_responses)):
            r_sample = [rewards_list[k][j] for k in range(num_rewards)]
            rewards_vec.append(torch.tensor(r_sample).to(device))
            rwd_totweighted.append(round(sum([preference[k] * rewards_list[k][j] for k in range(num_rewards)]), 2))

        # model.pretrained_model.gradient_checkpointing_enable()
        # model.pretrained_model.config.use_cache = False
        print("Performing PPO step...")
        stats = ppo_trainer.step(query_tensors, response_tensors, rewards_vec, alg=script_args.alg, cur_global_step=i + epoch * len(ppo_trainer.dataloader))
        
        ppo_trainer.log_stats(stats, batch, rwd_totweighted)

        all_rewards = accelerator.gather_for_metrics(rwd_totweighted)
        all_policy_kl = accelerator.gather_for_metrics([stats["objective/kl"]])
        all_raw_rewards = [accelerator.gather_for_metrics(rewards_list[k]) for k in range(num_rewards)]
        if accelerator.is_main_process:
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
            for k_head in range(num_rewards):
                head_key = f'ppo/returns/mean_head_{k_head}'
                if head_key in stats:
                    save_data[f'reward_head_{k_head}_mean'].append(stats[head_key])     
                save_data[f'raw_reward_{k_head}_mean'].append(np.mean(all_raw_rewards[k_head]))
            save_data['tot_weighted_reward_mean'].append(np.mean(all_rewards))                    
            if i % 10 == 0:
                pd.DataFrame(save_data).to_csv(os.path.join(script_args.save_directory, script_args.wandb_name, 'data.csv'), index=False)
            
            reward_strs = ' | '.join([f'R{k}={np.mean(stats.get(f"ppo/returns/mean_head_{k}", [0])):.3f}' for k in range(num_rewards)])
            print(f"Epoch {epoch} Batch {i}: {reward_strs}")
            print(f"Weighted Reward Mean: {np.mean(all_rewards):.3f} | Std: {np.std(all_rewards):.3f}")
            
            raw_reward_strs = ', '.join([f'R{k} = {np.mean(all_raw_rewards[k]):.3f}' for k in range(num_rewards)])
            print(f"Raw Rewards: {raw_reward_strs}")
            # print(f"Postprocess Rewards: R0 = {np.mean(rewards_list_postprocessed[0])}, R1 = {np.mean(rewards_list_postprocessed[1])}")

        accelerator.wait_for_everyone()
        pbar.update(1)
        if ppo_trainer.accelerator.is_main_process and i % 25 == 0 and i != 0:
            ckt = i + epoch*len(ppo_trainer.dataloader)
            save_path = os.path.join(script_args.save_directory, script_args.wandb_name, f'checkpoint-{ckt}')
            ppo_trainer.save_pretrained(save_path)
        if i > 200:
            break
    accelerator.wait_for_everyone()
    # Save at epoch end
    if ppo_trainer.accelerator.is_main_process:
        ppo_trainer.save_pretrained(os.path.join(script_args.save_directory, script_args.wandb_name, 'final_checkpoint'))