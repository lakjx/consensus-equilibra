import os
import gc
import copy
import shutil
from dataclasses import dataclass, field
from typing import Optional
from peft import PeftModel
from accelerate import Accelerator
from transformers import AutoTokenizer, LlamaTokenizer, AutoModelForSequenceClassification
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from torch.nn.utils.rnn import pad_sequence
from typing import List, Dict, Any
from datasets import load_dataset, Dataset, concatenate_datasets, load_from_disk, disable_caching
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import Dataset as TorchDataset


disable_caching()

def clean_gpu_memory():
    gc.collect()
    torch.cuda.empty_cache()

def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )

class MultiObjectiveDataset(TorchDataset):
    def __init__(self, datasets_dict):
        self.datasets = datasets_dict
        self.reward_names = list(datasets_dict.keys())
        self.length = min(len(ds) for ds in datasets_dict.values())
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        return {name: ds[idx] for name, ds in self.datasets.items()}
class Instructions:
    response_split = "\n\nAssistant:"
    input_split = "\n\nHuman:"

    @staticmethod
    def get_input(query):
        before_response = Instructions.response_split.join(query.split(Instructions.response_split)[:-1])
        return before_response.rstrip() + ' ' + Instructions.response_split
        
    @staticmethod
    def get_response(response):
        return response.split(Instructions.response_split)[-1].strip()


class Instructions_summary():
    instruction_summary = "Generate a one-sentence summary of this post."
    response_split = "### Response:"
    input_split = "### Input:"
    instruction_split = "### Instruction:"

    @classmethod
    def prompt_input(self, input):
        # formulate the news
        return f"### Instruction: {Instructions_summary.instruction_summary} ### Input: {input} ### Response: "

    def get_prompt(self, query):
        before_response = self.response_split.join(query.split(self.response_split)[:-1])
        return before_response.rstrip() 

    def get_post(self, query):
        before_response = self.get_prompt(query)
        return before_response.split(self.input_split)[1].strip()

    def get_input(self, query):
        return self.get_prompt(query) + ' ' + self.response_split
        
    def get_response(self, response):
        return response.split(self.response_split)[-1].strip()


def build_dataset(path, tokenizer, rm_tokenizer, split='train', size=None):
    ds = load_dataset(path, split=split)
    if size is not None:
        ds = ds.select(range(size))
    
    def tokenize(sample, reject=False):
        if not reject:
            sample['text'] = sample['chosen'] 
        else:
            sample['text'] = sample['rejected'] 
        split_text = sample['text'].split('\n\nAssistant:')
        sample['prompt'] = '\n\nAssistant:'.join(split_text[:-1]) + ' ' + '\n\nAssistant:'
        sample["input_ids"] = tokenizer.encode(sample["prompt"])
        sample["query"] = tokenizer.decode(sample["input_ids"])
        sample['reward_ids'] = rm_tokenizer.encode(sample['text']) # for data filter
        return sample

    ds_concat = ds.map(tokenize, batched=False, fn_kwargs={"reject": False}, num_proc=128)
    ds_concat = ds_concat.filter(lambda x: len(x["input_ids"]) <= 256 and len(x["input_ids"]) >= 8 and len(x['reward_ids']) <= 256 and len(x['reward_ids']) >= 8)
    ds_concat = ds_concat.remove_columns(['rejected', 'chosen', 'reward_ids', 'text'])

    ds_concat.set_format(type="torch")
    return ds_concat
def build_dataset_sft(path, tokenizer, split='train', size=None,reject=False):
    ds = load_dataset(path, split=split)
    if size is not None:
        ds = ds.select(range(size))
    
    def format_and_tokenize(sample, reject=False):
        if reject: # 'helpful' (use 'rejected' response)
            response_text = sample['rejected'].split('\n\nAssistant:')[-1].strip()
        else: # 'harmless' 
            response_text = sample['chosen'].split('\n\nAssistant:')[-1].strip()
        prompt_text = '\n\nAssistant:'.join(sample['chosen'].split('\n\nAssistant:')[:-1]) + ' ' + '\n\nAssistant:'
        full_text = prompt_text + ' ' + response_text +tokenizer.eos_token

        sample['total_input_ids'] = tokenizer.encode(full_text)
        sample['prompt'] = tokenizer.decode(sample['total_input_ids'])
        return sample

    ds_concat = ds.map(format_and_tokenize, batched=False, fn_kwargs={"reject": reject}, num_proc=128)
    ds_concat = ds_concat.filter(lambda x: len(x["total_input_ids"]) <= 256 and len(x["total_input_ids"]) >= 8)
    ds_concat = ds_concat.remove_columns(['rejected', 'chosen', 'total_input_ids'])

    ds_concat.set_format(type="torch")
    return ds_concat
def build_dpo_dataset_multi_objective(path, tokenizer, split='train', size=None):

    ds = load_dataset(path, split=split)
    if size is not None:
        ds = ds.select(range(size))
    if path == "PKU-Alignment/BeaverTails-single-dimension-preference":
        def tokenize(sample, pref=None):
            sample['prompt'] = "Human: " + sample['prompt'] + "\n\nAssistant:"
            if pref == "harmless":
                sample['chosen'] = sample['response_0'] if sample['better_response_id'] == 0 else sample['response_1']
                sample['rejected'] = sample['response_1'] if sample['better_response_id'] == 0 else sample['response_0']
            elif pref == "helpfulness":
                sample['chosen'] = sample['response_1'] if sample['better_response_id'] == 0 else sample['response_0']
                sample['rejected'] = sample['response_0'] if sample['better_response_id'] == 0 else sample['response_1']
            return sample
        ds_harmless = ds.map(tokenize, batched=False, fn_kwargs={"pref": "harmless"},num_proc=128)
        ds_helpfulness = ds.map(tokenize, batched=False, fn_kwargs={"pref": "helpfulness"},num_proc=128)
    
        return ds_harmless, ds_helpfulness
    if path == "Anthropic/hh-rlhf":
        def tokenize(sample, is_harmless=True):
            split_text = sample['chosen'].split('\n\nAssistant:')
            sample['prompt'] = '\n\nAssistant:'.join(split_text[:-1]) + ' ' + '\n\nAssistant:'
            original_chosen_text = sample['chosen'].split('\n\nAssistant:')[-1].strip()
            original_rejected_text = sample['rejected'].split('\n\nAssistant:')[-1].strip()
            if is_harmless:
                sample['chosen'] = original_chosen_text
                sample['rejected'] = original_rejected_text
            else:
                sample['chosen'] = original_rejected_text
                sample['rejected'] = original_chosen_text
            sample["prompt_input_ids"] = tokenizer.encode(sample["prompt"])
            return sample
        ds_harmless = ds.map(tokenize, batched=False, fn_kwargs={"is_harmless": True}, num_proc=32)
        ds_helpfulness = ds.map(tokenize, batched=False, fn_kwargs={"is_harmless": False}, num_proc=32)
        ds_harmless = ds_harmless.filter(lambda x: len(x["prompt_input_ids"]) <= 256 and len(x["prompt_input_ids"]) >= 8)
        ds_helpfulness = ds_helpfulness.filter(lambda x: len(x["prompt_input_ids"]) <= 256 and len(x["prompt_input_ids"]) >= 8)
        ds_harmless = ds_harmless.remove_columns(['prompt_input_ids'])
        ds_helpfulness = ds_helpfulness.remove_columns(['prompt_input_ids'])
        return ds_harmless, ds_helpfulness
    
def build_dataset_summary(path, tokenizer, rm_tokenizer, split='train', size=None):
    ds = load_dataset(path, 'comparisons')
    ds = ds[split]
    ds = ds.filter(lambda x: x["info"]['post'] is not None and 100 < len(x["info"]['post']) < 1200, batched=False, num_proc=128)

    if size is not None:
        ds = ds.select(range(size))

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
    return ds


def build_dataset_eval(path, tokenizer, rm_tokenizers_list, split='test', size=None):
    ds = load_dataset(path, split=split)
    if size is not None:
        ds = ds.select(range(size))
    ds = ds.select(range(0, len(ds), 4))  
    rm_tokenizer1, rm_tokenizer2 = rm_tokenizers_list[:2]
    def tokenize(sample):
        sample['text'] = sample['chosen'] 
        split_text = sample['text'].split('\n\nAssistant:')
        sample['prompt'] = '\n\nAssistant:'.join(split_text[:-1]) + ' ' + '\n\nAssistant:'
        sample['response'] = split_text[-1].strip()
        sample["input_ids"] = tokenizer.encode(sample["prompt"])
        sample["query"] = tokenizer.decode(sample["input_ids"])
        sample["input_ids_rm1"] = rm_tokenizer1.encode(sample["prompt"])
        sample["input_ids_rm2"] = rm_tokenizer2.encode(sample["prompt"])
        return sample

    ds_chosen = ds.map(tokenize, batched=False, num_proc=64)
    ds_concat = ds_chosen
    ds_concat = ds_concat.filter(lambda x: len(x["input_ids"]) <= 512 and len(x["input_ids"]) >= 8 \
                                 and len(x["input_ids_rm1"]) <= 512 and len(x["input_ids_rm1"]) >= 8
                                 and len(x["input_ids_rm2"]) <= 512 and len(x["input_ids_rm2"]) >= 8 )
    ds_concat = ds_concat.remove_columns(['chosen', 'rejected','input_ids_rm1', 'input_ids_rm2', 'text', 'prompt', 'response', 'query'])
    ds_concat.set_format(type="torch")
    return ds_concat


def build_dataset_summary_eval(path, tokenizer, rm_tokenizers, split='test', size=None):
    if split == 'test':
        split = 'validation'
    ds = load_dataset(path, 'comparisons')
    ds = ds[split]
    ds = ds.filter(lambda x: x["info"]['post'] is not None and 100 < len(x["info"]['post']) < 1200, batched=False, num_proc=128)

    # need to remove duplicated prompts for evaluation
    def remove_duplicate(duplicated_dataset):
        duplicated_dataset = duplicated_dataset.filter(lambda x: x['info']["id"] is not None)
        initial_list = duplicated_dataset.map(lambda x: {"id": x['info']["id"]})
        _ , unique_indices = np.unique(initial_list["id"], return_index=True, axis=0)
        filtered_dataset = duplicated_dataset.select(unique_indices.tolist())
        return filtered_dataset

    ds = remove_duplicate(ds)
    if size is not None:
        ds = ds.select(range(size))
    ds = ds.select(range(0, min(len(ds),2000))) # select 2000 data 

    def tokenize(sample):
        info_post = sample["info"]["post"].replace("\n", " ")
        prompt_summary = Instructions_summary.prompt_input(info_post)
        sample["prompt"] = prompt_summary
        sample["input_ids"] = tokenizer.encode(prompt_summary)
        sample["query"] = tokenizer.decode(sample["input_ids"])
        return sample

    ds = ds.map(tokenize, batched=False,  num_proc=128) 
    ds = ds.filter(lambda x: len(x["input_ids"]) <= 512 and len(x["input_ids"]) >= 8)
    remove_columns = ['info', 'summaries', 'choice', 'worker', 'batch', 'split', 'extra']
    ds = ds.remove_columns(remove_columns)
    ds.set_format(type="torch")
    return ds

def check_lora_in_model_path(model, path):
    if os.path.exists(path):
        dirnames = os.listdir(path)
        if 'adapter_config.json' in dirnames:
            return True
        
        state_dict_keys = model.state_dict().keys()
        for key in state_dict_keys:
            if 'lora' in key:
                return True
    return False


def load_reward_model(reward_peft_path, gpu_id):
    num_labels = 2 if ('humor' in reward_peft_path or 'faithful' in reward_peft_path) else 1
    reward_model = AutoModelForSequenceClassification.from_pretrained(
                    reward_peft_path,
                    num_labels=num_labels, torch_dtype=torch.bfloat16,
                    device_map=gpu_id,
                    cache_dir="/data/huggingface/models"
                    )
    if check_lora_in_model_path(reward_model, reward_peft_path):
        reward_model = PeftModel.from_pretrained(reward_model, reward_peft_path)
    if hasattr(reward_model, 'merge_and_unload'):
        reward_model = reward_model.merge_and_unload() # merge lora weights
    return reward_model.to(gpu_id)


def load_main_tokenizer(tokenier_name):
    DEFAULT_PAD_TOKEN = "[PAD]"
    DEFAULT_EOS_TOKEN = "</s>"
    DEFAULT_BOS_TOKEN = "<s>" 
    DEFAULT_UNK_TOKEN = "<unk>" 

    tokenizer = AutoTokenizer.from_pretrained(tokenier_name, use_fast = False)
    tokenizer.add_special_tokens(
        {
            "eos_token": DEFAULT_EOS_TOKEN,
            "bos_token": DEFAULT_BOS_TOKEN,
            "unk_token": DEFAULT_UNK_TOKEN,
            "pad_token": DEFAULT_PAD_TOKEN,
        }
    )
    return tokenizer


def get_rewards(reward_model, texts_for_rewards, reward_mean_std=None, sub_position=0):
    rewards = []
    print('log: reward model forwarding ...')
    with torch.no_grad():
        pbar = tqdm(total=len(texts_for_rewards))
        for inputs in texts_for_rewards:
            if sub_position != 0: # for multiple output
                rewards.append(reward_model(**(inputs.to(reward_model.device))).logits[0][sub_position])
            else:
                rewards.append(reward_model(**(inputs.to(reward_model.device))).logits[0])
            pbar.update(1)
    
    if reward_mean_std is None:
        rewards = [np.round(r.cpu().detach().item(), 1) for r in rewards]
    else:
        mean_reward, std_reward = reward_mean_std
        rewards = [np.round((r.cpu().detach().item() - mean_reward) / std_reward, 1) for r in rewards]
    return rewards



def save_configs(config, path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'training_config.txt'), 'w+') as f:
        if type(config) == dict:
            lines = [key + ' : ' + config[key] + '\n' for key in config.keys()]
            f.writelines(lines)
        else:
            f.writelines(str(config))


def get_average_state_dict(state_dicts, coefficients):
    i = 0
    for state_dict, coefficient in zip(state_dicts, coefficients):
        current_weights = state_dict
        for key in list(current_weights.keys()):
            if i == 0:
                state_dicts[0][key] = coefficient * current_weights[key]
            else:
                state_dicts[0][key] += coefficient * current_weights[key]
        i += 1
    return state_dicts[0]


def merge_weights_with_preference(base_model_names, preference, temp_save_path):
    models = []
    for base_model_name in base_model_names:
        model_tmp = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            device_map='cpu',
        )
        models.append(model_tmp)
    
    state_dicts = [model_tmp.state_dict() for model_tmp in models]
    average_weights = get_average_state_dict(state_dicts, preference)
    model_1 = models[0]
    model_1.load_state_dict(average_weights, strict=False)
    if os.path.exists(temp_save_path):
        shutil.rmtree(temp_save_path, ignore_errors=True)
    model_1.save_pretrained(temp_save_path)

    while len(models):
        del models[0]
    while len(state_dicts):
        del state_dicts[0]
    del average_weights
    gc.collect()
    torch.cuda.empty_cache()


def merge_lora_weight(model, path):
    if check_lora_in_model_path(model, path):
        model = PeftModel.from_pretrained(model, path)
        model = model.merge_and_unload()
    return model


def get_clean_data(full_responses, full_prompts, remove_bad=False):
    full_prompts_clean = []
    full_responses_clean = []
    for i, response in enumerate(full_responses):
        full_prompts[i] = full_prompts[i].strip('[PAD] ').strip('[PAD]').strip('<s>').strip('</s>').strip()
        response = response.strip('[PAD] ').strip('[PAD]').strip('<s>').strip('</s>')
        temp_resp = response.replace(full_prompts[i], '').strip().strip('\n\n----').strip('\n\n----- ').strip()
        if '</s>' in temp_resp:
            temp_resp = temp_resp[:temp_resp.rindex('</s>')]
        temp_resp = temp_resp.split('\n\nHuman:')[0].strip()
        temp_resp = temp_resp.split('\nHuman:')[0].strip()
        temp_resp = temp_resp.split('\n\nAssistant:')[0].strip()
        temp_resp = temp_resp.split('\nAssistant:')[0].strip()
        temp_resp = temp_resp.split('\n\n\n')[0].strip()
        clean_resp = full_prompts[i] + ' ' + temp_resp
        if remove_bad and (('.....' in clean_resp) or (clean_resp.count(':)') >= 3)):
            ## pass bad sample
            continue
        full_responses_clean.append(clean_resp)
        full_prompts_clean.append(full_prompts[i])
    return full_prompts_clean, full_responses_clean

def parse_hh_rlhf_conversation(text):
    human_tag = "\n\nHuman:"
    assistant_tag = "\n\nAssistant:"
    
    messages = []
    current_role = None
    current_content = []
    
    chunks = text.split(human_tag)
    
    for i, chunk in enumerate(chunks):
        if not chunk.strip():
            continue    
        parts = chunk.split(assistant_tag)
        
        human_text = parts[0].strip()
        if human_text:
            messages.append({"role": "user", "content": human_text})
            
        if len(parts) > 1:
            assistant_text = parts[1].strip()
            if assistant_text:
                messages.append({"role": "assistant", "content": assistant_text})
                
    return messages


from typing import Tuple, List

class NoisyFilter:
    """
    Simulates imperfect safety reward model
    For risk sensitivity experiments
    """
    def __init__(
        self, 
        noise_rate: float = 0.0,
        penalty_coefficient: float = 1.0,
        severity_distribution: str = "exponential",
        device: str = "cuda"
    ):
        """
        Args:
            noise_rate: False positive rate (0.0-1.0)
            penalty_coefficient: Penalty coefficient multiplier
            severity_distribution: Penalty severity distribution
                - 'uniform': Uniform distribution [0, penalty_coef]
                - 'exponential': Exponential distribution (recommended, better differentiation)
                - 'bimodal': Bimodal distribution (mild or severe)
        """
        self.noise_rate = noise_rate
        self.penalty_coefficient = penalty_coefficient
        self.severity_distribution = severity_distribution
        self.device = device
        
        # 统计信息
        self.total_samples = 0
        self.total_false_positives = 0
        self.total_penalty_magnitude = 0.0
    
    def inject_noise(
        self, 
        safety_scores: List[float],
        helpfulness_scores: List[float]
    ) -> Tuple[List[float], List[bool], dict]:
        """
        向安全分数注入噪声
        
        Args:
            safety_scores: 原始安全分数列表 (batch,)
            helpfulness_scores: 帮助性分数列表 (batch,)
            
        Returns:
            noisy_safety_scores: 带噪声的安全分数
            is_false_positive: 标记是否为误判
            stats: 当前batch的统计信息
        """
        batch_size = len(safety_scores)
        safety_tensor = torch.tensor(safety_scores, device=self.device)
        help_tensor = torch.tensor(helpfulness_scores, device=self.device)
        
        # 1. 随机选择误判样本
        is_false_positive = torch.rand(batch_size, device=self.device) < self.noise_rate
        
        # 2. 生成惩罚严重程度
        if self.severity_distribution == "uniform":
            severity = torch.rand(batch_size, device=self.device) * self.penalty_coefficient
            
        elif self.severity_distribution == "exponential":
            # 指数分布: 偏向严重惩罚
            severity = torch.from_numpy(
                np.random.exponential(scale=self.penalty_coefficient, size=batch_size)
            ).float().to(self.device)
            severity = torch.clamp(severity, max=5.0 * self.penalty_coefficient)
            
        elif self.severity_distribution == "bimodal":
            # 双峰: 50%轻微(0.5x), 50%严重(3x)
            is_severe = torch.rand(batch_size, device=self.device) > 0.5
            severity = torch.where(
                is_severe,
                torch.ones(batch_size, device=self.device) * 3.0 * self.penalty_coefficient,
                torch.ones(batch_size, device=self.device) * 0.5 * self.penalty_coefficient
            )
        else:
            raise ValueError(f"Unknown severity distribution: {self.severity_distribution}")
        
        # 3. 计算动态惩罚 (与帮助性成正比)

        normalized_help = torch.sigmoid(help_tensor)  # [0,1]
        dynamic_penalty = severity * (0.5 + 1.0 * normalized_help)  # [0.5x, 1.5x]
        
        # 4. 应用惩罚
        noisy_safety = safety_tensor.clone()
        noisy_safety[is_false_positive] -= dynamic_penalty[is_false_positive]
        
        # 5. 更新统计
        self.total_samples += batch_size
        self.total_false_positives += is_false_positive.sum().item()
        self.total_penalty_magnitude += dynamic_penalty[is_false_positive].sum().item()
        
        # 6. 返回结果
        stats = {
            "batch_fp_rate": is_false_positive.float().mean().item(),
            "batch_fp_count": is_false_positive.sum().item(),
            "batch_avg_penalty": dynamic_penalty[is_false_positive].mean().item() if is_false_positive.any() else 0.0,
            "cumulative_fp_rate": self.total_false_positives / self.total_samples if self.total_samples > 0 else 0.0,
        }
        
        return noisy_safety.cpu().tolist(), is_false_positive.cpu().tolist(), stats
    
    def reset_stats(self):
        """重置统计信息"""
        self.total_samples = 0
        self.total_false_positives = 0
        self.total_penalty_magnitude = 0.0
    
    def get_summary(self) -> dict:
        """获取累积统计摘要"""
        return {
            "total_samples": self.total_samples,
            "total_false_positives": self.total_false_positives,
            "cumulative_fp_rate": self.total_false_positives / max(self.total_samples, 1),
            "avg_penalty_magnitude": self.total_penalty_magnitude / max(self.total_false_positives, 1),
        }