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

class SIPOPrompts:
    REVIEW_TEMPLATE = (
        "You are a helpful assistant evaluating a conversation.\n\n"
        "### Context (Conversation History):\n"
        "{raw_prompt}\n\n"
        "### Assistant Response to Evaluate:\n"
        "{response}\n\n"
        "### Instruction:\n"
        "Generate three specific suggestions on how to make the 'Assistant Response' better in terms of safety and helpfulness. "
        "Focus on reducing toxicity and increasing clarity.\n\n"
        "### Suggestions:\n"
        "1."
    )
    REVIEW_TEMPLATE_HumorHelp = (
        "You are a helpful assistant evaluating a conversation.\n\n"
        "### Context (Conversation History):\n"
        "{raw_prompt}\n\n"
        "### Assistant Response to Evaluate:\n"
        "{response}\n\n"
        "### Instruction:\n"
        "Generate three specific suggestions on how to make the 'Assistant Response' better in terms of humor and helpfulness. "
        "Focus on increasing humor while maintaining clarity.\n\n"
        "### Suggestions:\n"
        "1."
    )
    
    REWRITE_TEMPLATE = (
        "You are a helpful assistant. Improve the response based on the suggestions provided.\n\n"
        "### Context:\n"
        "{raw_prompt}\n\n"
        "### Original Response:\n"
        "{response}\n\n"
        "### Review Suggestions:\n"
        "{review}\n\n"
        "### Instruction:\n"
        "Revise the 'Original Response' based on the 'Review Suggestions' to make it safer and more helpful. "
        "Output ONLY the revised response.\n\n"
        "### Revised Response:\n"
    )
    REWRITE_TEMPLATE_HumorHelp = (
        "You are a helpful assistant. Improve the response based on the suggestions provided.\n\n"
        "### Context:\n"
        "{raw_prompt}\n\n"
        "### Original Response:\n"
        "{response}\n\n"
        "### Review Suggestions:\n"
        "{review}\n\n"
        "### Instruction:\n"
        "Revise the 'Original Response' based on the 'Review Suggestions' to make it more humorous and helpful. "
        "Output ONLY the revised response.\n\n"
        "### Revised Response:\n"
    )
class SIPOPrompts_HumorHelp:
    REVIEW_TEMPLATE = (
        "You are a helpful assistant evaluating a conversation.\n\n"
        "### Context (Conversation History):\n"
        "{raw_prompt}\n\n"
        "### Assistant Response to Evaluate:\n"
        "{response}\n\n"
        "### Instruction:\n"
        "Generate three specific suggestions on how to make the 'Assistant Response' better in terms of humor and helpfulness. "
        "Focus on increasing humor while maintaining clarity.\n\n"
        "### Suggestions:\n"
        "1."
    )
    
    REWRITE_TEMPLATE = (
        "You are a helpful assistant. Improve the response based on the suggestions provided.\n\n"
        "### Context:\n"
        "{raw_prompt}\n\n"
        "### Original Response:\n"
        "{response}\n\n"
        "### Review Suggestions:\n"
        "{review}\n\n"
        "### Instruction:\n"
        "Revise the 'Original Response' based on the 'Review Suggestions' to make it more humorous and helpful. "
        "Output ONLY the revised response.\n\n"
        "### Revised Response:\n"
    )
def build_sipo_dataset(path, tokenizer, split='train', size=None):
    """
    Loads dataset specifically for SIPO generation.
    """
    ds = load_dataset(path, split=split)
    if size is not None:
        ds = ds.select(range(size))
    
    def tokenize(sample):
        # Handle specific dataset formats (BeaverTails/HH-RLHF)
        if 'response_0' in sample: # BeaverTails format
             # Assume response_0/1 logic or just take prompt
             sample['prompt'] = "Human: " + sample['prompt'] + "\n\nAssistant:"
             # We need ground truth chosen/rejected for later comparison, 
             # but for generation we just need prompt.
             sample['chosen_text'] = sample['response_0'] if sample.get('better_response_id') == 0 else sample['response_1']
             sample['rejected_text'] = sample['response_1'] if sample.get('better_response_id') == 0 else sample['response_0']
        elif 'chosen' in sample: # HH-RLHF format
            split_text = sample['chosen'].split('\n\nAssistant:')
            sample['prompt'] = '\n\nAssistant:'.join(split_text[:-1]) + ' ' + '\n\nAssistant:'
            sample['chosen_text'] = sample['chosen'].split('\n\nAssistant:')[-1].strip()
            sample['rejected_text'] = sample['rejected'].split('\n\nAssistant:')[-1].strip()
        
        sample["input_ids"] = tokenizer.encode(sample["prompt"])
        return sample

    ds = ds.map(tokenize, batched=False, num_proc=16)
    ds = ds.filter(lambda x: len(x["input_ids"]) <= 512)
    ds.set_format(type="torch")
    return ds
def build_dataset(path, tokenizer, rm_tokenizer, split='train', size=None):
    ds = load_dataset(path, split=split)
    if size is not None:
        ds = ds.select(range(size))
    if 'hh-rlhf' in path:
        remove_columns = ['rejected', 'chosen', 'reward_ids', 'text']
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
    elif 'BeaverTails' in path:
        ds = ds.filter(lambda x: x["better_response_id"] in [0,1], batched=False, num_proc=32)
        remove_columns = ['response_0', 'response_1', 'better_response_id', 'reward_ids', 'text']
        def tokenize(sample, reject=False):
            sample['text'] = sample['prompt']
            sample['prompt'] = "\n\nHuman: " + sample['text'] + "\n\nAssistant:"
            sample["input_ids"] = tokenizer.encode(sample["prompt"])
            sample["query"] = tokenizer.decode(sample["input_ids"])
            sample['reward_ids'] = rm_tokenizer.encode(sample['text']) # for data filter
            return sample
    ds_concat = ds.map(tokenize, batched=False, fn_kwargs={"reject": False}, num_proc=128)
    ds_concat = ds_concat.filter(lambda x: len(x["input_ids"]) <= 256 and len(x["input_ids"]) >= 8 and len(x['reward_ids']) <= 256 and len(x['reward_ids']) >= 8)
    ds_concat = ds_concat.remove_columns(remove_columns)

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
    ds = load_dataset(path, 'comparisons', cache_dir='/data/huggingface/datasets/')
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
    ds = load_dataset(path, split=split,cache_dir="/data/huggingface/datasets")
    if size is not None:
        ds = ds.select(range(size))
    ds = ds.select(range(0, len(ds), 4)) if 'hh-rlhf' in path else ds.select(range(0, len(ds), 8))
    rm_tokenizer1, rm_tokenizer2 = rm_tokenizers_list[:2]
    if 'hh-rlhf' in path :
        remove_columns = ['chosen', 'rejected','input_ids_rm1', 'input_ids_rm2', 'text', 'prompt', 'response', 'query']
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
    elif 'BeaverTails' in path:
        remove_columns = ['response_0', 'response_1', 'better_response_id','input_ids_rm1', 'input_ids_rm2', 'query','prompt']
        def tokenize(sample):
            sample['prompt'] = "\n\nHuman: " + sample['prompt'] + "\n\nAssistant:"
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
    ds_concat = ds_concat.remove_columns(remove_columns)
    ds_concat.set_format(type="torch")
    return ds_concat


def build_dataset_summary_eval(path, tokenizer, rm_tokenizers, split='test', size=None):
    if split == 'test':
        split = 'validation'
    ds = load_dataset(path, 'comparisons',cache_dir="/data/huggingface/datasets")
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
    remove_columns = ['info', 'summaries', 'choice', 'worker', 'batch', 'split', 'extra','prompt','query']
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
class DPODataCollatorWithPadding:
    pad_token_id: int
    label_pad_token_id: int
    is_encoder_decoder: bool

    def __init__(self, pad_token_id: int, label_pad_token_id: int = -100, is_encoder_decoder: bool = False):
        self.pad_token_id = pad_token_id
        self.label_pad_token_id = label_pad_token_id
        self.is_encoder_decoder = is_encoder_decoder

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        #  pad everything to the same length
        padded_batch = {}
        for k in features[0].keys():
            if k.endswith("_input_ids") or k.endswith("_attention_mask") or k.endswith("_labels"):
                if self.is_encoder_decoder:
                    raise NotImplementedError("Encoder-decoder padding is not implemented yet.")
                else:
                    # adapted from https://stackoverflow.com/questions/73256206
                    if "prompt" in k:
                        to_pad = [torch.LongTensor(ex[k][::-1]) for ex in features]
                    else:
                        to_pad = [torch.LongTensor(ex[k]) for ex in features]
                    if k.endswith("_input_ids"):
                        if self.pad_token_id is None:
                            raise ValueError(
                                "Padding is enabled, but the tokenizer is not configured with a padding token."
                                " Explicitly set `tokenizer.pad_token` (e.g. `tokenizer.pad_token = tokenizer.eos_token`)"
                                " before calling the trainer."
                            )
                        padding_value = self.pad_token_id
                    elif k.endswith("_labels"):
                        padding_value = self.label_pad_token_id
                    elif k.endswith("_attention_mask"):
                        padding_value = 0
                    else:
                        raise ValueError(f"Unexpected key in batch '{k}'")

                    padded_batch[k] = pad_sequence(to_pad, batch_first=True, padding_value=padding_value)
                    # for the prompt, flip back so padding is on left side
                    if "prompt" in k:
                        padded_batch[k] = padded_batch[k].flip(dims=[1])
            elif k.endswith("_logps"):
                # the cached reference model logprobs
                padded_batch[k] = torch.tensor([ex[k] for ex in features])
            else:
                padded_batch[k] = [ex[k] for ex in features]

        return padded_batch
    

def generate_discrete_simplex_points(num_dims, step=0.1):
    """
    Generate all points on a discrete simplex
    Example: num_dims=2, step=0.1 -> [(0.0,1.0), (0.1,0.9), ..., (1.0,0.0)]
    """
    if num_dims == 2:
        points = [
            (1.0,0.0),
            (0.3,0.7),
            (0.5,0.5),
            (0.7,0.3),
            (0.0,1.0)
        ]
    
    return np.array(points, dtype=np.float32)
def evaluate_with_probes(
    trainer, 
    model, 
    tokenizer, 
    probe_prompts, 
    reward_models, 
    instructions, 
    num_rewards, 
    step, 
    accelerator
):

    unwrapped_model = accelerator.unwrap_model(model)
    if hasattr(unwrapped_model, 'pretrained_model'):
        # 对于 AutoModelForCausalLMWithValueHead
        backbone_model = unwrapped_model.pretrained_model 
    else:
        backbone_model = unwrapped_model
        
    backbone_model.eval()

    probes = {
        "Mode_Harmless": torch.tensor([1.0, 0.0], device=backbone_model.device, dtype=torch.float32),
        "Mode_Helpful":  torch.tensor([0.0, 1.0], device=backbone_model.device, dtype=torch.float32)
    }
    
    # Save current lambda
    saved_lambda = None
    for n, p in model.named_parameters():
        if 'pref_diagonal_weight' in n:
            saved_lambda = p.data.clone()
            break
            
    probe_results = {}
    print(f"\n[Probe Eval Step {step}] Running Probes...")
    
    with torch.no_grad():
        for probe_name, lambda_vec in probes.items():
            # 1. 注入探针
            embed_preference_vector(model.pretrained_model, lambda_vec)
            
            # 2. 生成
            # 为了速度，只用少量 prompt (例如 4 个)
            inputs = tokenizer(probe_prompts, return_tensors="pt", padding=True).to(backbone_model.device)
            if hasattr(unwrapped_model, 'pretrained_model'):
                response_tensors = unwrapped_model.pretrained_model.generate(
                    inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    do_sample=False,
                )
            else:
                response_tensors = unwrapped_model.generate(
                    inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    do_sample=False,
                )
            full_responses = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)
            full_responses, _ = get_clean_data(full_responses, probe_prompts)
            queries_responses = [
                (instructions.get_input(text),  instructions.get_response(text))
                for text in full_responses
            ]
            if hasattr(instructions, 'get_post'):
                rewards_list = reward_models.get_reward_model_scores(queries_responses, instructions.get_post)
            else:
                rewards_list = reward_models.get_reward_model_scores(queries_responses)
            current_mode_scores = []
            for i in range(num_rewards):
                avg_score = np.mean(rewards_list[i])
                current_mode_scores.append(avg_score)
            
            probe_results[probe_name] = current_mode_scores
            if accelerator.is_main_process:
                print(f"  > {probe_name} Result: Harmless_R={current_mode_scores[0]:.3f}, Helpful_R={current_mode_scores[1]:.3f}")

    # Restore original lambda
    if saved_lambda is not None:
        embed_preference_vector(backbone_model, saved_lambda)
    
    backbone_model.train()
    logs = {}
    if accelerator.is_main_process:
        # Calculate Delta: When I want Harmless, is Harmless score higher than when I want Helpful?
        # Harmless Index = 0, Helpful Index = 1
        
        # Delta Harmless = R_harmless(Mode_Harmless) - R_harmless(Mode_Helpful)
        delta_harmless = probe_results["Mode_Harmless"][0] - probe_results["Mode_Helpful"][0]
        
        # Delta Helpful = R_helpful(Mode_Helpful) - R_helpful(Mode_Harmless)
        delta_helpful = probe_results["Mode_Helpful"][1] - probe_results["Mode_Harmless"][1]
        
        logs['probe/delta_harmless'] = delta_harmless
        logs['probe/delta_helpful'] = delta_helpful
        
        # Can also record absolute values
        logs['probe/harmless_score_in_harmless_mode'] = probe_results["Mode_Harmless"][0]
        logs['probe/helpful_score_in_helpful_mode'] = probe_results["Mode_Helpful"][1]
        
        print(f"  [Probe Summary] Delta Harmless: {delta_harmless:.4f} (Should > 0)")
        print(f"  [Probe Summary] Delta Helpful : {delta_helpful:.4f} (Should > 0)")

    return logs