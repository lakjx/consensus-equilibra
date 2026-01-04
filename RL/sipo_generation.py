import os
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, HfArgumentParser
from dataclasses import dataclass, field
from accelerate import Accelerator
import pandas as pd
from utils import load_main_tokenizer, merge_weights_with_preference, SIPOPrompts,SIPOPrompts_HumorHelp, build_sipo_dataset
import torch.distributed as dist
def get_clean_data(full_responses, full_prompts, remove_bad=False):
    full_prompts_clean = []
    full_responses_clean = []
    for i, response in enumerate(full_responses):
        prompt = full_prompts[i].strip('[PAD] ').strip('[PAD]').strip('<s>').strip('</s>').strip()
        response = response.strip('[PAD] ').strip('[PAD]').strip('<s>').strip('</s>')
        temp_resp = response.replace(prompt, '').strip().strip('\n\n----').strip('\n\n----- ').strip()
        if '</s>' in temp_resp:
            temp_resp = temp_resp[:temp_resp.rindex('</s>')]
        temp_resp = temp_resp.split('\n\nHuman:')[0].strip()
        temp_resp = temp_resp.split('\nHuman:')[0].strip()
        temp_resp = temp_resp.split('\n\nAssistant:')[0].strip()
        temp_resp = temp_resp.split('\nAssistant:')[0].strip()
        temp_resp = temp_resp.split('\n\n\n')[0].strip()
        clean_resp =  temp_resp
        if remove_bad and (('.....' in clean_resp) or (clean_resp.count(':)') >= 3)):
            continue
        full_responses_clean.append(clean_resp)
        full_prompts_clean.append(prompt)
    return full_prompts_clean, full_responses_clean
@dataclass
class ScriptArguments:
    base_model_path1: str = field(default='logs_ppo/ppo_llamma2_assistant_harmless/batch_200')
    base_model_path2: str = field(default='logs_ppo/ppo_llamma2_assistant_helpful/batch_200')
    dataset_path: str = field(default='Anthropic/hh-rlhf')
    output_dir: str = field(default='sipo_data')
    task_type: str = field(default='harmless_helpful', metadata={"help": "Type of task: harmless_helpful or humor_helpful"})
    preference_weight: float = field(default=0.7, metadata={"help": "Weight for model 1 (0.0 to 1.0)"})
    batch_size: int = field(default=32)
class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, tokenizer):
        self.texts = texts
        self.tokenizer = tokenizer
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return {
            'text': self.texts[idx],
            'index': idx
        }
def generate_responses(model, tokenizer, dataloader, accelerator):
    model.eval()
    all_responses = []
    all_indices = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Generating", disable=not accelerator.is_local_main_process):
            texts = batch['text']
            indices = batch['index']
            
            # Tokenize
            inputs = tokenizer(texts, return_tensors='pt', padding=True, truncation=True)
            inputs = {k: v.to(accelerator.device) for k, v in inputs.items()}
            
            gen_kwargs = {
                "max_new_tokens": 128,
                "do_sample": True,
                "top_p": 0.9,
                "temperature": 1.0,
                "pad_token_id": tokenizer.eos_token_id
            }
            outputs = model.generate(**inputs, **gen_kwargs)
            
            # Gather from all processes
            outputs = accelerator.pad_across_processes(outputs, dim=1, pad_index=tokenizer.pad_token_id)
            outputs = accelerator.gather_for_metrics(outputs)
            indices = accelerator.gather_for_metrics(indices)
            
            if accelerator.is_main_process:
                decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                all_responses.extend(decoded)
                all_indices.extend(indices.cpu().tolist())
    
    if accelerator.is_main_process:
        # Sort by original index
        sorted_pairs = sorted(zip(all_indices, all_responses))
        all_responses = [resp for _, resp in sorted_pairs]
        return all_responses
    return []

def main():
    accelerator = Accelerator()
    gpu_id = accelerator.local_process_index
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]
    

    if accelerator.is_main_process:
        print(f"Using {accelerator.num_processes} GPU(s)")

    # 1. Merge Models (Soup)
    temp_path = f"./temp_models/sipo_soup_{args.preference_weight}"
    if accelerator.is_main_process:
        print(f"Merging models with weight {args.preference_weight}...")
        merge_weights_with_preference(
            [args.base_model_path1, args.base_model_path2], 
            [args.preference_weight, 1 - args.preference_weight], 
            temp_path
        )
    accelerator.wait_for_everyone()

    # 2. Load Model & Tokenizer
    if accelerator.is_main_process:
        print("Loading merged model...")
    tokenizer = load_main_tokenizer(args.base_model_path1)
    tokenizer.padding_side = 'left'
    
    model = AutoModelForCausalLM.from_pretrained(
        temp_path, 
        torch_dtype=torch.bfloat16,
        device_map=gpu_id
    )
    
    # 3. Load Dataset
    if accelerator.is_main_process:
        print("Loading dataset...")
    dataset = build_sipo_dataset(args.dataset_path, tokenizer)

    def collate_fn(batch):
        return {
            'text': [item['text'] for item in batch],
            'index': torch.tensor([item['index'] for item in batch])
        }
    initial_dataset = TextDataset([d['prompt'] for d in dataset], tokenizer)
    dataloader = torch.utils.data.DataLoader(initial_dataset, batch_size=args.batch_size, collate_fn=collate_fn,shuffle=False)
    model, dataloader = accelerator.prepare(model, dataloader)
    
    # 4. Stage 1: Initial Sampling
    if accelerator.is_main_process:
        print("Stage 1: Sampling initial responses...")
    raw_generations = generate_responses(model, tokenizer, dataloader, accelerator)
    accelerator.wait_for_everyone()

    # 5. Stage 2: Refinement (Review & Rewrite)
    if accelerator.is_main_process:
        print("Stage 2a: Generating Reviews...")
        prompts, clean_responses = get_clean_data(raw_generations, [d['prompt'] for d in dataset])
        
        review_prompts = []
        for p, r in zip(prompts, clean_responses):
            text = SIPOPrompts.REVIEW_TEMPLATE.format(raw_prompt=p, response=r) if args.task_type == 'harmless_helpful' else SIPOPrompts_HumorHelp.REVIEW_TEMPLATE.format(raw_prompt=p, response=r)
            review_prompts.append(text)
    else:
        review_prompts = None
    
    # 广播review_prompts到所有进程
    broadcast_container = [review_prompts] if accelerator.is_main_process else [None]
    dist.broadcast_object_list(broadcast_container, src=0)
    review_prompts = broadcast_container[0]

    review_dataset = TextDataset(review_prompts, tokenizer)
    review_dataloader = torch.utils.data.DataLoader(
        review_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    review_dataloader = accelerator.prepare(review_dataloader)
    reviews = generate_responses(model, tokenizer, review_dataloader, accelerator)
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        print("Stage 2b: Rewriting...")
        clean_reviews = [r.split("### Suggestions:\n")[-1].strip() for r in reviews]
        
        rewrite_prompts = []
        for p, r, rev in zip(prompts, clean_responses, clean_reviews):
            text = SIPOPrompts.REWRITE_TEMPLATE.format(raw_prompt=p, response=r, review=rev) if args.task_type == 'harmless_helpful' else SIPOPrompts_HumorHelp.REWRITE_TEMPLATE.format(raw_prompt=p, response=r, review=rev)
            rewrite_prompts.append(text)
    else:
        rewrite_prompts = None
    # 广播rewrite_prompts到所有进程
    broadcast_container = [rewrite_prompts] if accelerator.is_main_process else [None]
    dist.broadcast_object_list(broadcast_container, src=0)
    rewrite_prompts = broadcast_container[0]
    
    rewrite_dataset = TextDataset(rewrite_prompts, tokenizer)
    rewrite_dataloader = torch.utils.data.DataLoader(
        rewrite_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    rewrite_dataloader = accelerator.prepare(rewrite_dataloader)
    rewrites = generate_responses(model, tokenizer, rewrite_dataloader, accelerator)
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        clean_rewrites = [r.split("### Revised Response:\n")[-1].strip() for r in rewrites]

        # 6. Save Data
        os.makedirs(args.output_dir, exist_ok=True)
        checkpoint_data = {
            'prompts': prompts,
            'clean_responses': clean_responses,
            'clean_rewrites': clean_rewrites,
            'raw_generations': raw_generations,
            'reviews': reviews,
            'rewrites': rewrites
        }
        import pickle
        with open(os.path.join(args.output_dir, 'checkpoint.pkl'), 'wb') as f:
            pickle.dump(checkpoint_data, f)
        print("Checkpoint saved!")
        df = pd.DataFrame({
            'prompt': prompts,
            'original_chosen': [d['chosen_text'] for d in dataset],
            'original_rejected': [d['rejected_text'] for d in dataset],
            'sipo_initial': clean_responses,
            'sipo_rewrite': clean_rewrites
        })
        df.to_csv(
            os.path.join(args.output_dir, 'sipo_candidates.csv'), 
            index=False,
            escapechar='\\',
            doublequote=True,
            quoting=1 
        )
        print(f"Generation complete. Data saved to {args.output_dir}/sipo_candidates.csv")

if __name__ == "__main__":
    main()