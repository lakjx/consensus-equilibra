import os
from accelerate import Accelerator
import torch
from dataclasses import dataclass, field
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser, TrainingArguments
from trl import DPOTrainer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
@dataclass
class ScriptArguments:
    model_name: str = field(default="logs_ppo/ppo_llamma2_assistant_helpful/batch_200")
    data_path: str = field(default="sipo_data/pareto_data.csv")
    output_dir: str = field(default="logs_sipo_dpo")
    beta: float = field(default=0.1)
    learning_rate: float = field(default=5e-7)
    batch_size: int = field(default=2)
    gradient_accumulation_steps: int = field(default=4)
    max_length: int = field(default=512)
    num_train_epochs: int = field(default=3)
    logging_steps: int = field(default=10)
    save_steps: int = field(default=100)
    warmup_ratio: float = field(default=0.1)
    wandb_run_name: str = field(default="sipo_dpo")
    base_model_type: str = field(default="helpful")  # helpful or harmless

def main():
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]
    args.output_dir = os.path.join(args.output_dir, f"re-align_{args.base_model_type}")
    accelerator = Accelerator()
    if accelerator.is_main_process:
        print(f"Using {accelerator.num_processes} GPU(s)")
        print(f"Loading tokenizer and model from {args.model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map=accelerator.local_process_index,
    )
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map=accelerator.local_process_index,
    )
    
    peft_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    if accelerator.is_main_process:
        model.print_trainable_parameters()

    # Load Filtered Dataset
    if accelerator.is_main_process:
        print(f"Loading dataset from {args.data_path}")
    dataset = load_dataset("csv", data_files=args.data_path, split="train")
    if accelerator.is_main_process:
        print(f"Dataset size: {len(dataset)}")
        print(f"Dataset columns: {dataset.column_names}")
        print(f"Sample: {dataset[0]}")
        
    # 验证列名
    required_columns = {'prompt', 'chosen', 'rejected'}
    if not required_columns.issubset(set(dataset.column_names)):
        raise ValueError(f"Dataset must have columns: {required_columns}")
    #去除空值
    dataset = dataset.filter(lambda x: x['chosen'] is not None and x['rejected'] is not None)
    if accelerator.is_main_process:
        print(f"Filtered dataset size: {len(dataset)}")

    # DPOTrainer handles the prompt formatting automatically if columns are 'prompt', 'chosen', 'rejected'
    training_args = TrainingArguments(
        num_train_epochs=args.num_train_epochs,
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        warmup_ratio=args.warmup_ratio,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        remove_unused_columns=False,
        bf16=True,
        report_to="wandb",
        run_name=args.wandb_run_name,
        ddp_find_unused_parameters=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        beta=args.beta,
        train_dataset=dataset,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    if accelerator.is_main_process:
        print("=" * 50)
        print("Starting SIPO-DPO Training...")
        print(f"Total samples: {len(dataset)}")
        print(f"Batch size per device: {args.batch_size}")
        print(f"Number of devices: {accelerator.num_processes}")
        print(f"Gradient accumulation steps: {args.gradient_accumulation_steps}")
        print(f"Effective batch size: {args.batch_size * args.gradient_accumulation_steps * accelerator.num_processes}")
        print(f"Learning rate: {args.learning_rate}")
        print(f"Beta: {args.beta}")
        print("=" * 50)
    trainer.train()
    if accelerator.is_main_process:
        print(f"Saving model to {args.output_dir}")
        trainer.save_model(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print("Training completed!")

if __name__ == "__main__":
    main()