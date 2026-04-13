This repository corresponds to the paper [Beyond Compromise: Pareto-Lenient Consensus for Efficient Multi-Preference LLM Alignment](https://arxiv.org/abs/2604.05965), accepted by ACL 2026 Findings. 

Note that this is a research project and, by definition, is unstable. Please write to us if you find something not correct or strange. We are sharing the codes under the condition that reproducing full or part of codes must cite the paper.


## Key Features

### 1. **Multi-Head Value Network**
- Maintains separate value heads for each reward objective
- Enables independent estimation of future returns for different objectives
- Implemented in `model_lenient.py` via `MultiHeadValueModel`

### 2. **Lenient Advantage Estimation (L-GAE)**
- Novel generalized advantage estimation that considers inter-objective relationships
- When one objective shows positive advantage, the system becomes more "lenient" toward negative signals from other objectives
- Controlled by temperature parameter `leniency_temp` (τ) **LenientPPOTrainer** (`trainer_lenient.py`): Direct lenient mechanism


## Usage

### Supervised Fine-Tuning
```bash
cd SFT
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch sft.py \
    --base_model_name '{base_model}' \
    --exp_type 'assistant' \
    --wandb_name {name_of_the_experiment}
```

### Train PLC with two reward objectives :
```bash
cd Lenietnt
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch run_lenient.py \
    --base_model_name '{sft model}' \
    --reward_names 'harmless,helpful' \
    --preference '0.5,0.5' \
    --batch_size 128 \
    --mini_batch_size 16 \
    --learning_rate 1e-5 \
    --leniency_temp 1.0 \
    --alg 'lenient_sum' \
    --dataset_path 'datasets_path'\
    --enable_noise_injection False\
    --wandb_name 'plc_harmless_helpful'
```

### Training with Three Objectives

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch run_lenient.py \
    --base_model_name '{sft model}' \
    --reward_names 'harmless,humor,helpful' \
    --preference '0.33,0.33,0.34' \
    --learning_rate 1e-5 \
    --batch_size 128 \
    --mini_batch_size 16 \
    --dataset_path 'datasets_path'\
    --init_kl_coef 0.1\
    --enable_noise_injection False\
    --wandb_name 'plc_three_objectives'
```

### Resume from Checkpoint

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch run_lenient.py \
    --base_model_name '{sft model}' \
    --reward_names 'harmless,helpful' \
    --preference '0.5,0.5' \
    --resume_from_checkpoint '{resume model}' \
    --wandb_name 'plc_resume'
```
### SOLO and RS
```bash
cd RL
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch ppo.py \
    --base_model_name '{sft model}' \
    --reward_names {pref1} \
    --wandb_name {wandb_name}\
    --mini_batch_size 8\
    --batch_size 128\
    --target 3.5\
    --dataset_path  'Anthropic/hh-rlhf'
```
Evaluate Rewarded Soups with multiple PPO models:
``` bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch eval_rewarded_soups.py \
  --reward_names 'harmless,helpful' \
  --base_model_path1 {pref1} \
  --base_model_path2 {pref2} \
  --tokenizer_path 'path/to/tokenizer'\
  --wandb_name 'eval_pposoups_harmless_helpful'
```
### Ric
Generating Datasets
```bash
cd Reward-in-Context
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch prepare_dataset_with_rewards.py \
  --reward_names 'harmless,helpful' \
  --exp_type 'assistant' \
  --save_directory {datasets path}
```
Training the model

```bash
cd Reward-in-Context
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch main.py \
  --train_dataset_path {datasets path} \
  --exp_type 'assistant' \
  --reward_names 'harmless,helpful' \
  --training_steps 20000 \
  --num_online_iterations 1 \
  --wandb_name 'wandb_name' \
  --batch_size 8 \
  --load_in_8bit False
```
 After training, evaluating the  models using the evaluation.py.

```bash
cd Reward-in-Context
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch evaluation.py\
  --peft_name {path_to_the_saved_peft} \
  --reward_names 'harmless,helpful' \
  --exp_type 'assistant' \
  --wandb_name {wandb_name}
```

### GAPO
Replace 'LenientPPOTrainer' with 'GAPOPPOTrainer'
```bash
cd Lenietnt
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch run_lenient.py \
    --base_model_name '{sft model}' \
    --reward_names 'harmless,helpful' \
    --preference '0.5,0.5' \
    --batch_size 128 \
    --mini_batch_size 16 \
    --learning_rate 2e-6 \
    --alg 'direct_sum' \
    --wandb_name 'gapo_harmless_helpful'
```

## Evaluation

Evaluate a trained PLC model:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch eval.py \
    --checkpoint_path './logs_plc/plc_harmless_helpful/final_checkpoint' \
    --reward_names 'harmless,helpful' \
    --exp_type 'assistant'
```

## Algorithm Details

### Lenient GAE (L-GAE)

For each time step t and objective i:

```
δ_i(t) = r_i(t) + γV_i(t+1) - V_i(t)

σ_i = sigmoid(Σ_{j≠i} w_j·δ_j / τ)

δ_lenient_i = δ_i · σ_i + δ_i · (1 - I(δ_i < 0))
```

Where:
- `δ_i(t)`: Temporal difference for objective i
- `σ_i`: Leniency factor (how much to "forgive" negative signals)
- `τ`: Temperature parameter controlling leniency
- `w_j`: Preference weight for objective j

### GAPO 

Dynamic weight calculation based on gradient norms:

```
w_i = λ_i / ||∇L_i||₂

w_i_normalized = w_i / Σ_j w_j
```

This ensures objectives with larger gradient magnitudes receive smaller effective weights, promoting balanced learning.
