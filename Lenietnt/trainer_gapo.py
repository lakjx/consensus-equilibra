import torch
import torch.nn.functional as F
import time
from trl import PPOTrainer
from trl.core import (
    WANDB_PADDING,
    PPODecorators,
    clip_by_value,
    entropy_from_logits,
    flatten_dict,
    logprobs_from_logits,
    masked_mean,
    masked_var,
    masked_whiten,
    stats_to_np,
    convert_to_scalar,
    stack_dicts,
)
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import warnings

class GAPOPPOTrainer(PPOTrainer):
    def __init__(self, num_rewards=2, leniency_temp=1.0, alpha=1.0, beta=0.1, reward_weights= None, tot_epochs = None, **kwargs):
        super().__init__(**kwargs)
        self.num_rewards = num_rewards
        self.leniency_temp = leniency_temp #  tau
        # self.alpha = alpha # Optimistic learning rate
        # self.beta = beta   # Pessimistic learning rate
        self.leniency_start_step = 0.85 * len(self.dataloader) * tot_epochs
        if reward_weights is None:
            raise ValueError("Please provide reward_weights for LenientPPOTrainer.")
        self.reward_weights = reward_weights
    def compute_advantages(
        self,
        values: torch.FloatTensor,
        rewards: torch.FloatTensor,
        mask: torch.FloatTensor,
        alg: str = "direct_sum",
        cur_global_step: int = 0,
    ):
        """
        Rewrite GAE computation with lenient mechanism (L-GAE)
        values: (batch, seq_len, num_rewards)
        rewards: (batch, seq_len, num_rewards)
        """
        reward_weights = self.reward_weights
        lastgaelam = 0
        advantages_reversed = []
        gen_len = rewards.shape[-2]
        
        mask_expanded = mask.unsqueeze(-1)
        values = values * mask_expanded
        rewards = rewards * mask_expanded

        if self.config.whiten_rewards:
            num_heads = rewards.shape[-1]
            for i in range(num_heads):
                head_rewards = rewards[..., i] 
                rewards[..., i] = masked_whiten(head_rewards, mask, shift_mean=False)

        # 2. Ensure weights dimension is correct (N,) -> (1, N) for broadcasting
        if reward_weights.dim() == 1:
            reward_weights = reward_weights.unsqueeze(0)

        for t in reversed(range(gen_len)):
            nextvalues = values[:, t + 1] if t < gen_len - 1 else 0.0 # nextvalues:(B, N)
            delta = rewards[:, t] + self.config.gamma * nextvalues - values[:, t] # delta: (B, N)
            
            # # --- Lenient-GAE Core ---
            # # delta >= 0: = delta * sigma + delta = delta * (1 + sigma)
            # # delta < 0:  = delta * sigma + 0     = delta * sigma   
            # weighted_delta = delta * reward_weights # weighted_delta: (B, N)
            # total_weighted_sum = weighted_delta.sum(dim=-1, keepdim=True) #(B, 1)
            # sum_others = total_weighted_sum - weighted_delta

            # sigma_factor = torch.sigmoid(sum_others / self.leniency_temp) # sigma_factor: (B, N)
            # term1 = delta * sigma_factor
            # is_negative = delta < 0
            # term2 = delta.clone()
            # term2[is_negative] = 0.0  # Term 2: delta * (1 - I(delta < 0))
            
            # delta_lenient = term1 + term2
            
            lastgaelam = delta + self.config.gamma * self.config.lam * lastgaelam # (B, N)
            advantages_reversed.append(lastgaelam)

        advantages_per_head = torch.stack(advantages_reversed[::-1]).transpose(0, 1) # (B, T, N)
        
        #  Critic Target 
        returns_per_head = advantages_per_head + values
        
        normalized_advantages_per_head = torch.zeros_like(advantages_per_head) # (B, T, N)
        for i in range(self.num_rewards):
            normalized_advantages_per_head[..., i] = masked_whiten(advantages_per_head[..., i], mask)
        # weighted_adv_per_head = normalized_advantages_per_head * reward_weights # (B, T, N)
        # # # Calculate cosine similarity between A and W to ensure direction
        # # unit_w = reward_weights / (torch.norm(reward_weights, dim=-1, keepdim=True) + 1e-8)
        # # # Advantage projection length in w direction: <A, w>
        # # adv_parallel_mag = (normalized_advantages_per_head * unit_w).sum(dim=-1)
        # # # Advantage deviation distance from w direction: || A - (<A,w> * w) ||
        # # adv_parallel_vec = adv_parallel_mag.unsqueeze(-1) * unit_w
        # # adv_orthogonal_vec = normalized_advantages_per_head - adv_parallel_vec
        # # adv_orthogonal_mag = torch.norm(adv_orthogonal_vec, dim=-1) # (B, T)
        # # penalty_coef=1.5
        # # final_actor_advantage = adv_parallel_mag - adv_orthogonal_mag*penalty_coef # (B, T)
        
        # # if cur_global_step > self.leniency_start_step:
        # final_actor_advantage = torch.zeros_like(weighted_adv_per_head[..., 0]) # (B, T) 
        # for i in range(self.num_rewards):
        #     adv_i = weighted_adv_per_head[..., i]
            
        #     other_indices = [j for j in range(self.num_rewards) if j != i]
        #     adv_others = weighted_adv_per_head[..., other_indices].sum(dim=-1)
            
        #     # leniency_filter = torch.sigmoid(adv_others / self.leniency_temp)
        #     leniency_filter = torch.tanh(torch.clamp(adv_others,min=0.0) / self.leniency_temp) if alg == "lenient_sum" else 0.0
            
        #     # if adv_i > 0: none action; if adv_i < 0: adv_i * (1 - filter)
        #     positive_part, negative_part = torch.clamp(adv_i, min=0.0), torch.clamp(adv_i, max=0.0)
        #     lenient_negative = negative_part * (1.0 - 1.0)
            
        #     final_actor_advantage += (positive_part + lenient_negative)
        # final_actor_advantage = masked_whiten(final_actor_advantage, mask)
        
        # weighted_advantages = (advantages_per_head * reward_weights).sum(dim=-1) # (B, T)
        # weighted_advantages = masked_whiten(weighted_advantages, mask)
        
        return values, advantages_per_head.detach(), returns_per_head

    def compute_rewards(
        self,
        scores: torch.FloatTensor,
        logprobs: torch.FloatTensor,
        ref_logprobs: torch.FloatTensor,
        masks: torch.LongTensor,
    ):
        """
        Compute per token rewards from scores and KL-penalty.

        Args:
            scores (`torch.FloatTensor`):
                Scores from the reward model, shape (`batch_size`,`num_rewards`)
            logprobs (`torch.FloatTensor`):
                Log probabilities of the model, shape (`batch_size`, `response_length`)
            ref_logprobs (`torch.FloatTensor`):
                Log probabilities of the reference model, shape (`batch_size`, `response_length`)

        Returns:
            `torch.FloatTensor`: Per token rewards, shape (`batch_size`, `response_length`, `num_rewards`)
            `torch.FloatTensor`: Non score rewards, shape (`batch_size`, `response_length`)
            `torch.FloatTensor`: KL penalty, shape (`batch_size`, `response_length`)
        """
        rewards, non_score_rewards, kls = [], [], []
        for score, logprob, ref_logprob, mask in zip(scores, logprobs, ref_logprobs, masks):
            # compute KL penalty (from difference in logprobs)
            kl = self._kl_penalty(logprob, ref_logprob)
            kls.append(kl)
            non_score_reward = -self.kl_ctl.value * kl
            non_score_rewards.append(non_score_reward)

            reward_multihead = non_score_reward.clone().unsqueeze(-1).repeat(1, self.num_rewards)
            last_non_masked_index = mask.nonzero()[-1]

            # reward is preference model score + KL penalty
            reward_multihead[last_non_masked_index] += score
            rewards.append(reward_multihead)  # rewards shape: (B, T, N)
        return torch.stack(rewards), torch.stack(non_score_rewards), torch.stack(kls)

    @PPODecorators.empty_device_cache()
    def step(
        self,
        queries: List[torch.LongTensor],
        responses: List[torch.LongTensor],
        scores: List[torch.FloatTensor],
        response_masks: Optional[List[torch.LongTensor]] = None,
        alg: str = "direct_sum",
        cur_global_step: int = 0,
    ):
        """
        Run a PPO optimisation step given a list of queries, model responses, and rewards.

        Args:
            queries (List[`torch.LongTensor`]):
                List of tensors containing the encoded queries of shape (`query_length`)
            responses (List[`torch.LongTensor`]):
                List of tensors containing the encoded responses of shape (`response_length`)
            scores (List[`torch.FloatTensor`]):
                List of tensors containing the scores.
            response_masks (List[`torch.FloatTensor`], *optional*)):
                List of tensors containing masks of the response tokens.

        Returns:
            `dict[str, Any]`: A summary of the training statistics
        """
        bs = self.config.batch_size

        queries, responses, scores, response_masks = self._step_safety_checker(
            bs, queries, responses, scores, response_masks
        )
        scores = torch.stack(scores).to(self.current_device)

        timing = dict()
        t0 = time.time()

        t = time.time()

        model_inputs = self.prepare_model_inputs(queries, responses)

        if self.is_distributed:
            pad_first = self.tokenizer.padding_side == "left"

            model_inputs["input_ids"] = self.accelerator.pad_across_processes(
                model_inputs["input_ids"],
                dim=1,
                pad_index=self.tokenizer.pad_token_id,
                pad_first=pad_first,
            )
            model_inputs["attention_mask"] = self.accelerator.pad_across_processes(
                model_inputs["attention_mask"], dim=1, pad_index=0, pad_first=pad_first
            )
            if self.is_encoder_decoder:
                model_inputs["decoder_input_ids"] = self.accelerator.pad_across_processes(
                    model_inputs["decoder_input_ids"],
                    dim=1,
                    pad_index=self.tokenizer.pad_token_id,
                    pad_first=pad_first,
                )
                model_inputs["decoder_attention_mask"] = self.accelerator.pad_across_processes(
                    model_inputs["decoder_attention_mask"],
                    dim=1,
                    pad_index=0,
                    pad_first=pad_first,
                )

        model_inputs_names = list(model_inputs.keys())

        full_kl_penalty = self.config.kl_penalty == "full"

        with torch.no_grad():
            all_logprobs, logits_or_none, values, masks = self.batched_forward_pass(
                self.model,
                queries,
                responses,
                model_inputs,
                response_masks=response_masks,
                return_logits=full_kl_penalty,
            )
            with self.optional_peft_ctx():
                ref_logprobs, ref_logits_or_none, _, _ = self.batched_forward_pass(
                    self.model if self.is_peft_model else self.ref_model,
                    queries,
                    responses,
                    model_inputs,
                    return_logits=full_kl_penalty,
                )

        timing["time/ppo/forward_pass"] = time.time() - t

        with torch.no_grad():
            t = time.time()
            if full_kl_penalty:
                active_full_logprobs = logprobs_from_logits(logits_or_none, None, gather=False)
                ref_full_logprobs = logprobs_from_logits(ref_logits_or_none, None, gather=False)

                rewards, non_score_reward, kls = self.compute_rewards(
                    scores, active_full_logprobs, ref_full_logprobs, masks
                )
            else:
                rewards, non_score_reward, kls = self.compute_rewards(scores, all_logprobs, ref_logprobs, masks)
            timing["time/ppo/compute_rewards"] = time.time() - t

            t = time.time()
            values, advantages, returns = self.compute_advantages(values, rewards, masks , alg=alg, cur_global_step=cur_global_step)
            timing["time/ppo/compute_advantages"] = time.time() - t

        # upcast to float32 to avoid dataset issues
        batch_dict = {
            "queries": queries,
            "responses": responses,
            "logprobs": all_logprobs.to(torch.float32),
            "values": values.to(torch.float32),
            "masks": masks,
            "advantages": advantages,
            "returns": returns,
        }
        batch_dict.update(model_inputs)

        t = time.time()
        all_stats = []
        early_stop = False
        for _ in range(self.config.ppo_epochs):
            if early_stop:
                break
            b_inds = np.random.permutation(bs)
            for backward_batch_start in range(0, bs, self.config.backward_batch_size):
                backward_batch_end = backward_batch_start + self.config.backward_batch_size
                backward_batch_inds = b_inds[backward_batch_start:backward_batch_end]

                for mini_batch_start in range(0, self.config.backward_batch_size, self.config.mini_batch_size):
                    mini_batch_end = mini_batch_start + self.config.mini_batch_size
                    mini_batch_inds = backward_batch_inds[mini_batch_start:mini_batch_end]
                    mini_batch_dict = {
                        "logprobs": batch_dict["logprobs"][mini_batch_inds],
                        "values": batch_dict["values"][mini_batch_inds],
                        "masks": batch_dict["masks"][mini_batch_inds],
                        # hacks: the queries and responses are ragged.
                        "queries": [batch_dict["queries"][i] for i in mini_batch_inds],
                        "responses": [batch_dict["responses"][i] for i in mini_batch_inds],
                        "advantages": batch_dict["advantages"][mini_batch_inds],
                        "returns": batch_dict["returns"][mini_batch_inds],
                    }
                    for k in model_inputs_names:
                        mini_batch_dict[k] = batch_dict[k][mini_batch_inds]
                    with self.accelerator.accumulate(self.model):
                        model_inputs = {k: mini_batch_dict[k] for k in model_inputs_names}

                        logprobs, logits, vpreds, _ = self.batched_forward_pass(
                            self.model,
                            mini_batch_dict["queries"],
                            mini_batch_dict["responses"],
                            model_inputs,
                            return_logits=True,
                        )
                        train_stats = self.train_minibatch(
                            mini_batch_dict["logprobs"],
                            mini_batch_dict["values"],
                            logprobs,
                            logits,
                            vpreds,
                            mini_batch_dict["masks"],
                            mini_batch_dict["advantages"],
                            mini_batch_dict["returns"],
                        )
                        all_stats.append(train_stats)

            # typically, early stopping is done at the epoch level
            if self.config.early_stopping:
                policykl = train_stats["policy/policykl"]
                early_stop = self._early_stop(policykl)
                if early_stop:
                    break

        timing["time/ppo/optimize_step"] = time.time() - t

        t = time.time()
        train_stats = stack_dicts(all_stats)

        # reshape advantages/ratios such that they are not averaged.
        train_stats["policy/advantages"] = torch.flatten(train_stats["policy/advantages"]).unsqueeze(0)
        train_stats["policy/advantages"] = torch.nan_to_num(train_stats["policy/advantages"], WANDB_PADDING)
        train_stats["policy/ratio"] = torch.flatten(train_stats["policy/ratio"]).unsqueeze(0)

        stats = self.record_step_stats(
            scores=scores,
            logprobs=all_logprobs,
            ref_logprobs=ref_logprobs,
            non_score_reward=non_score_reward,
            train_stats=train_stats,
            kl_coef=self.kl_ctl.value,
            masks=masks,
            queries=queries,
            responses=responses,
            kls=kls,
        )
        # Gather/Reduce stats from all processes
        if self.is_distributed:
            stats = self.gather_stats(stats)
        stats = stats_to_np(stats)
        timing["time/ppo/calc_stats"] = time.time() - t
        stats["ppo/learning_rate"] = self.optimizer.param_groups[0]["lr"]

        # Update the KL control - multiply the batch_size by the number of processes
        self.kl_ctl.update(
            stats["objective/kl"],
            self.config.batch_size * self.accelerator.num_processes,
        )

        # Log the total ppo time
        timing["time/ppo/total"] = time.time() - t0
        stats.update(timing)

        # post-process stats for tensorboard and other loggers
        if self.config.log_with != "wandb":
            stats = convert_to_scalar(stats)

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        return stats

    @PPODecorators.empty_device_cache()
    def train_minibatch(
        self,
        old_logprobs: torch.FloatTensor,
        values: torch.FloatTensor,
        logprobs: torch.FloatTensor,
        logits: torch.FloatTensor,
        vpreds: torch.FloatTensor,
        mask: torch.LongTensor,
        advantages: torch.FloatTensor,
        returns: torch.FloatTensor,
    ):
        self.model.train()
        
        losses, train_stats = self.loss(
            old_logprobs, values, logits, vpreds, logprobs, mask, advantages, returns
        )
        
        target_param = None
        for name, param in self.model.named_parameters():
            if "lora" in name and param.requires_grad:
                target_param = param
        
        if target_param is None:
            print("Warning: No trainable parameters found for GAPO gradient estimation!")
            final_loss = sum(losses) / len(losses)
            self.accelerator.backward(final_loss)
        else:
            grads = []
            for loss_i in losses:
                # autograd.grad returns tuple, take [0]
                # allow_unused=True prevents errors when some loss is unrelated to last layer
                g = torch.autograd.grad(loss_i, target_param, retain_graph=True, allow_unused=True)[0]
                
                if g is None: 
                    grads.append(torch.zeros_like(target_param))
                else:
                    grads.append(g)
            
            # 4. Calculate gradient norm ||g_i||
            # P-GAPO uses p=1 (i.e., directly divide by L2 norm)
            norms = [torch.norm(g, p=2) + 1e-8 for g in grads]
            
            # 5. Calculate dynamic weights w_i
            # Assume self.reward_weights is user preference vector lambda (e.g., [0.5, 0.5])
            # Formula: w_i = lambda_i / ||g_i||
            # Note: reward_weights needs to be converted to tensor or list in init
            
            if isinstance(self.reward_weights, torch.Tensor):
                lambdas = self.reward_weights.tolist()
            else:
                lambdas = self.reward_weights
            
            # Calculate GAPO weights
            gapo_weights = [lam / n_val for lam, n_val in zip(lambdas, norms)]
            # Normalization
            gapo_weights = [w / sum(gapo_weights) for w in gapo_weights]
            # (Optional) Normalize weights to maintain loss/gradient magnitude stability, preventing learning rate degradation
            #  update_dir = sum(lambda_i * g_i / ||g_i||)  minimize sum( (lambda_i / ||g_i||) * Loss_i )
            
            # 6. Combine final loss
            final_loss = torch.stack([w.detach() * l for w, l in zip(gapo_weights, losses)]).sum()
            
            # 7. Backpropagation
            # No need for retain_graph anymore
            self.accelerator.backward(final_loss)

        # ================== GAPO Core Logic End ==================

        # Gradient clipping
        if self.config.max_grad_norm is not None:
            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(self.model_params, self.config.max_grad_norm)
        
        self.optimizer.step()
        self.optimizer.zero_grad()
        
        # Supplementary log information
        train_stats['loss/total'] = final_loss.detach()
        # Record GAPO weights to observe if any objective gets amplified due to small gradients
        if 'gapo_weights' in locals():
            for i, w in enumerate(gapo_weights):
                train_stats[f'gapo/weight_{i}'] = w
                train_stats[f'gapo/grad_norm_{i}'] = norms[i]

        return train_stats

    def loss(
        self,
        old_logprobs: torch.FloatTensor,
        values: torch.FloatTensor,
        logits: torch.FloatTensor,
        vpreds: torch.FloatTensor,
        logprobs: torch.FloatTensor,
        mask: torch.LongTensor,
        advantages: torch.FloatTensor,
        returns: torch.FloatTensor,
    ):
        """
        Compute independent loss for each objective, without summation.
        Returns:
            losses (List[torch.Tensor]): [loss_head_0, loss_head_1, ...]
            train_stats (dict): Statistics information
        """
        # 1. Prepare basic variables
        mask_expanded = mask.unsqueeze(-1)  # (B, T, 1)
        ratio = torch.exp(logprobs - old_logprobs) # (B, T)
        
        # Clip value predictions
        vpredclipped = clip_by_value(
            vpreds,
            values - self.config.cliprange_value,
            values + self.config.cliprange_value,
        )
        
        entropy = masked_mean(entropy_from_logits(logits), mask)
        approxkl = 0.5 * masked_mean((logprobs - old_logprobs) ** 2, mask)
        policykl = masked_mean(old_logprobs - logprobs, mask)
        
        losses = [] 
        pg_clipfracs = [] 
        for i in range(self.num_rewards):
            adv_i = advantages[..., i]  # (B, T)
            ret_i = returns[..., i]     # (B, T)
            val_i = values[..., i]      # (B, T)
            vpred_i = vpreds[..., i]    # (B, T)
            vpred_clipped_i = vpredclipped[..., i]
            
            # --- Policy Loss (Standard PPO) ---
            pg_losses = -adv_i * ratio
            pg_losses2 = -adv_i * torch.clamp(ratio, 1.0 - self.config.cliprange, 1.0 + self.config.cliprange)
            pg_loss_i = masked_mean(torch.max(pg_losses, pg_losses2), mask)
            pg_clipfrac_i = masked_mean(torch.gt(pg_losses2, pg_losses).float(), mask)
            pg_clipfracs.append(pg_clipfrac_i)
            # --- Value Loss (Standard MSE with Clip) ---
            vf_losses1 = (ret_i - vpred_i) ** 2
            vf_losses2 = (ret_i - vpred_clipped_i) ** 2
            vf_loss_i_unmasked = torch.max(vf_losses1, vf_losses2)
            vf_loss_i = 0.5 * masked_mean(vf_loss_i_unmasked, mask)
            
            # --- Total Loss for this Head ---
            # Total = Policy + VF_Coef * Value
            total_loss_i = pg_loss_i + self.config.vf_coef * vf_loss_i
            losses.append(total_loss_i)

        # 4. Collect statistics (for WandB logging only)
        avg_pg_loss = sum([l - self.config.vf_coef * 0.5 * masked_mean(torch.max((returns[..., j]-vpreds[..., j])**2, (returns[..., j]-vpredclipped[..., j])**2), mask) for j, l in enumerate(losses)]) / self.num_rewards
        avg_clipfrac = sum(pg_clipfracs) / len(pg_clipfracs)
        stats = dict(
            loss=dict(
                policy=avg_pg_loss.detach(),
                value=sum([0.5 * masked_mean(torch.max((returns[..., j]-vpreds[..., j])**2, (returns[..., j]-vpredclipped[..., j])**2), mask) for j in range(self.num_rewards)]).detach(),
            ),
            policy=dict(
                entropy=entropy.detach(),
                approxkl=approxkl.detach(),
                policykl=policykl.detach(),
                advantages=advantages.detach(), 
                clipfrac=avg_clipfrac.detach(),
                advantages_mean=masked_mean(advantages.mean(dim=-1), mask).detach(),
                ratio=masked_mean(ratio, mask).detach(),
            ),
            returns=dict(
                mean=masked_mean(returns.mean(dim=-1), mask).detach(),
                var=masked_var(returns.mean(dim=-1), mask).detach(),
            ),
            val=dict(
                vpred=masked_mean(vpreds.mean(dim=-1), mask).detach(),
                error=masked_mean((returns - vpreds).abs().mean(dim=-1), mask).detach(),
                clipfrac=masked_mean((vpredclipped != vpreds).float().mean(dim=-1), mask).detach(),
                mean=masked_mean(values.mean(dim=-1), mask).detach(),
                var=masked_var(values.mean(dim=-1), mask).detach(),
            ),
        )
        for i in range(self.num_rewards):
            ret_head = returns[..., i]
            val_head = values[..., i]
            vpred_head = vpreds[..., i]
            
            stats["returns"][f"mean_head_{i}"] = masked_mean(ret_head, mask).detach()
            stats["returns"][f"var_head_{i}"] = masked_var(ret_head, mask).detach()
            stats["val"][f"mean_head_{i}"] = masked_mean(val_head, mask).detach()
            stats["val"][f"vpred_head_{i}"] = masked_mean(vpred_head, mask).detach()
        return losses, flatten_dict(stats)