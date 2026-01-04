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

class LenientPPOTrainer(PPOTrainer):
    def __init__(self, num_rewards=2, leniency_temp=1.0, alpha=1.0, beta=0.1, reward_weights= None, tot_epochs = None, **kwargs):
        super().__init__(**kwargs)
        self.num_rewards = num_rewards
        self.leniency_temp = leniency_temp #  tau
        self.alpha = alpha # Optimistic learning rate
        self.beta = beta   # Pessimistic learning rate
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
        weighted_adv_per_head = normalized_advantages_per_head * reward_weights # (B, T, N)
        # unit_w = reward_weights / (torch.norm(reward_weights, dim=-1, keepdim=True) + 1e-8)
        # #the length of Advantage in w direction <A, w>
        # adv_parallel_mag = (normalized_advantages_per_head * unit_w).sum(dim=-1)
        # #Advantage deviation distance || A - (<A,w> * w) ||
        # adv_parallel_vec = adv_parallel_mag.unsqueeze(-1) * unit_w
        # adv_orthogonal_vec = normalized_advantages_per_head - adv_parallel_vec
        # adv_orthogonal_mag = torch.norm(adv_orthogonal_vec, dim=-1) # (B, T)
        # penalty_coef=1.5
        # final_actor_advantage = adv_parallel_mag - adv_orthogonal_mag*penalty_coef # (B, T)
        
        # if cur_global_step > self.leniency_start_step:
        final_actor_advantage = torch.zeros_like(weighted_adv_per_head[..., 0]) # (B, T) 
        for i in range(self.num_rewards):
            adv_i = weighted_adv_per_head[..., i]
            
            other_indices = [j for j in range(self.num_rewards) if j != i]
            adv_others = weighted_adv_per_head[..., other_indices].sum(dim=-1)
            
            # leniency_filter = torch.sigmoid(adv_others / self.leniency_temp)
            leniency_filter = torch.tanh(torch.clamp(adv_others,min=0.0) / self.leniency_temp) if alg == "lenient_sum" else 0.0
            
            # if adv_i > 0: none action; if adv_i < 0: adv_i * (1 - filter)
            positive_part, negative_part = torch.clamp(adv_i, min=0.0), torch.clamp(adv_i, max=0.0)
            lenient_negative = negative_part * (1.0 - leniency_filter)
            
            final_actor_advantage += (positive_part + lenient_negative)
        final_actor_advantage = masked_whiten(final_actor_advantage, mask)
        
        # weighted_advantages = (advantages_per_head * reward_weights).sum(dim=-1) # (B, T)
        # weighted_advantages = masked_whiten(weighted_advantages, mask)
        
        return values, final_actor_advantage.detach(), returns_per_head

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
        
        loss_p, loss_v, train_stats = self.loss(
            old_logprobs, values, logits, vpreds, logprobs, mask, advantages, returns
        )
        
        loss = loss_p + loss_v
        self.accelerator.backward(loss)

        for name, param in self.model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    print(f"!!! CRITICAL: Gradient NaN/Inf detected in {name} BEFORE step !!!")
                    print(f"Loss P: {loss_p.item()}, Loss V: {loss_v.item()}")
        if self.config.max_grad_norm is not None:
            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(self.model_params, self.config.max_grad_norm)
        
        self.optimizer.step()
        for name, param in self.model.named_parameters():
            if torch.isnan(param).any():
                print(f"!!! FATAL: Parameter NaN detected in {name} AFTER step !!!")
        self.optimizer.zero_grad()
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
        Calculate policy and value losses with Hysteretic Logic.
        Args:
            old_logprobs: (B, T)
            values: (B, T, N)
            logits: (B, T, Vocab_size)
            vpreds: (B, T, N)
            logprobs: (B, T)
            mask: (B, T)
            advantages: (B, T)
            returns: (B, T, N)
        """
        mask_expanded = mask.unsqueeze(-1)  # (B, T, 1)
        vpredclipped = clip_by_value(
            vpreds,
            values - self.config.cliprange_value,
            values + self.config.cliprange_value,
        )
        delta_unclipped = returns - vpreds
        delta_clipped = returns - vpredclipped

        # ================== Abnormality Detector Start ==================
        ALERT_THRESHOLD = 50.0 
        
        max_delta_val, max_idx = torch.max(torch.abs(delta_unclipped)), torch.argmax(torch.abs(delta_unclipped))
        
        if max_delta_val > ALERT_THRESHOLD or torch.isnan(max_delta_val) or torch.isinf(max_delta_val):
            shape = delta_unclipped.shape
            b_idx = max_idx // (shape[1] * shape[2])
            rem = max_idx % (shape[1] * shape[2])
            t_idx = rem // shape[2]
            head_idx = rem % shape[2]
            
            print("\n" + "="*40)
            print(f"🚨 Caught abnormal Delta! Max deviation: {max_delta_val.item():.4f}")
            print(f"📍 Location: Batch={b_idx}, Seq={t_idx}, Head={head_idx}")
            print(f"📉 Predicted value (V_pred): {vpreds[b_idx, t_idx, head_idx].item():.4f}")
            print(f"🎯 Target value (Return): {returns[b_idx, t_idx, head_idx].item():.4f}")
            
            print(f"🔥 Potential gradient (2*Delta): {2 * max_delta_val.item():.4f}")
            print(f"💀 FP16 overflow threshold (sqrt(65504)): ~256.0")
            print("="*40 + "\n")
            
        if max_delta_val > 10.0: 
             print(f"[Monitor] Avg Delta: {torch.abs(delta_unclipped).mean().item():.4f} | Max Delta: {max_delta_val.item():.4f}")
             
        ##TODO 
        ##TODO 
        # vf_losses1 = F.huber_loss(vpreds, returns, reduction='none', delta=5)
        # vf_losses2 = F.huber_loss(vpredclipped, returns, reduction='none', delta=5)

        weights_unclipped = torch.where(delta_unclipped > 0, self.alpha, self.beta)
        weights_clipped = torch.where(delta_clipped > 0, self.alpha, self.beta)

        vf_losses1 = weights_unclipped * (delta_unclipped ** 2)
        vf_losses2 = weights_clipped * (delta_clipped ** 2)
        vf_loss_per_element = torch.max(vf_losses1, vf_losses2) # (B, T, N)
        vf_loss_masked = vf_loss_per_element * mask_expanded
        num_active_elements = mask.sum() * self.num_rewards
        vf_loss = 0.5 * vf_loss_masked.sum() / num_active_elements
        vf_clipfrac = (torch.gt(vf_losses2, vf_losses1).float() * mask_expanded).sum() / num_active_elements

        ratio = torch.exp(logprobs - old_logprobs)
        
        pg_losses = -advantages * ratio
        pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - self.config.cliprange, 1.0 + self.config.cliprange)

        pg_loss = masked_mean(torch.max(pg_losses, pg_losses2), mask)
        pg_clipfrac = masked_mean(torch.gt(pg_losses2, pg_losses).float(), mask)

        loss = pg_loss + self.config.vf_coef * vf_loss

        avg_ratio = masked_mean(ratio, mask).item()
        if avg_ratio > self.config.ratio_threshold:
            warnings.warn(
                f"The average ratio of batch ({avg_ratio:.2f}) exceeds threshold {self.config.ratio_threshold:.2f}. Skipping batch."
            )
            pg_loss = pg_loss * 0.0
            vf_loss = vf_loss * 0.0
            loss = loss * 0.0
        
        entropy = masked_mean(entropy_from_logits(logits), mask)

        approxkl = 0.5 * masked_mean((logprobs - old_logprobs) ** 2, mask)
        policykl = masked_mean(old_logprobs - logprobs, mask)

        return_mean = (returns * mask_expanded).sum() / num_active_elements
        return_var = masked_var(returns.sum(dim=-1).reshape(-1), mask_expanded.reshape(-1)) 
        
        value_mean = (values * mask_expanded).sum() / num_active_elements
        value_var = masked_var(values.sum(dim=-1).reshape(-1), mask_expanded.reshape(-1))

        stats = dict(
            loss=dict(policy=pg_loss.detach(), value=vf_loss.detach(), total=loss.detach()),
            policy=dict(
                entropy=entropy.detach(),
                approxkl=approxkl.detach(),
                policykl=policykl.detach(),
                clipfrac=pg_clipfrac.detach(),
                advantages=advantages.detach(),
                advantages_mean=masked_mean(advantages, mask).detach(),
                ratio=ratio.detach(),
            ),
            returns=dict(mean=return_mean.detach(), var=return_var.detach()),
            val=dict(
                vpred=masked_mean(vpreds.mean(dim=-1), mask).detach(), # Record average Value
                error=masked_mean(((vpreds - returns) ** 2).mean(dim=-1), mask).detach(),
                clipfrac=vf_clipfrac.detach(),
                mean=value_mean.detach(),
                var=value_var.detach(),
            ),
        )
        for i in range(self.num_rewards):
            ret_head = returns[..., i]
            val_head = values[..., i]
            vpred_head = vpreds[..., i]
            
            stats["returns"][f"mean_head_{i}"] = masked_mean(ret_head, mask).detach()
            stats["returns"][f"var_head_{i}"] = masked_var(ret_head, mask).detach()
            
            stats["val"][f"mean_head_{i}"] = masked_mean(val_head, mask).detach()
            stats["val"][f"var_head_{i}"] = masked_var(val_head, mask).detach()
            stats["val"][f"vpred_head_{i}"] = masked_mean(vpred_head, mask).detach()
        return pg_loss, self.config.vf_coef * vf_loss, flatten_dict(stats)