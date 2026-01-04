import torch
import torch.nn as nn
from trl import AutoModelForCausalLMWithValueHead
from transformers import AutoModelForCausalLM
from peft import PeftModel
class MultiValueHead(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        if not hasattr(config, "summary_dropout_prob"):
            summary_dropout_prob = kwargs.pop("summary_dropout_prob", 0.1)
        else:
            summary_dropout_prob = config.summary_dropout_prob
        
        self.dropout = nn.Dropout(summary_dropout_prob) if summary_dropout_prob else nn.Identity()

        self.num_rwd = kwargs.pop("num_rwd", None)

        if hasattr(config, "hidden_size"):
            hidden_size = config.hidden_size
        if hasattr(config, "word_embed_proj_dim"):
            hidden_size = config.word_embed_proj_dim
        elif hasattr(config, "is_encoder_decoder"):
            if config.is_encoder_decoder and hasattr(config, "decoder"):
                if hasattr(config.decoder, "hidden_size"):
                    hidden_size = config.decoder.hidden_size

        self.summary = nn.Linear(hidden_size, self.num_rwd)

        self.flatten = nn.Flatten()
        nn.init.normal_(self.summary.weight, mean=0.0, std=1e-4)
        # Initialize bias to zero
        nn.init.zeros_(self.summary.bias)
    
    def forward(self, hidden_states):
        output = self.dropout(hidden_states)

        # For now force upcast in fp32 if needed. Let's keep the
        # output in fp32 for numerical stability.
        if output.dtype != self.summary.weight.dtype:
            output = output.to(self.summary.weight.dtype)

        output = self.summary(output)
        return output

class MultiHeadValueModel(AutoModelForCausalLMWithValueHead):
    def __init__(self, pretrained_model, num_rewards=2, **kwargs):
        super().__init__(pretrained_model, **kwargs)
        self.num_rewards = num_rewards
        
        self.v_head = MultiValueHead(
            self.pretrained_model.config,
            num_rwd=self.num_rewards,
            **kwargs
        )
        self.is_peft_model = isinstance(self.pretrained_model, PeftModel)
    def forward(
        self,
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        **kwargs,
    ):
        kwargs["output_hidden_states"] = True
        base_model_output = self.pretrained_model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            **kwargs
        )
        
        last_hidden_state = base_model_output.hidden_states[-1]
        lm_logits = base_model_output.logits
        loss = base_model_output.loss
        # Multi-head Value
        # shape: (batch_size, seq_len, num_rewards)
        value = self.v_head(last_hidden_state) 

        if lm_logits.dtype != torch.float32:
            lm_logits = lm_logits.float()

        return (lm_logits, loss, value)