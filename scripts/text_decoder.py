"""mBART text decoder for conditional text generation."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from transformers import MBartForConditionalGeneration
from transformers.models.mbart.modeling_mbart import MBartDecoder


class LocalWindowCrossAttention(nn.Module):
    """Wraps MBartAttention to restrict cross-attention to a dynamic local Gaussian window."""

    def __init__(self, attn: nn.Module, d_model: int, sigma: float, hard_radius: float = 0.0):
        super().__init__()
        self.attn = attn
        # PyTorch SDPA kernels do not backprop through additive attention_mask;
        # use eager attention on cross-attention (L_q x T_v is tiny) so window_proj gets exact grads.
        self.attn.config = deepcopy(attn.config)
        self.attn.config._attn_implementation = "eager"
        self.layer_idx = getattr(attn, "layer_idx", None)
        self.sigma = float(sigma)
        self.hard_radius = float(hard_radius)
        self.window_proj = nn.Linear(d_model, 1)
        nn.init.zeros_(self.window_proj.weight)
        nn.init.zeros_(self.window_proj.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_value_states: torch.Tensor | None = None,
        past_key_values=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        if key_value_states is not None:
            bsz, tgt_len, _ = hidden_states.shape
            src_len = key_value_states.shape[1]
            if attention_mask is not None:
                if attention_mask.dtype == torch.bool:
                    valid = attention_mask[:, 0, 0, :]
                else:
                    valid = attention_mask[:, 0, 0, :] > -1e4
                valid_len = valid.sum(dim=-1, keepdim=True).to(hidden_states.dtype).clamp_min(1.0)
            else:
                valid_len = hidden_states.new_full((bsz, 1), float(src_len))
            center = torch.sigmoid(self.window_proj(hidden_states)) * (valid_len - 1.0).unsqueeze(-1)
            positions = torch.arange(src_len, device=hidden_states.device, dtype=hidden_states.dtype)[None, None, :]
            dist = positions - center
            window_bias = -0.5 * (dist / self.sigma).pow(2)
            if self.hard_radius > 0.0:
                window_bias = window_bias.masked_fill(dist.abs() > self.hard_radius, torch.finfo(window_bias.dtype).min)
            window_bias = window_bias.unsqueeze(1)
            if attention_mask is not None:
                if attention_mask.dtype == torch.bool:
                    pad_bias = torch.zeros(attention_mask.shape, device=window_bias.device, dtype=window_bias.dtype)
                    pad_bias = pad_bias.masked_fill(~attention_mask, torch.finfo(window_bias.dtype).min)
                    attention_mask = pad_bias + window_bias
                else:
                    attention_mask = attention_mask.to(window_bias.dtype) + window_bias
            else:
                attention_mask = window_bias
        return self.attn(
            hidden_states=hidden_states,
            key_value_states=key_value_states,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            **kwargs,
        )


class TextDecoder(nn.Module):
    """mBART decoder that predicts text tokens from encoder or video memory."""

    def __init__(self, model_path, init_mode="pretrained", decoder_layers=None,
                 decoder_attention_heads=None, decoder_ffn_dim=None,
                 decoder_layerdrop=None, dropout=None):
        super().__init__()
        model = MBartForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True)
        self.config = deepcopy(model.config)
        overrides = {
            "decoder_layers": decoder_layers,
            "decoder_attention_heads": decoder_attention_heads,
            "decoder_ffn_dim": decoder_ffn_dim,
            "decoder_layerdrop": decoder_layerdrop,
            "dropout": dropout,
        }
        if init_mode == "pretrained":
            incompatible = [
                f"{name}={value} (checkpoint has {getattr(model.config, name)})"
                for name, value in overrides.items()
                if value is not None and value != getattr(model.config, name)
            ]
            if incompatible:
                raise ValueError(
                    "Pretrained decoder architecture cannot be overridden: "
                    + ", ".join(incompatible)
                )
        if decoder_layers is not None:
            self.config.decoder_layers = int(decoder_layers)
        if decoder_attention_heads is not None:
            self.config.decoder_attention_heads = int(decoder_attention_heads)
        if decoder_ffn_dim is not None:
            self.config.decoder_ffn_dim = int(decoder_ffn_dim)
        if decoder_layerdrop is not None:
            self.config.decoder_layerdrop = float(decoder_layerdrop)
        if dropout is not None:
            self.config.dropout = float(dropout)

        if init_mode == "pretrained":
            self.text_decoder = model.get_decoder()
            self.lm_head = model.get_output_embeddings()
        elif init_mode == "embeddings":
            self.text_decoder = MBartDecoder(self.config)
            with torch.no_grad():
                self.text_decoder.embed_tokens.weight.copy_(
                    model.get_decoder().embed_tokens.weight)
            self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size,
                                     bias=False)
            self.lm_head.weight = self.text_decoder.embed_tokens.weight
        elif init_mode == "random":
            self.text_decoder = MBartDecoder(self.config)
            self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size,
                                     bias=False)
            self.lm_head.weight = self.text_decoder.embed_tokens.weight
        else:
            raise ValueError("init_mode must be pretrained, embeddings, or random")

        bias = getattr(model, "final_logits_bias", None)
        if bias is None:
            bias = torch.zeros(1, self.config.vocab_size)
        self.register_buffer("final_logits_bias", bias.detach().clone())

    def enable_cross_attn_window(self, sigma: float, hard_radius: float = 0.0) -> None:
        if sigma <= 0.0:
            return
        d_model = int(self.config.d_model)
        for layer in self.text_decoder.layers:
            if not isinstance(layer.encoder_attn, LocalWindowCrossAttention):
                layer.encoder_attn = LocalWindowCrossAttention(
                    layer.encoder_attn, d_model=d_model, sigma=sigma, hard_radius=hard_radius,
                )

    def forward(self, input_ids, attention_mask, memory, memory_mask, labels,
                detach_memory=True, label_smoothing=0.2,
                word_dropout=0.0, mask_token_id=None):
        last = attention_mask.long().sum(1) - 1
        decoder_ids = input_ids.new_full(input_ids.shape, self.config.pad_token_id)
        decoder_ids[:, 1:] = input_ids[:, :-1]
        decoder_ids[:, 0] = input_ids.gather(1, last[:, None]).squeeze(1)
        if self.training and word_dropout > 0.0:
            drop_id = self.config.unk_token_id if mask_token_id is None else int(mask_token_id)
            drop_mask = torch.rand(decoder_ids.shape, device=decoder_ids.device) < float(word_dropout)
            drop_mask[:, 0] = False
            drop_mask &= attention_mask.bool()
            decoder_ids = decoder_ids.masked_fill(drop_mask, drop_id)
        out = self.text_decoder(
            input_ids=decoder_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=memory.detach() if detach_memory else memory,
            encoder_attention_mask=memory_mask,
            use_cache=False,
            return_dict=True,
        )
        logits = self.lm_head(out.last_hidden_state) + self.final_logits_bias
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
            ignore_index=-100, reduction="sum", label_smoothing=label_smoothing,
        ) / labels.ne(-100).sum().clamp_min(1)
        return loss, logits
