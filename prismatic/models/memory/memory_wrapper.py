"""
Wrapper to inject memory modulation into LLaMA decoder layers.

For memory-as-modulation: wraps each LLaMA decoder layer to apply
MemoryAttention + FiLMRMSNorm ONLY at action token positions, matching
MME-VLA's design where memory only modulates the "action expert."

Architecture (per layer):
    For non-action tokens (unchanged):
        hidden → self_attn + residual → post_attention_layernorm → MLP + residual

    For action tokens (memory-modulated):
        hidden → self_attn + residual →
        cross_attn(query=hidden, kv=memory_tokens) → mem_mod_vec
        FiLMRMSNorm(hidden, mem_mod_vec) → MLP + residual

    FiLMRMSNorm REPLACES post_attention_layernorm at action positions since it
    already includes RMSNorm (no separate LayerNorm needed). The conditioning
    produces scale/shift from the cross-attention output:
        output = RMSNorm(x) * (1 + scale) + shift
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from prismatic.models.memory.memory_attention import FiLMRMSNorm, MemoryAttention


class MemoryModulatedLlamaLayer(nn.Module):
    """Wraps a LlamaDecoderLayer to add memory modulation between LayerNorm and MLP.

    The modulation is applied ONLY at action token positions, leaving
    vision and language token representations unchanged.

    Memory context is passed via module attributes (set before forward pass)
    rather than kwargs, since HF LlamaModel doesn't propagate custom kwargs.
    """

    def __init__(self, original_layer: nn.Module, llm_dim: int):
        super().__init__()
        self.original_layer = original_layer
        self.mem_attn = MemoryAttention(width=llm_dim)
        self.mem_film_norm = FiLMRMSNorm(dim=llm_dim)

        # Memory context (set before forward, read during forward)
        self._memory_tokens: Optional[torch.Tensor] = None
        self._memory_mask: Optional[torch.Tensor] = None
        self._action_token_positions: Optional[torch.Tensor] = None

    def set_memory_context(
        self,
        memory_tokens: Optional[torch.Tensor],
        memory_mask: Optional[torch.Tensor],
        action_token_positions: Optional[torch.Tensor],
    ):
        """Set memory context before the language model forward pass."""
        self._memory_tokens = memory_tokens
        self._memory_mask = memory_mask
        self._action_token_positions = action_token_positions

    def clear_memory_context(self):
        """Clear memory context after the language model forward pass."""
        self._memory_tokens = None
        self._memory_mask = None
        self._action_token_positions = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, ...]:
        # Read memory context from module attributes
        memory_tokens = self._memory_tokens
        memory_mask = self._memory_mask
        action_token_positions = self._action_token_positions

        has_memory = memory_tokens is not None and action_token_positions is not None

        if not has_memory:
            # No memory: delegate entirely to original layer
            return self.original_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        # === Replicate LlamaDecoderLayer forward with memory modulation ===
        # This matches the HF LlamaDecoderLayer structure exactly, with
        # memory modulation inserted between post_attention_layernorm and MLP.

        original = self.original_layer

        # 1. Self-attention (unchanged)
        residual = hidden_states
        hidden_states = original.input_layernorm(hidden_states)
        hidden_states, self_attn_weights, present_key_value = original.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # 2. Pre-MLP normalization with memory modulation at action token positions.
        # All tokens go through the original LlamaRMSNorm (which preserves the pretrained
        # learned per-channel scale `llama_weight`). At action positions, we ADD a pure FiLM
        # modulation on top — this respects the pretrained scaling and is exact-identity at
        # init (because FiLMRMSNorm.cond_proj is zero-init: scale = shift = 0 → y = x).
        residual = hidden_states
        normed_hidden = original.post_attention_layernorm(hidden_states)  # all positions

        # Pull the ALREADY-NORMED action tokens (LlamaRMSNorm output) for FiLM.
        normed_action = torch.gather(
            normed_hidden,
            dim=1,
            index=action_token_positions.unsqueeze(-1).expand(-1, -1, normed_hidden.shape[-1]),
        )  # (B, A, D)

        # Cross-attention computes the conditioning vector. We pass the UN-NORMED
        # hidden states here so mem_attn's own pre-norm (q_norm) handles scaling —
        # matches MME-VLA's choice and gives mem_attn a scale-invariant input.
        action_hidden_unnorm = torch.gather(
            hidden_states,
            dim=1,
            index=action_token_positions.unsqueeze(-1).expand(-1, -1, hidden_states.shape[-1]),
        )  # (B, A, D)
        mem_mod_vec = self.mem_attn(action_hidden_unnorm, memory_tokens, memory_mask)  # (B, A, D)

        # Pure FiLM ON TOP of the LlamaRMSNorm output: y = normed_action * (1 + scale) + shift.
        # At init, cond_proj is zero → y = normed_action exactly → identity wrt baseline.
        modulated_action = self.mem_film_norm(normed_action, mem_mod_vec)  # (B, A, D)

        # Scatter modulated action tokens back (non-action positions keep LlamaRMSNorm output).
        normed_hidden = normed_hidden.clone()
        normed_hidden.scatter_(
            dim=1,
            index=action_token_positions.unsqueeze(-1).expand(-1, -1, normed_hidden.shape[-1]),
            src=modulated_action,
        )

        # 3. MLP + standard transformer residual
        hidden_states = residual + original.mlp(normed_hidden)

        # Build outputs
        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)

        return outputs


def wrap_llama_with_memory(model: nn.Module, llm_dim: int) -> nn.Module:
    """Wrap all LLaMA decoder layers in the model with MemoryModulatedLlamaLayer.

    This should be called AFTER model loading and LoRA setup, but BEFORE DDP wrapping.

    Args:
        model: The VLA model (may be a PeftModel wrapping OpenVLAForActionPrediction).
        llm_dim: LLM hidden dimension (4096 for LLaMA-7B).

    Returns:
        The model with wrapped layers (modified in-place).
    """
    llama_model = _find_llama_model(model)

    num_wrapped = 0
    for i in range(len(llama_model.layers)):
        original_layer = llama_model.layers[i]
        wrapped_layer = MemoryModulatedLlamaLayer(original_layer, llm_dim)
        # Move new parameters to the same device and dtype as the original layer
        device = next(original_layer.parameters()).device
        dtype = next(original_layer.parameters()).dtype
        wrapped_layer.mem_attn = wrapped_layer.mem_attn.to(device=device, dtype=dtype)
        wrapped_layer.mem_film_norm = wrapped_layer.mem_film_norm.to(device=device, dtype=dtype)
        llama_model.layers[i] = wrapped_layer
        num_wrapped += 1

    print(f"Wrapped {num_wrapped} LLaMA decoder layers with MemoryModulatedLlamaLayer")
    return model


def set_memory_context_on_layers(model: nn.Module, memory_tokens, memory_mask, action_token_positions):
    """Set memory context on all wrapped decoder layers before the LM forward pass."""
    llama_model = _find_llama_model(model)
    for layer in llama_model.layers:
        if isinstance(layer, MemoryModulatedLlamaLayer):
            layer.set_memory_context(memory_tokens, memory_mask, action_token_positions)


def clear_memory_context_on_layers(model: nn.Module):
    """Clear memory context on all wrapped decoder layers after the LM forward pass."""
    llama_model = _find_llama_model(model)
    for layer in llama_model.layers:
        if isinstance(layer, MemoryModulatedLlamaLayer):
            layer.clear_memory_context()


def _find_llama_model(model: nn.Module) -> nn.Module:
    """Navigate to the LLaMA model's inner module (containing .layers)."""
    for attr_path in [
        "base_model.model.language_model.model",  # peft-wrapped VLA
        "model.language_model.model",  # direct VLA with model. prefix
        "language_model.model",  # direct VLA
        "model",  # LlamaForCausalLM directly
    ]:
        obj = model
        try:
            for attr in attr_path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue

    raise RuntimeError(
        "Could not find LLaMA model layers. Checked paths: "
        "base_model.model.language_model.model, model.language_model.model, language_model.model"
    )


def get_memory_module_parameters(model: nn.Module):
    """Collect all trainable parameters from the memory modulation modules."""
    params = []
    for module in model.modules():
        if isinstance(module, MemoryModulatedLlamaLayer):
            params.extend(module.mem_attn.parameters())
            params.extend(module.mem_film_norm.parameters())
    return params
