# Real pretrained Qwen3.5-0.8B end-to-end validation

> 中文版 / Chinese: [README.zh-CN.md](README.zh-CN.md)

End-to-end cross-check that the cann-on-gpu shim can run a **real, pretrained Qwen3.5** forward against the
HuggingFace reference. This validates the **text language model** of `Qwen/Qwen3.5-0.8B` — a multimodal
`Qwen3_5ForConditionalGeneration` whose text tower is `model_type=qwen3_5_text` (`Qwen3_5TextConfig`), a *dense*
hybrid stack. The vision parts are irrelevant and not exercised.

This **complements** the synthetic hybrid test in [`tools/qwen35/`](../qwen35/), which validates the architecture
mapping of `qwen3_next` on a *randomly-initialized tiny* instance (no small pretrained hybrid checkpoint existed when
it was written). Here we validate a genuine pretrained checkpoint with real learned weights.

## What Qwen3.5-0.8B (text) is

Dense hybrid decoder, 24 layers, hidden 1024, head_dim 256, vocab 248320, `tie_word_embeddings=true`. Layer pattern
`full_attention_interval=4` → `[linear, linear, linear, full] × 6`:

- **linear layer** = `Qwen3_5GatedDeltaNet`: **split** in-projections `in_proj_qkv` / `in_proj_z` / `in_proj_b` /
  `in_proj_a` (Qwen3-Next packed these into interleaved `qkvz`/`ba`; Qwen3.5 keeps them separate and clean, so no
  de-interleave is needed) → causal depthwise `aclnnCausalConv1d`+SiLU → `beta=sigmoid(b)`,
  `g=-exp(A_log)·softplus(a+dt_bias)` → L2-norm + scaled `aclnnGatedDeltaRule` (matches HF
  `torch_chunk_gated_delta_rule`) → gated RMSNorm (`RmsNorm`·`Silu`·`Mul`, **plain** weight) → out-proj.
  16 key/value heads, key/value head dim 128, conv kernel 4.
- **full layer** = `Qwen3_5Attention`: `q_proj` carries an **output gate** (`attn_output_gate=true`, so the query
  projection is `num_heads · head_dim · 2`, split into query / gate per head), per-head `q_norm`/`k_norm`
  (zero-centered RMSNorm), **partial RoPE** (`partial_rotary_factor=0.25` → rotary_dim 64) via
  `aclnnApplyRotaryPosEmb` on the rotary slice, GQA (8 query / 2 kv heads) `aclnnFlashAttentionScore`, then
  `attn · sigmoid(gate)` → o_proj.
- **mlp** = dense SwiGLU (`gate_proj`/`up_proj`/`down_proj`) — **no MoE**.
- `input_layernorm` / `post_attention_layernorm` / final `norm` = `Qwen3_5RMSNorm`, zero-centered `(1+w)`.

## Run

```bash
source ../../env.sh
# ROCm (gfx1151):
BACKEND_DIR=../../rocm ./build_qwen3_5.sh
# CUDA:
BACKEND_DIR=../../cuda ./build_qwen3_5.sh
```

The script exports the real HF weights + per-stage references (fp32) into `data/` on first run (~3 GB;
skipped if `data/` exists — delete it to force re-export), compiles the shim forward, then runs the cross-check.
Requires the `cann-gpu` conda env with `torch` + `transformers>=5.13`. `fla` / `causal-conv1d` are intentionally
**not** installed so HF runs its reference torch path, which is exactly what the shim must match.

## Result

All stages match the HF reference on both backends (fp32): every per-layer hidden state, the final-norm output, and
the **logits to ~3e-5**, with the greedy next token **identical** (`" Paris"` for the prompt "The capital of France
is"). Validated on **ROCm/gfx1151** and **CUDA/4080**. This confirms the operator set (SSM gated-delta / causal-conv,
gated RMSNorm, partial RoPE, QK-norm, GQA flash attention, dense SwiGLU, embedding, tied lm_head) composes into a
correct real-pretrained Qwen3.5 forward — not just an architecture mapping on random weights.
