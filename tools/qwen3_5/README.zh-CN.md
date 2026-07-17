# 真实预训练 Qwen3.5-0.8B 端到端验证

> English: [README.md](README.md)

端到端验证 cann-on-gpu shim 能够跑通**真实预训练**的 **Qwen3.5** 前向，并与 HuggingFace 参考对齐。本测试验证
`Qwen/Qwen3.5-0.8B` 的**文本语言模型**部分 —— 它是一个多模态 `Qwen3_5ForConditionalGeneration`，其文本塔为
`model_type=qwen3_5_text`（`Qwen3_5TextConfig`），一个*稠密*混合结构。视觉部分与本测试无关，不做验证。

本测试与 [`tools/qwen35/`](../qwen35/) 的合成混合测试**互补**：后者在一个*随机初始化的小* `qwen3_next` 实例上验证
架构映射（写它的时候还没有小规模的预训练混合权重）。这里我们用带真实学习权重的**预训练**权重做验证。

## Qwen3.5-0.8B（文本）结构

稠密混合解码器，24 层，hidden 1024，head_dim 256，词表 248320，`tie_word_embeddings=true`。层型按
`full_attention_interval=4` → `[linear, linear, linear, full] × 6`：

- **linear 层** = `Qwen3_5GatedDeltaNet`：**拆分**的 in-projection `in_proj_qkv` / `in_proj_z` / `in_proj_b` /
  `in_proj_a`（Qwen3-Next 把它们打包成交错的 `qkvz`/`ba`；Qwen3.5 保持独立且干净，因此无需反交错）→ 因果深度可分
  `aclnnCausalConv1d`+SiLU → `beta=sigmoid(b)`、`g=-exp(A_log)·softplus(a+dt_bias)` → L2 归一 + 缩放后的
  `aclnnGatedDeltaRule`（与 HF `torch_chunk_gated_delta_rule` 一致）→ 门控 RMSNorm（`RmsNorm`·`Silu`·`Mul`，
  **普通**权重）→ out-proj。16 个 key/value 头，key/value 头维 128，卷积核 4。
- **full 层** = `Qwen3_5Attention`：`q_proj` 带**输出门**（`attn_output_gate=true`，因此 query 投影为
  `num_heads · head_dim · 2`，按头拆成 query / gate），逐头 `q_norm`/`k_norm`（零中心 RMSNorm），**partial RoPE**
  （`partial_rotary_factor=0.25` → rotary_dim 64）对旋转切片用 `aclnnApplyRotaryPosEmb`，GQA（8 query / 2 kv 头）
  `aclnnFlashAttentionScore`，随后 `attn · sigmoid(gate)` → o_proj。
- **mlp** = 稠密 SwiGLU（`gate_proj`/`up_proj`/`down_proj`）—— **无 MoE**。
- `input_layernorm` / `post_attention_layernorm` / 末层 `norm` = `Qwen3_5RMSNorm`，零中心 `(1+w)`。

## 运行

```bash
source ../../env.sh
# ROCm (gfx1151)：
BACKEND_DIR=../../rocm ./build_qwen3_5.sh
# CUDA：
BACKEND_DIR=../../cuda ./build_qwen3_5.sh
```

脚本首次运行会将真实 HF 权重 + 逐阶段参考（fp32）导出到 `data/`（约 3 GB；若 `data/` 已存在则跳过，删除即可强制
重新导出），随后编译 shim 前向并运行比对。需要 `cann-gpu` conda 环境，含 `torch` + `transformers>=5.13`。
`fla` / `causal-conv1d` 故意**不**安装，使 HF 走参考 torch 路径，这正是 shim 需要对齐的目标。

## 结果

两个后端（fp32）上所有阶段均与 HF 参考一致：逐层隐藏状态、末层归一输出，以及 **logits 约 3e-5**，贪心下一个
token **完全一致**（提示 “The capital of France is” 得到 `" Paris"`）。已在 **ROCm/gfx1151** 与 **CUDA/4080** 上验证。
这证明算子集（SSM 门控 delta / 因果卷积、门控 RMSNorm、partial RoPE、QK-norm、GQA flash 注意力、稠密 SwiGLU、
词嵌入、绑定 lm_head）能够组合出正确的真实预训练 Qwen3.5 前向 —— 而不仅仅是随机权重上的架构映射。
