#!/usr/bin/env python3
# Export the REAL pretrained Qwen3.5-0.8B text language model (HF repo `Qwen/Qwen3.5-0.8B`, a multimodal
# `Qwen3_5ForConditionalGeneration` whose text tower is `model_type=qwen3_5_text`, a *dense* hybrid stack:
# GatedDeltaNet linear-attention layers + gated full-attention layers + dense SwiGLU MLP, NO MoE) plus per-stage
# HF references, for the cann-on-gpu shim full-forward cross-check (run_qwen3_5.cpp).
#
# This complements tools/qwen35/ which validates a *randomly-initialized tiny qwen3_next* (no real small hybrid
# checkpoint existed when it was written). Here we validate a genuine pretrained hybrid checkpoint.
#
# fla / causal-conv1d are intentionally NOT installed, so HF runs its reference torch path
# (torch_chunk_gated_delta_rule + F.silu(conv1d(...))), which is exactly the reference the shim must match.
import os, sys, numpy as np, torch

REPO   = os.environ.get("QWEN35_REPO", "Qwen/Qwen3.5-0.8B")
PROMPT = os.environ.get("QWEN35_PROMPT", "The capital of France is")
N_GEN  = int(os.environ.get("QWEN35_NGEN", "4"))
OUT    = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUT, exist_ok=True)

def w(name, t):
    np.ascontiguousarray(t.detach().to(torch.float32).cpu().numpy()).tofile(os.path.join(OUT, name))

torch.manual_seed(0)
from transformers import AutoTokenizer, AutoModelForCausalLM

print(f"[load] {REPO} (text LM only; fp32)")
tok = AutoTokenizer.from_pretrained(REPO)
# The repo is a multimodal Qwen3_5ForConditionalGeneration. AutoModelForCausalLM may return either that
# multimodal wrapper or a text CausalLM depending on transformers' auto-mapping; resolve the text tower +
# lm_head robustly by inspecting the loaded object.
model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32).eval()

def resolve_text_lm(m):
    # Returns (text_model: Qwen3_5TextModel, lm_head: nn.Linear-like, tied: bool)
    # Case A: multimodal wrapper -> m.model.language_model (text tower) + m.lm_head
    inner = getattr(m, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        return inner.language_model, m.lm_head, bool(getattr(m.config, "tie_word_embeddings", False))
    # Case B: text CausalLM already -> m.model is the Qwen3_5TextModel, m.lm_head is the head
    if inner is not None and hasattr(inner, "layers"):
        return inner, m.lm_head, bool(getattr(getattr(m,'config',None),'tie_word_embeddings', False))
    raise RuntimeError(f"could not locate text language model on {type(m).__name__}")

text_model, lm_head, _tied = resolve_text_lm(model)
print(f"[resolve] text tower = {type(text_model).__name__}  lm_head = {type(lm_head).__name__}")

# text config (nested Qwen3_5TextConfig)
tcfg = text_model.config
D   = tcfg.hidden_size
L   = tcfg.num_hidden_layers
NH  = tcfg.num_attention_heads
NKV = tcfg.num_key_value_heads
HD  = tcfg.head_dim
Vsz = tcfg.vocab_size
F   = tcfg.intermediate_size
eps = tcfg.rms_norm_eps
GNK, GHKD = tcfg.linear_num_key_heads, tcfg.linear_key_head_dim
GNV, GHVD = tcfg.linear_num_value_heads, tcfg.linear_value_head_dim
key_dim, value_dim = GNK*GHKD, GNV*GHVD
conv_dim = key_dim*2 + value_dim
conv_k = tcfg.linear_conv_kernel_dim
prf = tcfg.rope_parameters.get("partial_rotary_factor", 1.0)
rotary_dim = int(HD * prf)
tied = bool(getattr(tcfg, "tie_word_embeddings", False))
layer_types = list(tcfg.layer_types)
print(f"[cfg] D={D} L={L} NH={NH} NKV={NKV} HD={HD} V={Vsz} F={F} eps={eps} rotary_dim={rotary_dim} tied={tied}")
print(f"[cfg] GNK={GNK} GHKD={GHKD} GNV={GNV} GHVD={GHVD} key_dim={key_dim} value_dim={value_dim} conv_dim={conv_dim} conv_k={conv_k}")
print(f"[cfg] layer_types={layer_types}")

# real HF RoPE frequencies (partial: rotary_dim/2 entries) straight from the model -> no theta parsing
inv_freq = text_model.rotary_emb.inv_freq.detach().cpu().numpy().astype(np.float32)
assert inv_freq.shape[0] == rotary_dim//2, (inv_freq.shape, rotary_dim)

# ---- tokenize a fixed short prompt ----
ids = tok(PROMPT, return_tensors="pt").input_ids
S = ids.shape[1]
print(f"[prompt] {PROMPT!r} -> {S} tokens: {ids[0].tolist()}")

# ---- capture per-stage residual stream via forward hooks (robust across transformers versions) ----
snaps = {}
def emb_hook(m,i,o): snaps["hs0"] = o.detach()[0].clone()
def mk_layer_hook(idx):
    def h(m,i,o):
        out = o[0] if isinstance(o,(tuple,list)) else o
        snaps[f"hs{idx+1}"] = out.detach()[0].clone()
    return h
def norm_hook(m,i,o): snaps["hsN"] = o.detach()[0].clone()
hs_handles = [text_model.embed_tokens.register_forward_hook(emb_hook),
              text_model.norm.register_forward_hook(norm_hook)]
for i,ly in enumerate(text_model.layers):
    hs_handles.append(ly.register_forward_hook(mk_layer_hook(i)))

with torch.no_grad():
    tout = text_model(input_ids=ids, use_cache=False)
    last_hidden = tout.last_hidden_state           # [1,S,D] post-final-norm
    logits = lm_head(last_hidden)[0]               # [S,V]
for h in hs_handles: h.remove()

# HF hidden_states convention we mirror: hs0=embeddings, hs{i}=residual stream AFTER layer i-1,
# hsN (== hs{L}) = post-final-norm. Save hs0..hs{L-1} as per-layer states, hsN as final-norm output.
for i in range(L):
    w(f"hs{i}.bin", snaps[f"hs{i}"])
w(f"hs{L}.bin", snaps["hsN"])

# ---- greedy reference continuation (recompute, no cache) ----
gen = []
with torch.no_grad():
    cur = ids.clone()
    for _ in range(N_GEN):
        lh = text_model(input_ids=cur, use_cache=False).last_hidden_state
        nt = lm_head(lh)[0, -1].argmax().item()
        gen.append(nt); cur = torch.cat([cur, torch.tensor([[nt]])], 1)
print(f"[ref] greedy next {N_GEN}: {gen}  ({tok.decode(gen)!r})")

# ---- dump inputs / references ----
w("ids.bin", ids[0].float()); w("logits.bin", logits)
np.array(gen, dtype=np.int64).tofile(os.path.join(OUT, "gen.bin"))
w("embed.bin", text_model.embed_tokens.weight)
w("fnorm.bin", text_model.norm.weight)
inv_freq.tofile(os.path.join(OUT, "inv_freq.bin"))
if not tied:
    w("lm_head.bin", lm_head.weight)

with open(os.path.join(OUT, "meta.txt"), "w") as f:
    f.write(f"D={D} L={L} NH={NH} NKV={NKV} HD={HD} V={Vsz} S={S} eps={eps} rotary_dim={rotary_dim} tied={1 if tied else 0}\n")
    f.write(f"GNK={GNK} GHKD={GHKD} GNV={GNV} GHVD={GHVD} key_dim={key_dim} value_dim={value_dim} conv_k={conv_k}\n")
    f.write(f"F={F}\n")
    f.write("layer_types=" + ",".join(layer_types) + "\n")

# ---- per-layer weights ----
for i, lt in enumerate(layer_types):
    ly = text_model.layers[i]; p = f"l{i}."
    w(p+"input_ln.bin", ly.input_layernorm.weight)
    w(p+"post_ln.bin",  ly.post_attention_layernorm.weight)
    if lt == "linear_attention":
        la = ly.linear_attn
        # SPLIT in-projections (Qwen3-Next packed these; Qwen3.5 keeps them separate + clean, no de-interleave):
        #   in_proj_qkv -> [key_dim | key_dim | value_dim] (q,k,v concatenated, split after the conv)
        w(p+"in_proj_qkv.bin", la.in_proj_qkv.weight)   # [conv_dim, D]
        w(p+"in_proj_z.bin",   la.in_proj_z.weight)     # [value_dim, D]
        w(p+"in_proj_b.bin",   la.in_proj_b.weight)     # [GNV, D]
        w(p+"in_proj_a.bin",   la.in_proj_a.weight)     # [GNV, D]
        w(p+"conv.bin",   la.conv1d.weight.squeeze(1))  # [conv_dim, conv_k]
        w(p+"A_log.bin",  la.A_log)                     # [GNV]
        w(p+"dt_bias.bin",la.dt_bias)                   # [GNV]
        w(p+"gdn_norm.bin", la.norm.weight)             # [GHVD] (gated RMSNorm, plain weight -- NOT zero-centered)
        w(p+"gdn_out.bin",  la.out_proj.weight)         # [D, value_dim]
    else:
        sa = ly.self_attn
        # q_proj rows are per-head blocked [query:HD, gate:HD] (attn_output_gate=True); de-interleave into clean
        # Wqq / Wqg ([NH*HD, D] each). This matches Qwen3-Next's gated full attention exactly.
        Wqp = sa.q_proj.weight.detach(); Qq=[]; Qg=[]
        for hh in range(NH):
            b = hh*2*HD; Qq.append(Wqp[b:b+HD]); Qg.append(Wqp[b+HD:b+2*HD])
        w(p+"Wqq.bin", torch.cat(Qq)); w(p+"Wqg.bin", torch.cat(Qg))
        w(p+"k_proj.bin", sa.k_proj.weight); w(p+"v_proj.bin", sa.v_proj.weight)
        w(p+"o_proj.bin", sa.o_proj.weight)
        w(p+"q_norm.bin", sa.q_norm.weight); w(p+"k_norm.bin", sa.k_norm.weight)  # zero-centered RMSNorm (1+w)
    # dense SwiGLU MLP (NO MoE)
    w(p+"gate.bin", ly.mlp.gate_proj.weight)   # [F,D]
    w(p+"up.bin",   ly.mlp.up_proj.weight)      # [F,D]
    w(p+"down.bin", ly.mlp.down_proj.weight)    # [D,F]

# ---- layer-0 (linear) sub-block references (localize shim mismatches): input_ln -> linear_attn -> residual -> post_ln -> mlp ----
with torch.no_grad():
    ly0 = text_model.layers[0]
    h0  = snaps["hs0"].unsqueeze(0)
    ln0 = ly0.input_layernorm(h0)
    la0 = ly0.linear_attn(hidden_states=ln0, cache_params=None, attention_mask=None)
    r1  = h0 + la0
    pln0= ly0.post_attention_layernorm(r1)
    mlp0= ly0.mlp(pln0)
    w("dbg_ln0.bin", ln0[0]); w("dbg_la0.bin", la0[0]); w("dbg_post0.bin", pln0[0]); w("dbg_mlp0.bin", mlp0[0])

print(f"[ok] real Qwen3.5-0.8B text LM exported -> {OUT}")
print(f"     logits[-1,:5]={logits[-1,:5].tolist()}  gen={gen}")
