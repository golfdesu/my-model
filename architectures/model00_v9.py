"""
Shared Model 00 v9 Architecture & Regularization Module.
Single Source of Truth imported by both `00_tfm_custom_pytorch.py` (10-seed benchmark)
and `hpo/00_hpo_tfm_custom_pytorch.py` (Optuna TPE hyperparameter search).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (Zhang & Sennrich, NeurIPS 2019; MLE Foundations Topic 150).
    Replaces standard LayerNorm to eliminate mean shift computation, stabilizing gradient propagation
    and preserving isometric scaling across residual connections:
    RMSNorm(x) = (x / RMS(x)) * gamma, where RMS(x) = sqrt(mean(x^2) + eps)
    """
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


class FastMHA(nn.Module):
    """
    Hardware-Accelerated Scaled Dot-Product Multi-Head Attention (FastMHA)
    (MLE Foundations Topic 151; FlashAttention & Online Softmax Math).
    Replaces standard un-fused MultiheadAttention with PyTorch native F.scaled_dot_product_attention.
    Executes directly in on-chip SRAM via fused FlashAttention-2 / cuDNN kernels on NVIDIA H100
    without materializing intermediate N x N attention matrices in high-bandwidth memory (HBM).
    Maintains independent Q, K, V linear projections to prevent Adam momentum coupling across orthogonal subspaces.
    """
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout_p = dropout

    def forward(self, query, key, value, is_causal=False):
        B, Sq, _ = query.shape
        _, Sk, _ = key.shape

        q = self.q_proj(query).view(B, Sq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, Sk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, Sk, self.num_heads, self.head_dim).transpose(1, 2)

        drop_p = self.dropout_p if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).reshape(B, Sq, self.embed_dim)
        return self.out_proj(attn_out)


class MultiScaleTemporalFrontEnd(nn.Module):
    """
    Lightweight Residual Multi-Scale Depthwise Temporal Front-End (v9 Upgrade).
    Applies shared odd-kernel 1D convolutions (k=3, 11, 25) along each endogenous
    variate's lookback sequence before linear variate projection, preserving the exact
    [d_model, lookback] shape of endo_proj.weight for EEO orthogonality.
    """
    def __init__(self, kernels=(3, 11, 25), init_scale=0.1):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(1, 1, kernel_size=k, padding=k // 2)
            for k in kernels
        ])
        self.fuse = nn.Linear(len(kernels), 1)
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x_var):
        # x_var: [batch, num_vars, lookback]
        B, N, L = x_var.shape
        x_flat = x_var.reshape(B * N, 1, L)
        ms = torch.stack([conv(x_flat).squeeze(1) for conv in self.convs], dim=-1)  # [B*N, L, K]
        delta = F.gelu(self.fuse(ms)).squeeze(-1).reshape(B, N, L)
        return x_var + self.res_scale * delta


class AdaptiveGatedReadoutHead(nn.Module):
    """
    Adaptive Gated Residual Readout Head with Differentiable Non-Negative Output (v8/v9)

    Decouples the forecasting projection into dual pathways:
    1. Direct Target Pathway (Linear(d_model, horizon)):
       Directly maps the encoded target variate token to the 48-step forecast horizon.
    2. Contextual Auxiliary Pathway (MLP: Linear -> GELU -> Dropout -> Linear):
       Projects the global cross-variate mean token embedding to capture auxiliary
       exogenous interactions (ambient weather physics and temporal calendar context).
    3. Learnable Adaptive Step-Wise Gate (Sigmoid(Linear(d_model, horizon))):
       Initialized with bias = -2.0 (initial gate ~ 0.12) for conservative context injection.
    4. Differentiable Non-Negative Physics Constraint (v9 Upgrade):
       Applies F.softplus(..., beta=softplus_beta) so scaled outputs remain strictly >= 0.0,
       eliminating physically impossible negative EV charging load predictions.
    """
    def __init__(self, d_model, horizon, dropout_rate=0.1, non_negative=True, softplus_beta=10.0):
        super().__init__()
        self.non_negative = non_negative
        self.softplus_beta = float(softplus_beta)
        self.direct_proj = nn.Linear(d_model, horizon)
        self.context_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, horizon)
        )
        self.gate_proj = nn.Linear(d_model, horizon)
        nn.init.constant_(self.gate_proj.bias, -2.0)
        nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.01)

    def forward(self, target_token, global_context):
        # target_token: [batch, d_model]
        # global_context: [batch, d_model]
        direct_out = self.direct_proj(target_token)          # [batch, horizon]
        context_out = self.context_mlp(global_context)       # [batch, horizon]
        gate = torch.sigmoid(self.gate_proj(target_token))   # [batch, horizon]
        raw_out = direct_out + gate * context_out
        if self.non_negative:
            return F.softplus(raw_out, beta=self.softplus_beta)
        return raw_out


class InvertedCustomTransformer(nn.Module):
    """
    Model 00 Inverted Variate-Centric Transformer with EEO Disentangled Embedding,
    Multi-Scale Endogenous Front-End, and Multi-Head Cross-Variate Orthogonal Regularization (v9 Engine).
    """
    def __init__(self, lookback, num_features=None, num_variates=None, horizon=48, target_ch_idx=None,
                 d_model=64, num_heads=4, d_ff=256, num_layers=2, dropout_rate=0.1,
                 endo_indices=None, exo_indices=None,
                 use_multiscale_frontend=True, non_negative=True, softplus_beta=10.0):
        super().__init__()
        self.lookback = lookback
        self.num_variates = num_variates if num_variates is not None else num_features
        self.horizon = horizon
        self.target_ch_idx = target_ch_idx if target_ch_idx is not None else (self.num_variates - 1)
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_layers = num_layers
        self.endo_indices = endo_indices
        self.exo_indices = exo_indices
        self.use_multiscale_frontend = bool(use_multiscale_frontend)

        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"

        if self.use_multiscale_frontend:
            self.ms_frontend = MultiScaleTemporalFrontEnd(kernels=(3, 11, 25), init_scale=0.1)

        # Disentangled EEO Variate Projections (guarded for no-weather datasets where exo_indices is empty)
        if endo_indices is not None and exo_indices is not None and len(exo_indices) > 0:
            self.use_disentangled_proj = True
            self.endo_proj = nn.Linear(lookback, d_model)
            self.exo_proj  = nn.Linear(lookback, d_model)
            self.register_buffer("endo_idx_buf", torch.as_tensor(endo_indices, dtype=torch.long))
            self.register_buffer("exo_idx_buf", torch.as_tensor(exo_indices, dtype=torch.long))
        else:
            self.use_disentangled_proj = False
            self.variate_proj = nn.Linear(lookback, d_model)

        self.register_buffer("eye_d_model", torch.eye(d_model).unsqueeze(0))
        self.register_buffer("eye_num_heads", torch.eye(num_heads).unsqueeze(0))

        self.drop_in = nn.Dropout(dropout_rate)

        # Cross-Variate Transformer Layers (Pre-LN with RMSNorm)
        self.enc_attn = nn.ModuleList([
            FastMHA(embed_dim=d_model, num_heads=num_heads, dropout=dropout_rate)
            for _ in range(num_layers)
        ])
        self.enc_norm1 = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
        self.enc_ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(d_ff, d_model)
            ) for _ in range(num_layers)
        ])
        self.enc_norm2 = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
        self.enc_final_norm = RMSNorm(d_model)
        self.drop_enc = nn.Dropout(dropout_rate)

        # Adaptive Gated Residual Readout Head (v8/v9)
        self.out_head = AdaptiveGatedReadoutHead(
            d_model, horizon, dropout_rate=dropout_rate,
            non_negative=non_negative, softplus_beta=softplus_beta
        )

        # Pre-cache attention layer references for zero-overhead vectorized penalty computation
        self.all_attn_layers = list(self.enc_attn)

    def forward(self, x):
        # x: [batch, lookback, num_variates]
        B = x.size(0)
        x_inv = x.transpose(1, 2)  # [batch, num_variates, lookback]

        # Disentangled EEO Variate Projection (+ optional Multi-Scale Endogenous Front-End)
        if self.use_disentangled_proj:
            tokens = torch.empty(B, self.num_variates, self.d_model, device=x.device, dtype=x.dtype)
            x_endo = x_inv[:, self.endo_idx_buf, :]
            if self.use_multiscale_frontend:
                x_endo = self.ms_frontend(x_endo)
            tokens[:, self.endo_idx_buf, :] = self.endo_proj(x_endo)
            tokens[:, self.exo_idx_buf, :]  = self.exo_proj(x_inv[:, self.exo_idx_buf, :])
        else:
            x_var = self.ms_frontend(x_inv) if self.use_multiscale_frontend else x_inv
            tokens = self.variate_proj(x_var)

        tokens = self.drop_in(tokens)

        # Cross-Variate Transformer Attention Layers
        for i in range(self.num_layers):
            normed = self.enc_norm1[i](tokens)
            attn_out = self.enc_attn[i](normed, normed, normed, is_causal=False)
            tokens = tokens + self.drop_enc(attn_out)

            normed = self.enc_norm2[i](tokens)
            ffn_out = self.enc_ffn[i](normed)
            tokens = tokens + self.drop_enc(ffn_out)

        tokens = self.enc_final_norm(tokens)

        # Adaptive Gated Residual Readout Head (Dual-Pathway)
        target_token = tokens[:, self.target_ch_idx, :]          # [batch, d_model]
        global_mean  = torch.mean(tokens, dim=1)                  # [batch, d_model]
        out = self.out_head(target_token, global_mean)            # [batch, horizon]
        return out

    def compute_vectorized_orthogonal_penalty(self, strength=1e-5, inter_head_strength=1e-5, eeo_strength=1e-5):
        """
        Vectorized Batched Orthogonal Regularization across Attention Subspaces
        and Disentangled EEO Feature Projection Subspaces.
        """
        if strength <= 0.0 and inter_head_strength <= 0.0 and eeo_strength <= 0.0:
            return torch.zeros((), device=self.eye_d_model.device)

        q_weights = [layer.q_proj.weight for layer in self.all_attn_layers]
        k_weights = [layer.k_proj.weight for layer in self.all_attn_layers]
        v_weights = [layer.v_proj.weight for layer in self.all_attn_layers]
        out_weights = [layer.out_proj.weight for layer in self.all_attn_layers]

        stacked_qk = torch.stack(q_weights + k_weights, dim=0)        # [2 * num_layers, d_model, d_model]
        stacked_v_out = torch.stack(v_weights + out_weights, dim=0)   # [2 * num_layers, d_model, d_model]
        all_weights = torch.cat([stacked_qk, stacked_v_out], dim=0)   # [4 * num_layers, d_model, d_model]

        penalty = torch.zeros((), device=all_weights.device)

        # 1. Batched Intra-Matrix Isometry (across all Q, K, V, Out weight matrices)
        if strength > 0.0:
            wt_w = torch.bmm(all_weights.transpose(1, 2), all_weights)
            penalty = penalty + strength * torch.sum((wt_w - self.eye_d_model) ** 2)

        # 2. Batched Inter-Head Diversity (across Q and K matrices)
        num_qk = stacked_qk.size(0)
        if inter_head_strength > 0.0 and self.num_heads > 1:
            w_heads_flat = stacked_qk.view(num_qk, self.num_heads, -1)
            head_norms = torch.norm(w_heads_flat, dim=-1, keepdim=True) + 1e-8
            norm_gram = torch.bmm(w_heads_flat, w_heads_flat.transpose(1, 2)) / (head_norms * head_norms.transpose(1, 2))
            off_diag = norm_gram - self.eye_num_heads
            inter_loss = torch.sum(off_diag ** 2) / (self.num_heads * (self.num_heads - 1))
            penalty = penalty + inter_head_strength * inter_loss

        # 3. Batched EEO Cross-Subspace Orthogonality (Endogenous vs Exogenous Projection Weights)
        if eeo_strength > 0.0 and self.use_disentangled_proj:
            w_endo = F.normalize(self.endo_proj.weight, p=2, dim=-1)  # [d_model, lookback]
            w_exo  = F.normalize(self.exo_proj.weight, p=2, dim=-1)   # [d_model, lookback]
            cross_cos = torch.mm(w_endo, w_exo.t())                   # [d_model, d_model]
            eeo_loss = torch.sum(cross_cos ** 2) / (self.d_model * self.d_model)
            penalty = penalty + eeo_strength * eeo_loss

        return penalty


def make_adam_optimizer(params, lr, weight_decay, dev):
    if dev.type == 'cuda':
        try:
            return optim.Adam(params, lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return optim.Adam(params, lr=lr, weight_decay=weight_decay)


# Alias for backward compatibility
EncoderDecoderTransformer = InvertedCustomTransformer


def compute_peak_aware_composite_loss(pred, target, alpha=0.5, beta=0.05,
                                      peak_threshold_scaled=None, peak_weight=0.25, under_asym=0.25):
    """
    Peak-Aware Composite Balanced Forecast Loss (v9 Upgrade)
    Balances L2 (MSE) for extreme surge variance control and Smooth L1 for median MAE precision,
    with mild emphasis on top-20% peak events and under-prediction risk.
    """
    base = alpha * (pred - target) ** 2 + (1.0 - alpha) * F.smooth_l1_loss(pred, target, beta=beta, reduction='none')
    if peak_threshold_scaled is not None and peak_weight > 0.0:
        is_peak = (target >= peak_threshold_scaled).float()
        is_under = (pred < target).float()
        w = 1.0 + peak_weight * is_peak * (1.0 + under_asym * is_under)
        return (w * base).mean()
    return base.mean()


def compute_composite_forecast_loss(pred, target, alpha=0.5, beta=0.05):
    """Backward-compatible unweighted composite forecast loss helper."""
    return compute_peak_aware_composite_loss(pred, target, alpha=alpha, beta=beta, peak_threshold_scaled=None, peak_weight=0.0)


def get_orthogonal_reg_multiplier(epoch, max_epochs, warmup_ratio=0.25, min_ratio=0.1):
    """
    Dynamic Cosine Annealing Multiplier for Orthogonal Regularization (v8 Upgrade)
    Phase 1 (Epochs 1 to warmup): Multiplier = 1.0 (Full isometric penalty).
    Phase 2 (Epochs warmup to max_epochs): Cosine decay down to min_ratio.
    Smoothly relaxes algebraic constraints during late-stage fine-tuning.
    """
    warmup_epochs = int(max_epochs * warmup_ratio)
    if epoch <= warmup_epochs:
        return 1.0
    progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine_decay


def compute_orthogonal_penalty(model, strength=1e-5, inter_head_strength=1e-5, eeo_strength=1e-5, num_heads=8, device=None):
    if hasattr(model, 'compute_vectorized_orthogonal_penalty'):
        return model.compute_vectorized_orthogonal_penalty(strength, inter_head_strength, eeo_strength)
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device('cpu')
    return torch.tensor(0.0, device=device)
