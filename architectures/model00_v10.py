"""
Shared Model 00 v10 Architecture & Regularization Module.
Single Source of Truth imported by both `00_tfm_custom_pytorch.py` (10-seed benchmark)
and `hpo/00_hpo_tfm_custom_pytorch.py` (Optuna TPE hyperparameter search).

v10 Upgrades over v9:
1. True Structural Dual-Stream EEO Disentanglement:
   Keeps Endogenous (load + calendar + target) and Exogenous (weather) streams separated
   across every encoder layer using Endogenous Self-Attention + Gated Exogenous Cross-Attention
   + Endogenous-Only Readout, eliminating weather-noise contamination in non-weather-sensitive regimes.
2. Zero-Inflated Regime-Gated Non-Negative Readout (`ZeroInflatedGatedHead`):
   Factorizes predictions as `p_active * load_mag`, removing Softplus overnight positive bias
   on zero-inflated EV datasets while maintaining strict >= 0.0 non-negativity.
3. Calibrated Dual-Level EEO Subspace Orthogonality:
   Combines dimensionally balanced projection orthogonality (`O(1)`) and hidden cross-stream
   de-redundancy between endogenous states and raw exogenous cross-attention context.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (Zhang & Sennrich, NeurIPS 2019).
    Eliminates mean-shift computation to stabilize gradient propagation and preserve
    isometric scaling across residual connections.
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
    Hardware-Accelerated Scaled Dot-Product Multi-Head Attention (FastMHA) using
    PyTorch F.scaled_dot_product_attention with independent Q, K, V, Out projections.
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
    Lightweight Residual Multi-Scale Depthwise Temporal Front-End.
    Applies shared odd-kernel 1D convolutions (k=3, 11, 25) along each endogenous
    variate's lookback sequence while preserving [d_model, lookback] projection geometry.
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
        B, N, L = x_var.shape
        x_flat = x_var.reshape(B * N, 1, L)
        ms = torch.stack([conv(x_flat).squeeze(1) for conv in self.convs], dim=-1)
        delta = F.gelu(self.fuse(ms)).squeeze(-1).reshape(B, N, L)
        return x_var + self.res_scale * delta


class AdaptiveGatedReadoutHead(nn.Module):
    """Standard v9 gated residual readout head retained for v10 ablation comparisons."""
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
        direct_out = self.direct_proj(target_token)
        context_out = self.context_mlp(global_context)
        gate = torch.sigmoid(self.gate_proj(target_token))
        raw_out = direct_out + gate * context_out
        if self.non_negative:
            return F.softplus(raw_out, beta=self.softplus_beta)
        return raw_out


class ZeroInflatedGatedHead(nn.Module):
    """
    Zero-Inflated Regime-Gated Non-Negative Readout Head (v10 Upgrade).

    Decomposes EV charging load predictions into:
      1. Activity regime gate p_active in (0, 1) modeling active-vs-idle probability
         (initialized with bias +1.5 so gradient flow starts open and avoids collapse).
      2. Positive load magnitude load_mag >= 0 via Softplus (when non_negative=True).
      3. Forecast y_hat = p_active * load_mag, allowing clean -> 0 idle predictions
         without suffering from Softplus positive idle-hour floor bias.
    """
    def __init__(self, d_model, horizon, dropout_rate=0.1, non_negative=True, softplus_beta=10.0):
        super().__init__()
        self.non_negative = bool(non_negative)
        self.softplus_beta = float(softplus_beta)

        # Activity Regime Probability Pathway
        self.act_direct = nn.Linear(d_model, horizon)
        nn.init.constant_(self.act_direct.bias, 1.5)
        act_hidden = max(32, d_model // 2)
        self.act_context_mlp = nn.Sequential(
            nn.Linear(d_model, act_hidden),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(act_hidden, horizon),
        )
        self.act_gate_proj = nn.Linear(d_model, horizon)
        nn.init.constant_(self.act_gate_proj.bias, -2.0)
        nn.init.xavier_uniform_(self.act_gate_proj.weight, gain=0.01)

        # Load Magnitude Pathway
        self.mag_direct = nn.Linear(d_model, horizon)
        self.mag_context_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, horizon),
        )
        self.mag_gate_proj = nn.Linear(d_model, horizon)
        nn.init.constant_(self.mag_gate_proj.bias, -2.0)
        nn.init.xavier_uniform_(self.mag_gate_proj.weight, gain=0.01)

    def forward(self, target_token, global_context):
        act_gate = torch.sigmoid(self.act_gate_proj(target_token))
        act_logits = self.act_direct(target_token) + act_gate * self.act_context_mlp(global_context)
        p_active = torch.sigmoid(act_logits)

        mag_gate = torch.sigmoid(self.mag_gate_proj(target_token))
        mag_raw = self.mag_direct(target_token) + mag_gate * self.mag_context_mlp(global_context)
        load_mag = F.softplus(mag_raw, beta=self.softplus_beta) if self.non_negative else mag_raw
        return p_active * load_mag


class InvertedCustomTransformer(nn.Module):
    """
    Model 00 v10: Structural Dual-Stream EEO Inverted Transformer with
    Gated Exogenous Cross-Attention, Zero-Inflated Regime-Gated Readout,
    Multi-Scale Endogenous Front-End, and Calibrated Orthogonal Regularization.
    """
    def __init__(self, lookback, num_features=None, num_variates=None, horizon=48, target_ch_idx=None,
                 d_model=128, num_heads=8, d_ff=512, num_layers=2, dropout_rate=0.1,
                 endo_indices=None, exo_indices=None,
                 use_multiscale_frontend=False, use_zero_inflated=True,
                 non_negative=True, softplus_beta=10.0):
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
        self.use_zero_inflated = bool(use_zero_inflated)
        self._last_eeo_hidden_loss = None

        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"

        if self.use_multiscale_frontend:
            self.ms_frontend = MultiScaleTemporalFrontEnd(kernels=(3, 11, 25), init_scale=0.1)

        self.register_buffer("eye_d_model", torch.eye(d_model).unsqueeze(0))
        self.register_buffer("eye_num_heads", torch.eye(num_heads).unsqueeze(0))
        self.drop_in = nn.Dropout(dropout_rate)
        self.drop_enc = nn.Dropout(dropout_rate)

        # Structural Dual-Stream EEO Encoder vs Single-Stream Fallback (for EEO ablation or no-weather data)
        if endo_indices is not None and exo_indices is not None and len(exo_indices) > 0:
            endo_list = [int(i) for i in endo_indices]
            exo_list = [int(i) for i in exo_indices]
            if self.target_ch_idx not in endo_list:
                raise ValueError(
                    f"target_ch_idx={self.target_ch_idx} must belong to endo_indices when EEO is enabled."
                )
            self.use_disentangled_proj = True
            self.target_endo_pos = endo_list.index(self.target_ch_idx)
            self.endo_proj = nn.Linear(lookback, d_model)
            self.exo_proj = nn.Linear(lookback, d_model)
            self.register_buffer("endo_idx_buf", torch.as_tensor(endo_list, dtype=torch.long))
            self.register_buffer("exo_idx_buf", torch.as_tensor(exo_list, dtype=torch.long))

            # Gated Exogenous Cross-Attention Layers (Exogenous -> Endogenous unidirectional injection)
            self.cross_norm_q = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
            self.cross_norm_kv = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
            self.cross_attn = nn.ModuleList([
                FastMHA(embed_dim=d_model, num_heads=num_heads, dropout=dropout_rate)
                for _ in range(num_layers)
            ])
            self.exo_gate_proj = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_layers)])
            for gate in self.exo_gate_proj:
                nn.init.constant_(gate.bias, -1.5)
                nn.init.xavier_uniform_(gate.weight, gain=0.01)
        else:
            self.use_disentangled_proj = False
            self.target_endo_pos = self.target_ch_idx
            self.variate_proj = nn.Linear(lookback, d_model)

        # Endogenous / Primary Self-Attention + FFN Backbone (Pre-LN RMSNorm)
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
                nn.Linear(d_ff, d_model),
            ) for _ in range(num_layers)
        ])
        self.enc_norm2 = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
        self.enc_final_norm = RMSNorm(d_model)

        # Readout Head
        head_cls = ZeroInflatedGatedHead if self.use_zero_inflated else AdaptiveGatedReadoutHead
        self.out_head = head_cls(
            d_model, horizon, dropout_rate=dropout_rate,
            non_negative=non_negative, softplus_beta=softplus_beta
        )

        # Pre-cache attention layers for vectorized orthogonal regularization
        self.all_attn_layers = list(self.enc_attn)
        if self.use_disentangled_proj:
            self.all_attn_layers.extend(list(self.cross_attn))

    def forward(self, x):
        self._last_eeo_hidden_loss = None
        x_inv = x.transpose(1, 2)  # [batch, num_variates, lookback]

        if self.use_disentangled_proj:
            x_endo = x_inv[:, self.endo_idx_buf, :]
            if self.use_multiscale_frontend:
                x_endo = self.ms_frontend(x_endo)
            h_endo = self.drop_in(self.endo_proj(x_endo))
            h_exo = self.drop_in(self.exo_proj(x_inv[:, self.exo_idx_buf, :]))

            track_hidden_orth = self.training and torch.is_grad_enabled()
            hidden_orth_acc = None

            for i in range(self.num_layers):
                # 1. Endogenous Self-Attention (Load + Calendar + Target only)
                norm_endo = self.enc_norm1[i](h_endo)
                h_endo = h_endo + self.drop_enc(self.enc_attn[i](norm_endo, norm_endo, norm_endo, is_causal=False))

                # 2. Gated Exogenous Cross-Attention (Q=Endogenous, K/V=Exogenous Weather)
                norm_q = self.cross_norm_q[i](h_endo)
                norm_kv = self.cross_norm_kv[i](h_exo)
                exo_ctx = self.cross_attn[i](norm_q, norm_kv, norm_kv, is_causal=False)
                g_exo = torch.sigmoid(self.exo_gate_proj[i](norm_q))

                if track_hidden_orth:
                    # Dimensionally balanced cosine orthogonality before gating so g_exo cannot trivially collapse loss
                    h_dir = F.normalize(h_endo, p=2, dim=-1)
                    e_dir = F.normalize(exo_ctx, p=2, dim=-1)
                    cos_sq = (h_dir * e_dir).sum(dim=-1).pow(2).mean() * self.d_model
                    hidden_orth_acc = cos_sq if hidden_orth_acc is None else (hidden_orth_acc + cos_sq)

                h_endo = h_endo + self.drop_enc(g_exo * exo_ctx)

                # 3. Endogenous Feed-Forward Refinement
                norm_ffn = self.enc_norm2[i](h_endo)
                h_endo = h_endo + self.drop_enc(self.enc_ffn[i](norm_ffn))

            if track_hidden_orth and hidden_orth_acc is not None:
                self._last_eeo_hidden_loss = hidden_orth_acc / float(self.num_layers)

            h_endo = self.enc_final_norm(h_endo)
            target_token = h_endo[:, self.target_endo_pos, :]
            global_context = h_endo.mean(dim=1)
            return self.out_head(target_token, global_context)

        # Single-stream fallback (use_eeo=False or datasets without exogenous weather features)
        x_var = self.ms_frontend(x_inv) if self.use_multiscale_frontend else x_inv
        tokens = self.drop_in(self.variate_proj(x_var))
        for i in range(self.num_layers):
            normed = self.enc_norm1[i](tokens)
            tokens = tokens + self.drop_enc(self.enc_attn[i](normed, normed, normed, is_causal=False))
            normed = self.enc_norm2[i](tokens)
            tokens = tokens + self.drop_enc(self.enc_ffn[i](normed))
        tokens = self.enc_final_norm(tokens)
        target_token = tokens[:, self.target_ch_idx, :]
        global_context = tokens.mean(dim=1)
        return self.out_head(target_token, global_context)

    def compute_vectorized_orthogonal_penalty(self, strength=1e-5, inter_head_strength=1e-5, eeo_strength=1e-5):
        hidden_eeo = self._last_eeo_hidden_loss
        self._last_eeo_hidden_loss = None

        q_list, k_list, v_list, out_list = [], [], [], []
        for layer in self.all_attn_layers:
            q_list.append(layer.q_proj.weight)
            k_list.append(layer.k_proj.weight)
            v_list.append(layer.v_proj.weight)
            out_list.append(layer.out_proj.weight)

        stacked_qk = torch.stack(q_list + k_list, dim=0)
        stacked_v_out = torch.stack(v_list + out_list, dim=0)
        all_weights = torch.cat([stacked_qk, stacked_v_out], dim=0)

        penalty = torch.zeros((), device=all_weights.device)

        # 1. Batched Intra-Matrix Isometry
        if strength > 0.0:
            wt_w = torch.bmm(all_weights.transpose(1, 2), all_weights)
            penalty = penalty + strength * torch.sum((wt_w - self.eye_d_model) ** 2)

        # 2. Batched Inter-Head Diversity
        num_qk = stacked_qk.size(0)
        if inter_head_strength > 0.0 and self.num_heads > 1:
            w_heads_flat = stacked_qk.view(num_qk, self.num_heads, -1)
            head_norms = torch.norm(w_heads_flat, dim=-1, keepdim=True) + 1e-8
            norm_gram = torch.bmm(w_heads_flat, w_heads_flat.transpose(1, 2)) / (head_norms * head_norms.transpose(1, 2))
            off_diag = norm_gram - self.eye_num_heads
            inter_loss = torch.sum(off_diag ** 2) / (self.num_heads * (self.num_heads - 1))
            penalty = penalty + inter_head_strength * inter_loss

        # 3. Calibrated Dual-Level EEO Subspace Orthogonality (Projection O(1) + Hidden Cross-Stream)
        if eeo_strength > 0.0 and self.use_disentangled_proj:
            w_endo = F.normalize(self.endo_proj.weight, p=2, dim=-1)
            w_exo = F.normalize(self.exo_proj.weight, p=2, dim=-1)
            cross_cos = torch.mm(w_endo, w_exo.t())
            eeo_proj_loss = torch.sum(cross_cos ** 2) / float(self.d_model)
            eeo_total = eeo_proj_loss if hidden_eeo is None else (eeo_proj_loss + hidden_eeo)
            penalty = penalty + eeo_strength * eeo_total

        return penalty


def make_adam_optimizer(params, lr, weight_decay, dev):
    if dev.type == 'cuda':
        try:
            return optim.Adam(params, lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return optim.Adam(params, lr=lr, weight_decay=weight_decay)


EncoderDecoderTransformer = InvertedCustomTransformer


def compute_peak_aware_composite_loss(pred, target, alpha=0.5, beta=0.05,
                                      peak_threshold_scaled=None, peak_weight=0.25, under_asym=0.25):
    """
    Peak-Aware Composite Balanced Forecast Loss balancing L2 (MSE) and Smooth L1,
    with optional top-20% peak emphasis and under-prediction asymmetry.
    """
    base = alpha * (pred - target) ** 2 + (1.0 - alpha) * F.smooth_l1_loss(pred, target, beta=beta, reduction='none')
    if peak_threshold_scaled is not None and peak_weight > 0.0:
        is_peak = (target >= peak_threshold_scaled).float()
        is_under = (pred < target).float()
        w = 1.0 + peak_weight * is_peak * (1.0 + under_asym * is_under)
        return (w * base).mean()
    return base.mean()


def compute_composite_forecast_loss(pred, target, alpha=0.5, beta=0.05):
    """Unweighted composite forecast loss helper."""
    return compute_peak_aware_composite_loss(pred, target, alpha=alpha, beta=beta, peak_threshold_scaled=None, peak_weight=0.0)


def get_orthogonal_reg_multiplier(epoch, max_epochs, warmup_ratio=0.25, min_ratio=0.1):
    """Dynamic cosine annealing multiplier for orthogonal regularization."""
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
