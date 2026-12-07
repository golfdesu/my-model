"""
Shared Model 00 v11 Architecture & Regularization Module.
Single Source of Truth imported by `00_tfm_custom_pytorch.py` (10-seed benchmark)
and `hpo/00_hpo_tfm_custom_pytorch.py` (Optuna TPE hyperparameter search).

v11 Upgrades over v10 (Preserving Zero-Inflated Non-Negativity + Fixing Non-Stationary Peak Shift):
1. Zero-Preserving RMS Window Stationarization + Adaptive Scale Highway (`use_rms_revin`):
   Normalizes the target lookback trajectory by its positive RMS scale `s_w = clamp(rms(x_target), min=0.05)`
   so `0.0 / s_w == 0.0` strictly preserves zero-inflated idle periods (unlike standard RevIN mean-subtraction),
   while injecting `[s_w, w_mean, w_active]` and multiplicative `s_w * mag_rel` bypasses token-wise
   `RMSNorm` scale erasure under strong non-stationary upward demand shifts (+33% Palo Alto, +78% Boulder).
2. Straight-Through Stretched-Sigmoid Regime Gate (`use_stretched_gate`):
   Maps activity logits via `clamp(1.2 * sigmoid(z) - 0.1, 0, 1)` with Straight-Through Estimator (STE),
   enabling exact 0.0 idle shutoff and exact 1.0 peak transmission without `sigmoid < 1` magnitude damping.
3. Scale-Balanced Huber-MSE Composite Loss (`balanced_huber`):
   Rescales `SmoothL1(beta)` by `2 * beta` so quadratic curvature matches MSE `1:1` for `|e| <= beta`,
   preventing skewed-distribution under-prediction toward the conditional median on high-load grids.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from architectures.model00_v10 import (
    RMSNorm,
    FastMHA,
    MultiScaleTemporalFrontEnd,
    AdaptiveGatedReadoutHead,
    make_adam_optimizer,
    get_orthogonal_reg_multiplier,
    compute_orthogonal_penalty,
)


class ZeroInflatedGatedHeadV11(nn.Module):
    """
    Zero-Inflated Regime-Gated Non-Negative Readout Head (v11 Upgrade).

    Combines:
      1. Stretched-Sigmoid STE Activity Gate `p_active in [0, 1]` capable of exact 0.0 and 1.0.
      2. Scale-aware Load Magnitude Highway combining baseline drive and `s_w`-modulated relative drive
         conditioned on lookback statistics `[s_w, w_mean, w_active]`, guaranteeing load_mag >= 0.0.
    """
    def __init__(self, d_model, horizon, dropout_rate=0.1, non_negative=True, softplus_beta=10.0,
                 use_rms_revin=True, use_stretched_gate=True):
        super().__init__()
        self.non_negative = bool(non_negative)
        self.softplus_beta = float(softplus_beta)
        self.use_rms_revin = bool(use_rms_revin)
        self.use_stretched_gate = bool(use_stretched_gate)

        # Window Statistics Conditioning ([s_w, w_mean, w_active] -> d_model)
        if self.use_rms_revin:
            stat_hidden = max(32, d_model // 2)
            self.win_stat_proj = nn.Sequential(
                nn.Linear(3, stat_hidden),
                nn.GELU(),
                nn.Linear(stat_hidden, d_model),
            )
            self.mag_rel_direct = nn.Linear(d_model, horizon)
            self.mag_rel_context_mlp = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(d_model, horizon),
            )
            self.mag_rel_gate_proj = nn.Linear(d_model, horizon)
            nn.init.constant_(self.mag_rel_gate_proj.bias, -2.0)
            nn.init.xavier_uniform_(self.mag_rel_gate_proj.weight, gain=0.01)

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

        # Base Load Magnitude Pathway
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

    def forward(self, target_token, global_context, win_stats=None):
        if self.use_rms_revin and win_stats is not None:
            h_ctx = global_context + self.win_stat_proj(win_stats)
            s_w = win_stats[:, 0:1]
        else:
            h_ctx = global_context
            s_w = None

        act_gate = torch.sigmoid(self.act_gate_proj(target_token))
        act_logits = self.act_direct(target_token) + act_gate * self.act_context_mlp(h_ctx)
        p_soft = torch.sigmoid(act_logits)
        if self.use_stretched_gate:
            p_stretch = 1.2 * p_soft - 0.1
            p_hard = torch.clamp(p_stretch, 0.0, 1.0)
            p_active = p_stretch + (p_hard - p_stretch).detach() if self.training else p_hard
        else:
            p_active = p_soft

        mag_gate = torch.sigmoid(self.mag_gate_proj(target_token))
        mag_drive = self.mag_direct(target_token) + mag_gate * self.mag_context_mlp(h_ctx)

        if self.use_rms_revin and s_w is not None:
            rel_gate = torch.sigmoid(self.mag_rel_gate_proj(target_token))
            mag_rel = self.mag_rel_direct(target_token) + rel_gate * self.mag_rel_context_mlp(h_ctx)
            mag_drive = mag_drive + s_w * mag_rel

        load_mag = F.softplus(mag_drive, beta=self.softplus_beta) if self.non_negative else mag_drive
        return p_active * load_mag


class InvertedCustomTransformerV11(nn.Module):
    """
    Model 00 v11: Zero-Preserving RMS-Stationarized Dual-Stream EEO Inverted Transformer
    with Adaptive Scale Highway, Stretched-Sigmoid Zero-Inflated Readout, and
    Calibrated Tri-Level Orthogonal Regularization.
    """
    def __init__(self, lookback, num_features=None, num_variates=None, horizon=48, target_ch_idx=None,
                 d_model=128, num_heads=8, d_ff=512, num_layers=2, dropout_rate=0.1,
                 endo_indices=None, exo_indices=None,
                 use_multiscale_frontend=False, use_zero_inflated=True,
                 non_negative=True, softplus_beta=10.0,
                 use_rms_revin=True, use_stretched_gate=True, rms_eps=0.05):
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
        self.use_rms_revin = bool(use_rms_revin)
        self.use_stretched_gate = bool(use_stretched_gate)
        self.rms_eps = float(rms_eps)
        self._last_eeo_hidden_loss = None

        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"

        if self.use_multiscale_frontend:
            self.ms_frontend = MultiScaleTemporalFrontEnd(kernels=(3, 11, 25), init_scale=0.1)

        self.register_buffer("eye_d_model", torch.eye(d_model).unsqueeze(0))
        self.register_buffer("eye_num_heads", torch.eye(num_heads).unsqueeze(0))
        self.drop_in = nn.Dropout(dropout_rate)
        self.drop_enc = nn.Dropout(dropout_rate)

        # Structural Dual-Stream EEO Encoder vs Single-Stream Fallback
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
        if self.use_zero_inflated:
            self.out_head = ZeroInflatedGatedHeadV11(
                d_model, horizon, dropout_rate=dropout_rate,
                non_negative=non_negative, softplus_beta=softplus_beta,
                use_rms_revin=self.use_rms_revin, use_stretched_gate=self.use_stretched_gate,
            )
        else:
            self.out_head = AdaptiveGatedReadoutHead(
                d_model, horizon, dropout_rate=dropout_rate,
                non_negative=non_negative, softplus_beta=softplus_beta,
            )

        self.all_attn_layers = list(self.enc_attn)
        if self.use_disentangled_proj:
            self.all_attn_layers.extend(list(self.cross_attn))

    def forward(self, x):
        self._last_eeo_hidden_loss = None
        x_inv = x.transpose(1, 2)  # [batch, num_variates, lookback]

        win_stats = None
        if self.use_rms_revin:
            x_target_win = x_inv[:, self.target_ch_idx, :]
            s_w = torch.sqrt(x_target_win.pow(2).mean(dim=-1, keepdim=True).clamp(min=0.0)).clamp(min=self.rms_eps)
            w_mean = x_target_win.mean(dim=-1, keepdim=True)
            w_active = (x_target_win > 1e-4).to(x.dtype).mean(dim=-1, keepdim=True)
            win_stats = torch.cat([s_w, w_mean, w_active], dim=-1)

            x_inv = x_inv.clone()
            x_inv[:, self.target_ch_idx, :] = x_target_win / s_w

        if self.use_disentangled_proj:
            x_endo = x_inv[:, self.endo_idx_buf, :]
            if self.use_multiscale_frontend:
                x_endo = self.ms_frontend(x_endo)
            h_endo = self.drop_in(self.endo_proj(x_endo))
            h_exo = self.drop_in(self.exo_proj(x_inv[:, self.exo_idx_buf, :]))

            track_hidden_orth = self.training and torch.is_grad_enabled()
            hidden_orth_acc = None

            for i in range(self.num_layers):
                norm_endo = self.enc_norm1[i](h_endo)
                h_endo = h_endo + self.drop_enc(self.enc_attn[i](norm_endo, norm_endo, norm_endo, is_causal=False))

                norm_q = self.cross_norm_q[i](h_endo)
                norm_kv = self.cross_norm_kv[i](h_exo)
                exo_ctx = self.cross_attn[i](norm_q, norm_kv, norm_kv, is_causal=False)
                g_exo = torch.sigmoid(self.exo_gate_proj[i](norm_q))

                if track_hidden_orth:
                    h_dir = F.normalize(h_endo, p=2, dim=-1)
                    e_dir = F.normalize(exo_ctx, p=2, dim=-1)
                    cos_sq = (h_dir * e_dir).sum(dim=-1).pow(2).mean() * self.d_model
                    hidden_orth_acc = cos_sq if hidden_orth_acc is None else (hidden_orth_acc + cos_sq)

                h_endo = h_endo + self.drop_enc(g_exo * exo_ctx)

                norm_ffn = self.enc_norm2[i](h_endo)
                h_endo = h_endo + self.drop_enc(self.enc_ffn[i](norm_ffn))

            if track_hidden_orth and hidden_orth_acc is not None:
                self._last_eeo_hidden_loss = hidden_orth_acc / float(self.num_layers)

            h_endo = self.enc_final_norm(h_endo)
            target_token = h_endo[:, self.target_endo_pos, :]
            global_context = h_endo.mean(dim=1)
        else:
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

        if isinstance(self.out_head, ZeroInflatedGatedHeadV11):
            return self.out_head(target_token, global_context, win_stats=win_stats)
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

        proj_weights = torch.cat([
            torch.stack(q_list, dim=0),
            torch.stack(k_list, dim=0),
            torch.stack(v_list, dim=0),
            torch.stack(out_list, dim=0),
        ], dim=0)

        w_norm = F.normalize(proj_weights, p=2, dim=2)
        gram = torch.bmm(w_norm, w_norm.transpose(1, 2))
        ortho_loss = ((gram - self.eye_d_model) ** 2).mean() * strength

        qkv_weights = proj_weights[:3 * len(self.all_attn_layers)]
        qkv_heads = F.normalize(qkv_weights.view(-1, self.num_heads, self.head_dim, self.d_model).flatten(2), p=2, dim=2)
        gram_heads = torch.bmm(qkv_heads, qkv_heads.transpose(1, 2))
        inter_head_loss = ((gram_heads - self.eye_num_heads) ** 2).mean() * inter_head_strength

        eeo_loss = proj_weights.new_zeros(())
        if self.use_disentangled_proj and eeo_strength > 0.0:
            w_endo_n = F.normalize(self.endo_proj.weight, p=2, dim=0)
            w_exo_n = F.normalize(self.exo_proj.weight, p=2, dim=0)
            cross_gram = torch.matmul(w_endo_n.t(), w_exo_n)
            proj_eeo = (cross_gram ** 2).mean() * float(self.lookback)
            eeo_loss = (proj_eeo + (hidden_eeo if hidden_eeo is not None else 0.0)) * eeo_strength

        return ortho_loss + inter_head_loss + eeo_loss


InvertedCustomTransformer = InvertedCustomTransformerV11
EncoderDecoderTransformer = InvertedCustomTransformerV11
ZeroInflatedGatedHead = ZeroInflatedGatedHeadV11


def compute_peak_aware_composite_loss(pred, target, alpha=0.5, beta=0.05,
                                      peak_threshold_scaled=None, peak_weight=0.25,
                                      under_asym=0.25, balanced_huber=True):
    """
    Scale-Balanced Peak-Aware Composite Forecast Loss (v11 Upgrade).

    When `balanced_huber=True`, rescales Smooth L1 by `2 * beta` so its quadratic region
    (`|e| <= beta`) matches MSE `1:1`, preventing Huber/L1 gradient dominance from pulling
    predictions toward the conditional median on skewed high-growth EV demand grids.
    """
    sq_err = (pred - target) ** 2
    huber_raw = F.smooth_l1_loss(pred, target, beta=beta, reduction='none')
    huber_term = (2.0 * float(beta)) * huber_raw if balanced_huber else huber_raw
    base = alpha * sq_err + (1.0 - alpha) * huber_term
    if peak_threshold_scaled is not None and peak_weight > 0.0:
        is_peak = (target >= peak_threshold_scaled).float()
        is_under = (pred < target).float()
        w = 1.0 + peak_weight * is_peak * (1.0 + under_asym * is_under)
        return (w * base).mean()
    return base.mean()


def compute_composite_forecast_loss(pred, target, alpha=0.5, beta=0.05, balanced_huber=True):
    """Unweighted scale-balanced composite forecast loss helper."""
    return compute_peak_aware_composite_loss(
        pred, target, alpha=alpha, beta=beta,
        peak_threshold_scaled=None, peak_weight=0.0,
        balanced_huber=balanced_huber,
    )
