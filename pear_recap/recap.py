"""ReCAP: Residual Caching for Approximate Attention (Section 4.2).

Wan2.1 (`ReCAPWan`):
  * keys ranked by their contribution sum_r p_rt^2 sigma_rt^2 to the variance of a sampled
    output on ~257 probe rows; the top L/16 are exact and one key of every group of four of
    the rest (sequence order) is sampled with weight four; the two parts are merged through
    their log-sum-exp (Equation 4);
  * a per-head gate on probe rows: easy heads use the sparse output, teach heads get a residual
    correction, hard heads use dense attention for the rest of the generation;
  * in the conditional pass, teach heads are computed exactly (top + sample + the other three
    quarters) and the residual r = o* - o_sparse is stored in 4 bits; in the unconditional pass
    of the same step they use o_sparse + g * r + b, with g, b fitted by ridge regression on
    probe rows and validated on held-out probe rows.

HunyuanVideo (`ReCAPHunyuan`):
  * video tokens are split into two halves along a 3-D Morton curve; heads whose one-half error
    is lowest (up to 12% of the total error, 43-72% of the heads) are approximated, the rest dense;
  * at an anchor step an approximated head attends to both halves and the text exactly and
    stores r = (o_h1 - o_h0) / 2 and w; between anchors it attends to one half (alternating)
    with weight two plus the exact text and adds 2(1 - w) r~ (after h0) or -2 w r~ (after h1),
    with r~ = g^(dt / da) r;
  * the anchor period is 4, 6 or 8 steps depending on how stable the residual is.
"""

import json
import math
from dataclasses import dataclass
from typing import Optional

import torch

from .attention import LOG2, LOG4, attn_lse, gather_keys, merge_lse
from .quant import dequantize_4bit, quantize_4bit


@dataclass
class ReCAPConfig:
    # Wan2.1: error-ranked keys + stratified sample
    top_divisor: int = 16  # top L/16 keys are exact
    group: int = 4  # one key in every `group` of the rest is sampled with weight `group`
    num_rank_probes: int = 257  # probe queries for the key ranking
    num_fit_probes: int = 601  # probe rows (L/601 apart) for the gate and the ridge fit
    rank_refresh: float = 88.0  # re-rank keys when the timestep moved by this much
    split_refresh: float = 260.0  # re-split heads when the timestep moved by this much
    # Wan2.1 head gate and residual fit. The report does not list these values; the defaults were picked
    # with a small sweep on clip W1 (see README).
    tau_easy: float = 0.10  # relative probe error below which a head is easy
    tau_hard: float = 0.10  # held-out relative error of a corrected teach head above which it becomes hard
    ridge: float = 1.0  # ridge strength, relative to the mean per-channel variance of the residual
    gain_min: float = -0.3
    gain_max: float = 1.5
    # HunyuanVideo: Morton halves and residual anchors
    approx_err_frac: float = 0.12
    approx_min_frac: float = 0.43
    approx_max_frac: float = 0.72
    corr_low: float = 0.78
    corr_high: float = 0.93
    period_short: int = 4
    period_mid: int = 6
    period_long: int = 8
    anchor_stagger: int = 4  # first anchor of layer l at its (l mod anchor_stagger)-th sparse step
    num_split_probes: int = 257
    logging_file: Optional[str] = None  # optional JSON-lines log of head splits and anchors


# ----------------------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------------------
def evenly_spaced(n, length, device):
    return torch.linspace(0, length - 1, min(n, length), device=device).round().long()


def hash_u32(*xs):
    """Integer hash of int64 tensors / ints (splitmix-style mixing, kept within 32 bits)."""
    h = torch.zeros_like(xs[0]) if torch.is_tensor(xs[0]) else 0
    for x in xs:
        h = (h ^ (x * 0x9E3779B1)) & 0xFFFFFFFF
        h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        h = h ^ (h >> 16)
    return h


def log_event(cfg, **entry):
    if cfg.logging_file is not None:
        with open(cfg.logging_file, "a") as f:
            f.write(json.dumps(entry) + "\n")


def rms(x, dims):
    return x.float().pow(2).mean(dim=dims).sqrt()


@torch.no_grad()
def key_scores(q_probe, k, v, head_chunk=8):
    """s_t = sum_r p_rt^2 ||v_t - o_r||^2 / d for every key t, on probe rows r.

    q_probe: (1, H, R, D), k/v: (1, H, L, D). Returns (H, L) fp32.
    """
    _, H, R, D = q_probe.shape
    scores = []
    for h0 in range(0, H, head_chunk):
        hs = slice(h0, h0 + head_chunk)
        qp, kk, vv = q_probe[0, hs].float(), k[0, hs].float(), v[0, hs].float()
        p = torch.softmax(qp @ kk.transpose(-1, -2) * D**-0.5, dim=-1)  # (h, R, L)
        o = p @ vv  # (h, R, D)
        p2 = p * p
        # ||v_t - o_r||^2 = ||v_t||^2 - 2 v_t . o_r + ||o_r||^2
        s = p2.sum(1) * (vv**2).sum(-1)
        s += (p2 * (o**2).sum(-1, keepdim=True)).sum(1)
        s -= 2 * (vv * (p2.transpose(1, 2) @ o)).sum(-1)
        scores.append(s / D)
    return torch.cat(scores, 0)


def split_top_rest(scores, n_top):
    """Top-n keys per head (sorted by position) and the remaining keys in sequence order."""
    top = scores.topk(n_top, dim=-1).indices.sort(dim=-1).values
    is_top = torch.zeros_like(scores, dtype=torch.int8).scatter_(-1, top, 1)
    rest = torch.argsort(is_top, dim=-1, stable=True)[:, : scores.shape[-1] - n_top]
    return top, rest


def stratified_draw(rest, group, counter, phase):
    """Split `rest` (H, R) into groups of `group` consecutive keys and draw one per group.

    The draw is a hash of the group index, a per-layer phase and a step counter, so each step
    samples different keys. Returns (sampled (H, G), not sampled (H, G*(group-1))).
    """
    H, R = rest.shape
    G = R // group
    groups = rest[:, : G * group].view(H, G, group)
    gidx = torch.arange(G, device=rest.device, dtype=torch.int64)
    pick = hash_u32(gidx, phase, counter) % group  # (G,)
    others = (pick[:, None] + torch.arange(1, group, device=rest.device)) % group  # (G, group-1)
    sampled = groups.gather(2, pick.view(1, G, 1).expand(H, G, 1)).squeeze(-1)
    not_sampled = groups.gather(2, others.view(1, G, group - 1).expand(H, G, group - 1)).reshape(H, -1)
    return sampled, not_sampled


@torch.no_grad()
def ridge_gain_bias(x, y, ridge, gain_min, gain_max):
    """Per-channel fit y ~ g * x + b; the ridge term shrinks each g_c toward one global gain.

    x, y: (N, R, D) (heads, rows, channels). Returns g, b of shape (N, 1, D).
    """
    xm, ym = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    xc, yc = x - xm, y - ym
    sxx = (xc * xc).sum(1, keepdim=True)
    sxy = (xc * yc).sum(1, keepdim=True)
    g_global = sxy.sum(-1, keepdim=True) / sxx.sum(-1, keepdim=True).clamp_min(1e-12)
    lam = ridge * sxx.mean(-1, keepdim=True).clamp_min(1e-12)
    g = ((sxy + lam * g_global) / (sxx + lam)).clamp(gain_min, gain_max)
    b = ym - g * xm
    return g, b


# ----------------------------------------------------------------------------------------
# Wan2.1: error-ranked keys + stratified sample, head gate, residual across the CFG pair
# ----------------------------------------------------------------------------------------
EASY, TEACH, HARD = 0, 1, 2


class ReCAPWan:
    def __init__(self, cfg: ReCAPConfig, layer_idx: int):
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.phase = 7919 * (layer_idx + 1)
        self.counter = 0  # advances once per denoising step (both CFG passes share the draw)
        self.last_t = None
        self.top = self.rest = None
        self.rank_t = None
        self.head_class = None  # (H,) EASY / TEACH / HARD; HARD is permanent
        self.split_t = None
        self.residual = None  # Packed4bit residual of the teach heads, from the conditional pass
        self.residual_heads = None

    # ---- sparse pieces --------------------------------------------------------------------
    def rank_keys(self, q, k, v, t):
        cfg = self.cfg
        L = q.shape[2]
        probes = evenly_spaced(cfg.num_rank_probes, L, q.device)
        scores = key_scores(q[:, :, probes], k, v)
        n_top = L // cfg.top_divisor
        n_top += (L - n_top) % cfg.group  # make the rest a whole number of groups
        self.top, self.rest = split_top_rest(scores, n_top)
        self.rank_t = t

    def sparse_parts(self, q, k, v, heads, sampled):
        """Exact attention over the top keys and the sampled keys of `heads`."""
        qh, kh, vh = q[:, heads], k[:, heads], v[:, heads]
        o_top, z_top = attn_lse(qh, gather_keys(kh, self.top[heads]), gather_keys(vh, self.top[heads]))
        o_smp, z_smp = attn_lse(qh, gather_keys(kh, sampled[heads]), gather_keys(vh, sampled[heads]))
        return o_top, z_top, o_smp, z_smp

    def split_heads(self, q, k, v, sampled, t):
        """Gate: relative error of the sparse output on held-out probe rows, per head."""
        H, L = q.shape[1], q.shape[2]
        rows = evenly_spaced(self.cfg.num_fit_probes, L, q.device)[1::2]
        qp = q[:, :, rows]
        o_ex, _ = attn_lse(qp, k, v)
        heads = torch.arange(H, device=q.device)
        o_top, z_top, o_smp, z_smp = self.sparse_parts(qp, k, v, heads, sampled)
        o_sp, _ = merge_lse(o_top, z_top, o_smp, z_smp + LOG4)
        rel = (rms(o_sp - o_ex.float(), (0, 2, 3)) / rms(o_ex, (0, 2, 3)).clamp_min(1e-6)).tolist()
        old = self.head_class
        self.head_class = [
            HARD if (old is not None and old[h] == HARD) else (EASY if rel[h] < self.cfg.tau_easy else TEACH)
            for h in range(H)
        ]
        self.split_t = t
        log_event(self.cfg, event="split", layer=self.layer_idx, timestep=t,
                  easy=self.head_class.count(EASY), teach=self.head_class.count(TEACH), hard=self.head_class.count(HARD))

    # ---- main entry -----------------------------------------------------------------------
    @torch.no_grad()
    def __call__(self, q, k, v, t):
        """q, k, v: (1, H, L, D); t: float timestep. Returns (1, H, L, D)."""
        cfg = self.cfg
        _, H, L, D = q.shape
        first_pass = t != self.last_t  # conditional branch; the second call at t is unconditional
        self.last_t = t
        if first_pass:
            self.counter += 1
        if self.top is None or (first_pass and self.rank_t - t >= cfg.rank_refresh):
            self.rank_keys(q, k, v, t)
        sampled, not_sampled = stratified_draw(self.rest, cfg.group, self.counter, self.phase)
        if self.head_class is None or (first_pass and self.split_t - t >= cfg.split_refresh):
            self.split_heads(q, k, v, sampled, t)

        out = torch.empty_like(q)
        sparse_heads = [h for h in range(H) if self.head_class[h] != HARD]
        teach = [h for h in sparse_heads if self.head_class[h] == TEACH]
        newly_hard = []

        if sparse_heads:
            hs = torch.tensor(sparse_heads, device=q.device)
            o_top, z_top, o_smp, z_smp = self.sparse_parts(q, k, v, hs, sampled)
            o_sp, _ = merge_lse(o_top, z_top, o_smp, z_smp + LOG4)  # Equation (4)
            out[:, hs] = o_sp.to(q.dtype)

            if teach:
                pos = torch.tensor([sparse_heads.index(h) for h in teach], device=q.device)
                th = torch.tensor(teach, device=q.device)
                if first_pass:
                    # Exact output: also attend to the three quarters of non-sampled keys.
                    o_rest, z_rest = attn_lse(
                        q[:, th], gather_keys(k[:, th], not_sampled[th]), gather_keys(v[:, th], not_sampled[th])
                    )
                    o_ts, z_ts = merge_lse(o_top[:, pos], z_top[:, pos], o_smp[:, pos], z_smp[:, pos])
                    o_exact, _ = merge_lse(o_ts, z_ts, o_rest, z_rest)
                    self.residual = quantize_4bit((o_exact - o_sp[:, pos])[0])
                    self.residual_heads = teach
                    out[:, th] = o_exact.to(q.dtype)
                elif self.residual is not None and self.residual_heads == teach:
                    newly_hard = self.apply_residual(q, k, v, out, o_sp[:, pos], th)
                if not first_pass:
                    self.residual = None  # a residual serves one guidance pair

        dense_heads = [h for h in range(H) if self.head_class[h] == HARD or h in newly_hard]
        if dense_heads:
            hd = torch.tensor(dense_heads, device=q.device)
            out[:, hd] = attn_lse(q[:, hd], k[:, hd], v[:, hd])[0]
        return out

    def apply_residual(self, q, k, v, out, o_sp, th):
        """Unconditional pass: o_sparse + g * r + b, with (g, b) fitted on probe rows.
        Teach heads whose corrected held-out error stays high become hard. Returns them."""
        cfg = self.cfg
        L = q.shape[2]
        rows = evenly_spaced(cfg.num_fit_probes, L, q.device)
        o_ex, _ = attn_lse(q[:, th][:, :, rows], k[:, th], v[:, th])
        y = (o_ex.float() - o_sp[:, :, rows])[0]  # true error of the sparse output
        x = dequantize_4bit(self.residual, torch.float32, rows=rows)  # stored residual
        g, b = ridge_gain_bias(x[:, 0::2], y[:, 0::2], cfg.ridge, cfg.gain_min, cfg.gain_max)
        held_err = rms(y[:, 1::2] - (g * x[:, 1::2] + b), (1, 2)) / rms(o_ex[0, :, 1::2], (1, 2)).clamp_min(1e-6)

        r = dequantize_4bit(self.residual, torch.float32)
        out[:, th] = (o_sp[0] + g * r + b).unsqueeze(0).to(out.dtype)

        errs = held_err.tolist()
        newly_hard = [h for h, err in zip(th.tolist(), errs) if err > cfg.tau_hard]
        log_event(cfg, event="fit", layer=self.layer_idx, heads=th.tolist(), held_out_error=[round(e, 4) for e in errs])
        for h in newly_hard:
            self.head_class[h] = HARD
        return newly_hard


# ----------------------------------------------------------------------------------------
# HunyuanVideo: Morton halves and residual anchors across denoising steps
# ----------------------------------------------------------------------------------------
def morton_halves(num_frames, height, width, device, seed=0x5EED):
    """Order video tokens along a 3-D Morton curve over (width, height, frame) and split them into
    two halves by alternating positions along the curve, with a hashed parity per pair.

    Token index = (f * height + y) * width + x, as in the HunyuanVideo patchification.
    Returns (h0, h1), each a sorted LongTensor of token indices.
    """
    f, y, x = torch.meshgrid(
        torch.arange(num_frames), torch.arange(height), torch.arange(width), indexing="ij"
    )
    f, y, x = f.flatten(), y.flatten(), x.flatten()
    code = torch.zeros_like(x)
    bits = max(num_frames, height, width).bit_length()
    for bit in range(bits):
        code |= ((x >> bit) & 1) << (3 * bit)
        code |= ((y >> bit) & 1) << (3 * bit + 1)
        code |= ((f >> bit) & 1) << (3 * bit + 2)
    curve = torch.argsort(code)
    pos = torch.arange(curve.numel())
    parity = hash_u32(pos // 2, seed) & 1
    half = (pos % 2) ^ parity
    h0 = curve[half == 0].sort().values
    h1 = curve[half == 1].sort().values
    return h0.to(device), h1.to(device)


class ReCAPHunyuan:
    def __init__(self, cfg: ReCAPConfig, layer_idx: int, halves):
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.halves = halves  # (h0, h1) token indices of the video
        self.approx = self.dense = None
        self.split_t = None
        self.first_anchor_step = layer_idx % max(1, cfg.anchor_stagger)
        self.sparse_steps = 0
        self.steps_since_anchor = 0
        self.period = cfg.period_short
        # residual memory
        self.r = None  # Packed4bit (n_approx, Lv, D)
        self.w = None  # (n_approx, Lv, 1) weight of half h0 at the anchor
        self.gain = None  # (n_approx, 1, D) per-channel gain between consecutive anchors
        self.t_anchor = None
        self.delta_a = None

    # ---- pieces -----------------------------------------------------------------------------
    def half_attention(self, qa, ka, va, which, o_txt, z_txt):
        """One Morton half with weight 1, merged with the text at weight 1/2. The normalized
        output equals the half at weight 2 plus the exact text."""
        idx = self.halves[which]
        o, z = attn_lse(qa, ka.index_select(2, idx), va.index_select(2, idx))
        return merge_lse(o, z, o_txt, z_txt - LOG2)

    def split_heads(self, q, k, v, Lv, Lvalid, t):
        cfg = self.cfg
        H = q.shape[1]
        rows = evenly_spaced(cfg.num_split_probes, Lv, q.device)
        qp = q[:, :, rows]
        o_ex, _ = attn_lse(qp, k[:, :, :Lvalid], v[:, :, :Lvalid])
        o_txt, z_txt = attn_lse(qp, k[:, :, Lv:Lvalid], v[:, :, Lv:Lvalid])
        err = torch.zeros(H, device=q.device)
        for which in (0, 1):
            o_half, _ = self.half_attention(qp, k, v, which, o_txt, z_txt)
            err += (o_half - o_ex.float()).pow(2).sum((0, 2, 3))
        order = err.argsort()
        frac = err[order].cumsum(0) / err.sum().clamp_min(1e-12)
        n = int((frac <= cfg.approx_err_frac).sum().item())
        n = min(max(n, math.ceil(cfg.approx_min_frac * H)), math.floor(cfg.approx_max_frac * H))
        approx = sorted(order[:n].tolist())
        changed = approx != self.approx
        self.approx = approx
        self.dense = [h for h in range(H) if h not in approx]
        self.split_t = t
        log_event(cfg, event="split", layer=self.layer_idx, timestep=t, approximated=len(approx), heads=H)
        if changed:  # residuals of a different head set cannot be reused
            self.r = self.w = self.gain = self.t_anchor = self.delta_a = None

    def store_anchor(self, o0, o1, w, t):
        cfg = self.cfg
        r_new = ((o1 - o0) / 2)[0]  # (n_approx, Lv, D)
        if self.r is not None:
            r_old = dequantize_4bit(self.r, torch.float32)
            # per-channel gain between consecutive anchors
            num = (r_new * r_old).sum(1, keepdim=True)
            self.gain = (num / (r_old * r_old).sum(1, keepdim=True).clamp_min(1e-12)).clamp(0.0, cfg.gain_max)
            # stability of the residual sets the anchor period
            corr = (num.sum(-1) / (r_new.flatten(1).norm(dim=1) * r_old.flatten(1).norm(dim=1)).clamp_min(1e-12)[:, None])
            med = corr.flatten().median().item()
            self.period = cfg.period_short if med < cfg.corr_low else (cfg.period_long if med > cfg.corr_high else cfg.period_mid)
            self.delta_a = self.t_anchor - t
        log_event(cfg, event="anchor", layer=self.layer_idx, timestep=t, period=self.period)
        self.r = quantize_4bit(r_new)
        self.w = w[0].to(torch.bfloat16)
        self.t_anchor = t
        self.steps_since_anchor = 0

    # ---- main entry -------------------------------------------------------------------------
    @torch.no_grad()
    def __call__(self, q, k, v, t, Lv, n_text, n_pad):
        """q, k, v: (1, H, L, D) with L = Lv + n_text + n_pad. Returns (1, H, L, D)."""
        cfg = self.cfg
        Lvalid = Lv + n_text
        first_step = self.approx is None

        # Anchor schedule: first anchor staggered across layers, then every `period` steps.
        if self.r is None:
            anchor = self.sparse_steps >= self.first_anchor_step
        else:
            self.steps_since_anchor += 1
            anchor = self.steps_since_anchor >= self.period
        self.sparse_steps += 1
        if first_step or (anchor and self.split_t - t >= cfg.split_refresh):
            self.split_heads(q, k, v, Lv, Lvalid, t)
            if self.r is None and not first_step:
                anchor = True

        out = torch.empty_like(q)
        # Text rows: exact over all valid tokens. Padding rows: attend only to padding.
        out[:, :, Lv:Lvalid] = attn_lse(q[:, :, Lv:Lvalid], k[:, :, :Lvalid], v[:, :, :Lvalid])[0]
        if n_pad > 0:
            out[:, :, Lvalid:] = attn_lse(q[:, :, Lvalid:], k[:, :, Lvalid:], v[:, :, Lvalid:])[0]
        # Dense heads: exact attention for video rows.
        if self.dense:
            hd = torch.tensor(self.dense, device=q.device)
            out[:, hd, :Lv] = attn_lse(q[:, hd, :Lv], k[:, hd, :Lvalid], v[:, hd, :Lvalid])[0]

        ha = torch.tensor(self.approx, device=q.device)
        qa, ka, va = q[:, ha, :Lv], k[:, ha], v[:, ha]
        o_txt, z_txt = attn_lse(qa, ka[:, :, Lv:Lvalid], va[:, :, Lv:Lvalid])

        if anchor or self.r is None:
            # Exact: both halves and the text. Before a layer's first anchor this is also exact.
            o0, z0 = self.half_attention(qa, ka, va, 0, o_txt, z_txt)
            o1, z1 = self.half_attention(qa, ka, va, 1, o_txt, z_txt)
            w = torch.sigmoid(z0 - z1).unsqueeze(-1)
            out[:, ha, :Lv] = (w * o0 + (1 - w) * o1).to(q.dtype)
            if anchor:
                self.store_anchor(o0, o1, w, t)
        else:
            which = self.steps_since_anchor % 2  # h1 right after the anchor, then alternate
            o_half, _ = self.half_attention(qa, ka, va, which, o_txt, z_txt)
            r = dequantize_4bit(self.r, torch.float32)
            if self.gain is not None and self.delta_a:
                r = r * self.gain.clamp_min(1e-4).pow((self.t_anchor - t) / self.delta_a)
            w = self.w.float()
            corr = 2 * (1 - w) * r if which == 0 else -2 * w * r
            out[:, ha, :Lv] = (o_half[0] + corr).unsqueeze(0).to(q.dtype)
        return out
