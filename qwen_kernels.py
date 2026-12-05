"""BF16 pointwise kernels for the compact Qwen3 decoder."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms(X, W, Y, WIDTH: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * WIDTH + col, col < WIDTH, other=0.0).to(tl.float32)
    w = tl.load(W + col, col < WIDTH, other=0.0)
    norm = (x * tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)).to(tl.bfloat16)
    tl.store(Y + row * WIDTH + col, norm * w, col < WIDTH)


@triton.jit
def _rope_norm(
    X,
    WQ,
    WK,
    COS,
    SIN,
    Q,
    K,
    D: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    EPS: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, D)
    offset = row * (HQ + 2 * HK) * D + head * D
    x = tl.load(X + offset + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    if head < HQ:
        w = tl.load(WQ + col)
    else:
        w = tl.load(WK + col)
    y = ((x * inv).to(tl.bfloat16) * w).to(tl.bfloat16)
    other = tl.gather(y, (col + D // 2) % D, axis=0)
    other = tl.where(col < D // 2, -other, other)
    cosine = tl.load(COS + row * D + col)
    sine = tl.load(SIN + row * D + col)
    result = (y * cosine).to(tl.bfloat16) + (other * sine).to(tl.bfloat16)
    if head < HQ:
        tl.store(Q + (row * HQ + head) * D + col, result)
    else:
        tl.store(K + (row * HK + head - HQ) * D + col, result)


@triton.jit
def _swiglu(X, Y, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    base = row * 2 * WIDTH + col
    gate = tl.load(X + base, col < WIDTH, other=0.0).to(tl.float32)
    up = tl.load(X + base + WIDTH, col < WIDTH, other=0.0)
    silu = (gate * tl.sigmoid(gate)).to(tl.bfloat16)
    tl.store(Y + row * WIDTH + col, silu * up, col < WIDTH)


def rms(x, layer):
    out = torch.empty_like(x)
    width = x.size(-1)
    _rms[(x.shape[0],)](
        x,
        layer.weight,
        out,
        width,
        layer.variance_epsilon,
        triton.next_power_of_2(width),
    )
    return out


def qkv_rope(projected, att, cos, sin, widths, dim):
    rows = projected.size(0)
    hq, hk = widths[0] // dim, widths[1] // dim
    q = projected.new_empty((rows, hq, dim))
    k = projected.new_empty((rows, hk, dim))
    _rope_norm[(rows, hq + hk)](
        projected,
        att.q_norm.weight,
        att.k_norm.weight,
        cos,
        sin,
        q,
        k,
        dim,
        hq,
        hk,
        att.q_norm.variance_epsilon,
        enable_fp_fusion=False,
    )
    return q, k, projected[:, widths[0] + widths[1] :].reshape(rows, hk, dim)


def swiglu(x):
    rows, width = x.shape[0], x.shape[1] // 2
    out = x.new_empty((rows, width))
    _swiglu[(rows, triton.cdiv(width, 1024))](x, out, width, 1024)
    return out
@triton.jit
def _store_prompt_kv(K, V, KC, VC, SLOTS, POS, CONTEXT: tl.constexpr,
                     WIDTH: tl.constexpr, KSTRIDE: tl.constexpr, VSTRIDE: tl.constexpr,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    dst = (tl.load(SLOTS + row) * CONTEXT + tl.load(POS + row)) * WIDTH + col
    k = tl.load(K + row * KSTRIDE + col, col < WIDTH, other=0)
    v = tl.load(V + row * VSTRIDE + col, col < WIDTH, other=0)
    tl.store(KC + dst, k, col < WIDTH)
    tl.store(VC + dst, v, col < WIDTH)


def store_prompt_kv(keys, values, slots, positions, k, v):
    width = keys.shape[-1] * keys.shape[-2]
    _store_prompt_kv[(slots.numel(),)](k, v, keys, values, slots, positions,
                                      keys.shape[1], width, k.stride(0), v.stride(0),
                                      triton.next_power_of_2(width))

@triton.jit
def _residual_rms(H, UPDATE, W, SUM, NORM, WIDTH: tl.constexpr, EPS: tl.constexpr,
                  BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    idx = row * WIDTH + col
    h = tl.load(H + idx, col < WIDTH, other=0).to(tl.float32)
    u = tl.load(UPDATE + idx, col < WIDTH, other=0).to(tl.float32)
    residual = (h + u).to(tl.bfloat16)
    tl.store(SUM + idx, residual, col < WIDTH)
    x = residual.to(tl.float32)
    y = (x * tl.rsqrt(tl.sum(x*x, axis=0) / WIDTH + EPS)).to(tl.bfloat16)
    tl.store(NORM + idx, y * tl.load(W + col, col < WIDTH, other=0), col < WIDTH)


def residual_rms(hidden, update, layer):
    residual, norm = torch.empty_like(hidden), torch.empty_like(hidden)
    width = hidden.shape[-1]
    _residual_rms[(hidden.shape[0],)](hidden, update, layer.weight, residual, norm,
                                     width, layer.variance_epsilon, triton.next_power_of_2(width))
    return residual, norm
