import argparse
import time
from pathlib import Path

import torch
import pandas as pd


def lorentz_normalize(x, K=1.0):
    spatial = x[..., 1:]
    spatial_norm_sq = (spatial ** 2).sum(dim=-1, keepdim=True)
    time_coord = torch.sqrt(K + spatial_norm_sq)
    return torch.cat([time_coord, spatial], dim=-1)


def full_attention(q, k, v, tau=1.0):
    # q: [N, d+1], k: [M, d+1], v: [M, d]
    # Lorentz inner product: -q0 k0 + q_spatial k_spatial
    score = -q[:, :1] @ k[:, :1].T + q[:, 1:] @ k[:, 1:].T
    score = score / tau
    attn = torch.softmax(score, dim=-1)
    return attn @ v


def positive_random_features(x, omega, tau=1.0):
    # Simple positive random features for the projected spatial kernel.
    # x: [N, d+1], use spatial part plus time-dependent scaling.
    spatial = x[:, 1:] / (tau ** 0.5)
    time = x[:, :1]

    proj = spatial @ omega.T
    # This follows the projected hyperbolic positive feature idea:
    # exp((K - x0^2)/(2 tau)) * exp(omega^T x_spatial / sqrt(tau)) / sqrt(m)
    # K is set to 1 here.
    scale = torch.exp((1.0 - time.pow(2)) / (2.0 * tau))
    phi = scale * torch.exp(proj) / (omega.shape[0] ** 0.5)
    return phi


def linear_attention(q, k, v, omega, tau=1.0, eps=1e-6):
    phi_q = positive_random_features(q, omega, tau=tau)  # [N, m]
    phi_k = positive_random_features(k, omega, tau=tau)  # [M, m]

    kv = phi_k.T @ v          # [m, d]
    z = phi_k.sum(dim=0)      # [m]
    numerator = phi_q @ kv    # [N, d]
    denominator = phi_q @ z   # [N]
    return numerator / (denominator[:, None] + eps)


def benchmark_one(N, M, d, m, device, tau, mode, repeat=5):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    q = torch.randn(N, d + 1, device=device)
    k = torch.randn(M, d + 1, device=device)
    v = torch.randn(M, d, device=device)

    q = lorentz_normalize(q)
    k = lorentz_normalize(k)

    omega = torch.randn(m, d, device=device)

    # warmup: forward only, to avoid measuring first-call overhead
    with torch.no_grad():
        for _ in range(2):
            if mode == "full":
                out = full_attention(q, k, v, tau=tau)
            else:
                out = linear_attention(q, k, v, omega, tau=tau)
            torch.cuda.synchronize()

    times = []
    peak_mems = []

    for _ in range(repeat):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        q = q.detach().clone().requires_grad_(True)
        k = k.detach().clone().requires_grad_(True)
        v = v.detach().clone().requires_grad_(True)

        torch.cuda.synchronize()
        start = time.time()

        if mode == "full":
            out = full_attention(q, k, v, tau=tau)
        else:
            out = linear_attention(q, k, v, omega, tau=tau)

        loss = out.square().mean()
        loss.backward()

        torch.cuda.synchronize()
        elapsed = time.time() - start

        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)

        times.append(elapsed)
        peak_mems.append(peak_mem)

    return sum(times) / len(times), max(peak_mems)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--m", type=int, default=64)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--out", default="results/scaling/full_vs_linear_attention.csv")
    args = parser.parse_args()

    device = torch.device(args.device)

    # Use equal users/items for controlled comparison.
    # Start modestly because full attention is quadratic.
    sizes = [1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000]

    rows = []

    for S in sizes:
        N = S
        M = S

        for mode in ["linear", "full"]:
            try:
                print(f"Running mode={mode}, N=M={S}")
                t, mem = benchmark_one(
                    N=N,
                    M=M,
                    d=args.d,
                    m=args.m,
                    device=device,
                    tau=args.tau,
                    mode=mode,
                    repeat=args.repeat,
                )
                rows.append({
                    "mode": mode,
                    "N": N,
                    "M": M,
                    "pairs_NM": N * M,
                    "d": args.d,
                    "m": args.m,
                    "time_sec": t,
                    "peak_mem_GB": mem,
                    "status": "ok",
                })
                print(f"  time={t:.4f}s, peak_mem={mem:.4f}GB")
            except RuntimeError as e:
                msg = str(e).split("\n")[0]
                rows.append({
                    "mode": mode,
                    "N": N,
                    "M": M,
                    "pairs_NM": N * M,
                    "d": args.d,
                    "m": args.m,
                    "time_sec": None,
                    "peak_mem_GB": None,
                    "status": "OOM_or_error: " + msg[:120],
                })
                print(f"  failed: {msg}")
                torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
