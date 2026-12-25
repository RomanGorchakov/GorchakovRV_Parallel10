"""Последовательное решение двумерного нелинейного уравнения."""
import argparse
import time
import numpy as np
from common import parameters, u_init, boundary_value, save_npz

def solve(nx=None, ny=None, m_steps=None, snapshots=True):
    p = parameters()
    nx = p["Nx"] if nx is None else nx
    ny = p["Ny"] if ny is None else ny
    m_steps = p["M"] if m_steps is None else m_steps
    if nx < 2 or ny < 2 or m_steps < 1:
        raise ValueError("Требуются Nx, Ny >= 2 и M >= 1")

    x, hx = np.linspace(p["a"], p["b"], nx + 1, retstep=True)
    y, hy = np.linspace(p["c"], p["d"], ny + 1, retstep=True)
    t, tau = np.linspace(p["t0"], p["T"], m_steps + 1, retstep=True)
    X, Y = np.meshgrid(x, y, indexing="ij")
    u = u_init(X, Y, p["eps"]).astype(np.float64)
    u[[0, -1], :] = 0.33
    u[:, [0, -1]] = 0.33
    v = np.empty_like(u)

    stride = max(1, m_steps // 100)
    frames = [u.copy()] if snapshots else []
    frame_times = [t[0]] if snapshots else []

    start = time.perf_counter()
    for m in range(m_steps):
        center = u[1:-1, 1:-1]
        left, right = u[:-2, 1:-1], u[2:, 1:-1]
        down, up = u[1:-1, :-2], u[1:-1, 2:]
        d2x = (right - 2.0*center + left) / hx**2
        d2y = (up - 2.0*center + down) / hy**2
        d1x = (right - left) / (2.0*hx)
        d1y = (up - down) / (2.0*hy)
        v[1:-1, 1:-1] = center + tau * (
            p["eps"] * (d2x + d2y) + center * (d1x + d1y) + center**3
        )
        v[0, :] = v[-1, :] = 0.33
        v[:, 0] = v[:, -1] = 0.33
        u, v = v, u
        if snapshots and ((m + 1) % stride == 0 or m + 1 == m_steps):
            frames.append(u.copy())
            frame_times.append(t[m + 1])
    elapsed = time.perf_counter() - start

    if snapshots:
        save_npz("sequential", x, y, np.asarray(frame_times),
                 np.asarray(frames), elapsed_seconds=elapsed,
                 Nx=nx, Ny=ny, M=m_steps)
    return elapsed, x, y, u

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int)
    ap.add_argument("--ny", type=int)
    ap.add_argument("--m", type=int)
    ap.add_argument("--no-snapshots", action="store_true")
    args = ap.parse_args()
    elapsed, _, _, u = solve(args.nx, args.ny, args.m,
                             snapshots=not args.no_snapshots)
    print(f"SEQ_SECONDS={elapsed:.9f} U_MIN={u.min():.9e} U_MAX={u.max():.9e}")

if __name__ == "__main__":
    main()
