"""MPI-решатель: одномерная (x) или двумерная декомпозиция."""
import argparse
import json
import time
import numpy as np
from mpi4py import MPI
from common import parameters, u_init, save_npz

def split_counts(total, parts):
    q, r = divmod(total, parts)
    counts = np.array([q + (k < r) for k in range(parts)], dtype=np.int32)
    displs = np.zeros(parts, dtype=np.int32)
    if parts > 1:
        displs[1:] = np.cumsum(counts[:-1], dtype=np.int64)
    return counts, displs



def exchange_halos(cart, u, mode, neg_x, pos_x, neg_y, pos_y):
    # Обмен по направлению X
    if mode in ("1d", "2d"):
        cart.Sendrecv(
            sendbuf=u[-2, 1:-1].copy(),
            dest=pos_x,
            sendtag=10,
            recvbuf=u[0, 1:-1],
            source=neg_x,
            recvtag=10
        )

        cart.Sendrecv(
            sendbuf=u[1, 1:-1].copy(),
            dest=neg_x,
            sendtag=11,
            recvbuf=u[-1, 1:-1],
            source=pos_x,
            recvtag=11
        )

    # Обмен по направлению Y
    if mode == "2d":
        # Получение данных от соседа по отрицательному Y
        temp_send = u[1:-1, -2].copy()
        temp_recv = np.empty(u.shape[0] - 2, dtype=np.float64)

        cart.Sendrecv(
            sendbuf=temp_send,
            dest=pos_y,
            sendtag=20,
            recvbuf=temp_recv,
            source=neg_y,
            recvtag=20
        )

        if neg_y != MPI.PROC_NULL:
            u[1:-1, 0] = temp_recv

        # Получение данных от соседа по положительному Y
        temp_send = u[1:-1, 1].copy()
        temp_recv = np.empty(u.shape[0] - 2, dtype=np.float64)

        cart.Sendrecv(
            sendbuf=temp_send,
            dest=neg_y,
            sendtag=21,
            recvbuf=temp_recv,
            source=pos_y,
            recvtag=21
        )

        if pos_y != MPI.PROC_NULL:
            u[1:-1, -1] = temp_recv


def solve(mode="1d", nx=None, ny=None, m_steps=None, comm_world=MPI.COMM_WORLD,
          output=True):
    p = parameters()
    nx = p["Nx"] if nx is None else nx
    ny = p["Ny"] if ny is None else ny
    m_steps = p["M"] if m_steps is None else m_steps
    size = comm_world.Get_size()
    if mode == "1d":
        dims = [size, 1]
        periods = [False, False]
    elif mode == "2d":
        dims = MPI.Compute_dims(size, [0, 0])
        periods = [False, False]
    else:
        raise ValueError("mode должен быть '1d' или '2d'")
    if dims[0] > nx-1 or dims[1] > ny-1:
        raise ValueError("Слишком много процессов для заданной сетки")

    cart = comm_world.Create_cart(dims=dims, periods=periods, reorder=True)
    rank = cart.Get_rank()
    cx, cy = cart.Get_coords(rank)
    neg_x, pos_x = cart.Shift(0, 1)
    neg_y, pos_y = cart.Shift(1, 1)

    counts_x, displs_x = split_counts(nx-1, dims[0])
    counts_y, displs_y = split_counts(ny-1, dims[1])
    lx, ly = int(counts_x[cx]), int(counts_y[cy])
    i0, j0 = int(displs_x[cx]) + 1, int(displs_y[cy]) + 1
    x = np.linspace(p["a"], p["b"], nx+1)
    y = np.linspace(p["c"], p["d"], ny+1)
    hx, hy = (p["b"]-p["a"])/nx, (p["d"]-p["c"])/ny
    tau = (p["T"]-p["t0"])/m_steps

    # Локальный массив содержит внутренние узлы и по одному halo-слою.
    ii = np.arange(i0-1, i0+lx+1)
    jj = np.arange(j0-1, j0+ly+1)
    X, Y = np.meshgrid(x[ii], y[jj], indexing="ij")
    u = u_init(X, Y, p["eps"]).astype(np.float64)
    u[1:-1, 1:-1] = u_init(X[1:-1, 1:-1], Y[1:-1, 1:-1], p["eps"])
    v = np.empty_like(u)

    # Физические границы Дирихле. В 1D вся ось y локальна.
    if cx == 0:
        u[0, :] = 0.33
    if cx == dims[0]-1:
        u[-1, :] = 0.33
    if cy == 0:
        u[:, 0] = 0.33
    if cy == dims[1]-1:
        u[:, -1] = 0.33

    start = MPI.Wtime()
    for _ in range(m_steps):
        # После swap физические halo-границы восстанавливаются перед обменом.
        if cx == 0: u[0, :] = 0.33
        if cx == dims[0]-1: u[-1, :] = 0.33
        if cy == 0: u[:, 0] = 0.33
        if cy == dims[1]-1: u[:, -1] = 0.33
        exchange_halos(cart, u, mode, neg_x, pos_x, neg_y, pos_y)

        c = u[1:-1, 1:-1]
        l, r = u[:-2, 1:-1], u[2:, 1:-1]
        d, up = u[1:-1, :-2], u[1:-1, 2:]
        d2x = (r - 2*c + l) / hx**2
        d2y = (up - 2*c + d) / hy**2
        d1x = (r-l) / (2*hx)
        d1y = (up-d) / (2*hy)
        v[1:-1, 1:-1] = c + tau * (
            p["eps"]*(d2x+d2y) + c*(d1x+d1y) + c**3
        )
        u, v = v, u

    elapsed_local = MPI.Wtime() - start
    elapsed = cart.allreduce(elapsed_local, op=MPI.MAX)

    block = u[1:-1, 1:-1].copy()
    pieces = cart.gather((i0, j0, block), root=0)
    if rank == 0:
        full = np.full((nx+1, ny+1), 0.33, dtype=np.float64)
        for si, sj, part in pieces:
            full[si:si+part.shape[0], sj:sj+part.shape[1]] = part
        if output:
            save_npz(f"parallel_{mode}", x, y, np.array([p["T"]]),
                     full[None, :, :], elapsed_seconds=elapsed,
                     processes=size, mode=mode, Nx=nx, Ny=ny, M=m_steps)
        print("PAR_RESULT=" + json.dumps({
            "mode": mode, "processes": size, "seconds": elapsed,
            "Nx": nx, "Ny": ny, "M": m_steps,
            "u_min": float(full.min()), "u_max": float(full.max())
        }))
    cart.Free()
    return elapsed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["1d", "2d"], required=True)
    ap.add_argument("--nx", type=int)
    ap.add_argument("--ny", type=int)
    ap.add_argument("--m", type=int)
    ap.add_argument("--no-output", action="store_true")
    args = ap.parse_args()
    solve(args.mode, args.nx, args.ny, args.m, output=not args.no_output)

if __name__ == "__main__":
    main()
