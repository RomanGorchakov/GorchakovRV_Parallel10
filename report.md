# Отчет по лабораторной работе №10
# Параллелизация двумерного уравнения теплопроводности

## Сведения о студенте
**Дата:** [2004-10-28]
**Семестр:** 9
**Группа:** ПИН-м-о-26-1
**Дисциплина:** Параллельные вычисления
**Студент:** Горчаков Роман Владимирович

## Сведения о процессоре
**Название:** 11th Gen Intel(R) Core(TM) i5-1155G7 @ 2.50GHz (2.50 GHz)
**Количество ядер и потоков:** 4 ядра и 8 потоков
**ОЗУ:** 16.0 Гигабайт

## Цель работы
Освоить методы распараллеливания алгоритмов решения многомерных уравнений в частных производных.
Реализовать параллельные версии решения двумерного уравнения теплопроводности с использованием одномерной и двумерной декомпозиции расчетной области.
Исследовать эффективность различных подходов к распараллеливанию.

## Теоретическая часть
Рассматривается начально-краевая задача для двумерного уравнения параболического типа:

Рассматривается начально-краевая задача для двумерного уравнения параболического типа:

$$
\begin{cases}
\varepsilon \left( \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} \right) - \frac{\partial u}{\partial t} = -u \left( \frac{\partial u}{\partial x} + \frac{\partial u}{\partial y} \right) - u^3, \\
(x,y) \in (a,b) \times (c,d), \quad t \in (t_0,T], \\
u(a,y,t) = u_{\text{left}}(y,t), \quad u(b,y,t) = u_{\text{right}}(y,t), \\
u(x,c,t) = u_{\text{bottom}}(x,t), \quad u(x,d,t) = u_{\text{top}}(x,t), \\
u(x,y,t_0) = u_{\text{init}}(x,y).
\end{cases}
$$

Для численного решения используется явная схема:

$$
u_{i,j}^{m+1} = u_{i,j}^m + \tau \left( \varepsilon \left( \frac{u_{i+1,j}^m - 2u_{i,j}^m + u_{i-1,j}^m}{h_x^2} + \frac{u_{i,j+1}^m - 2u_{i,j}^m + u_{i,j-1}^m}{h_y^2} \right) + u_{i,j}^m \left( \frac{u_{i+1,j}^m - u_{i-1,j}^m}{2h_x} + \frac{u_{i,j+1}^m - u_{i,j-1}^m}{2h_y} \right) + (u_{i,j}^m)^3 \right).
$$

## Практическая часть

### Задача 1: Реализация последовательной версии
**Цель:** Реализовать последовательную программу для решения двумерного уравнения теплопроводности с использованием явной схемы. Провести верификацию решения с помощью построения анимации.

**Код:**
common.py

```python
"""Общие параметры и функции лабораторной работы № 10."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

def parameters():
    """Параметры задания/лекционного примера"""
    return {
        "a": -2.0, "b": 2.0, "c": -2.0, "d": 2.0,
        "t0": 0.0, "T": 4.0, "eps": 10.0 ** (-1.5),
        "Nx": 200, "Ny": 200, "M": 4000,
    }

def u_init(x, y, eps):
    return 0.5 * np.tanh(
        ((x - 0.5)**2 + (y - 0.5)**2 - 0.35**2) / eps
    ) - 0.17

def boundary_value(_coord, _t):
    return 0.33

def save_npz(name, x, y, t, u, **extra):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS_DIR / f"{name}.npz",
                        x=x, y=y, t=t, u=u, **extra)
```

10_1.py

```python
"""Последовательная реализация неявной схемы ROS1."""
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
```

visualize.py

```python
"""Построение конечнего профиля и GIF-анимации последовательного решения."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from common import RESULTS_DIR

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="sequential")
    args = ap.parse_args()
    path = RESULTS_DIR / f"{args.file}.npz"
    z = np.load(path)
    x, y, times, frames = z["x"], z["y"], z["t"], z["u"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(frames[-1].T, origin="lower",
                   extent=[x[0], x[-1], y[0], y[-1]],
                   aspect="equal", cmap="viridis")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"Численное решение, t={times[-1]:.3f}")
    fig.colorbar(im, ax=ax, label="u(x, y, t)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{args.file}_final.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(frames[0].T, origin="lower",
                   extent=[x[0], x[-1], y[0], y[-1]],
                   aspect="equal", cmap="viridis",
                   vmin=float(frames.min()), vmax=float(frames.max()))
    ax.set_xlabel("x"); ax.set_ylabel("y")
    title = ax.set_title(f"t={times[0]:.3f}")
    fig.colorbar(im, ax=ax, label="u(x, y, t)")
    def update(k):
        im.set_data(frames[k].T)
        title.set_text(f"Эволюция решения: t={times[k]:.3f}")
        return im, title
    animation = FuncAnimation(fig, update, frames=len(frames),
                              interval=100, blit=False)
    animation.save(RESULTS_DIR / f"{args.file}_animation.gif",
                   writer=PillowWriter(fps=10))
    plt.close(fig)
    print("Созданы PNG и GIF в папке results.")

if __name__ == "__main__":
    main()
```

**Проверка:**
```bash
python src/10_1.py
python src/visualize.py
```

**Результаты:**
SEQ_SECONDS=4.974933800 U_MIN=1.977101625e-01 U_MAX=6.776770252e-01

Результаты сохранены в файлах results/sequential_animation.gif и results/sequential_final.png

### Задача 2: Параллельная версия с одномерной декомпозицией
**Цель:** Реализовать параллельную версию с разбиением области по одному измерению (по x). Использовать виртуальную топологию типа "линейка". Организовать обмен граничными значениями между соседними процессами с помощью `Sendrecv`.

**Код:**
10_2.py

```python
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
    # Обмен по направлению x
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

    # Обмен по направлению y
    if mode == "2d":
        # Обмен вправо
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

        u[1:-1, 0] = temp_recv

        # Обмен влево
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
```

**Проверка:**
```bash
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe" -n 2 python src/10_2.py --mode 1d
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe" -n 4 python src/10_2.py --mode 1d
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe" -n 8 python src/10_2.py --mode 1d
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe" -n 16 python src/10_2.py --mode 1d
```

**Результаты:**
PAR_RESULT={"mode": "1d", "processes": 2, "seconds": 3.019715599999927, "Nx": 200, "Ny": 200, "M": 4000, "u_min": 0.19771016252737958, "u_max": 0.6776770251952294}
PAR_RESULT={"mode": "1d", "processes": 4, "seconds": 2.5123853999998573, "Nx": 200, "Ny": 200, "M": 4000, "u_min": 0.19771016252737958, "u_max": 0.6776770251952294}
PAR_RESULT={"mode": "1d", "processes": 8, "seconds": 6.069741100000101, "Nx": 200, "Ny": 200, "M": 4000, "u_min": 0.19771016252737958, "u_max": 0.6776770251952294}
PAR_RESULT={"mode": "1d", "processes": 16, "seconds": 4.21166089999997, "Nx": 200, "Ny": 200, "M": 4000, "u_min": 0.19771016252737958, "u_max": 0.6776770251952294}

### Задача 3: Параллельная версия с двумерной декомпозицией
**Цель:** Реализовать параллельную версию с разбиением области по двум измерениям. Использовать виртуальную топологию типа "сетка". Организовать обмен данными по обоим направлениям (x и y).

**Проверка:**
```bash
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe" -n 2 python src/10_2.py --mode 2d
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe" -n 4 python src/10_2.py --mode 2d
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe" -n 8 python src/10_2.py --mode 2d
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe" -n 16 python src/10_2.py --mode 2d
```

**Результаты:**
PAR_RESULT={"mode": "2d", "processes": 2, "seconds": 2.9731773999999405, "Nx": 200, "Ny": 200, "M": 4000, "u_min": 0.19771016252737958, "u_max": 0.6776770251952294}
PAR_RESULT={"mode": "2d", "processes": 4, "seconds": 2.674349900000152, "Nx": 200, "Ny": 200, "M": 4000, "u_min": 0.19771016252737958, "u_max": 0.6776770251952294}
PAR_RESULT={"mode": "2d", "processes": 8, "seconds": 9.935080299999981, "Nx": 200, "Ny": 200, "M": 4000, "u_min": 0.19771016252737958, "u_max": 0.6776770251952294}
PAR_RESULT={"mode": "2d", "processes": 16, "seconds": 5.054700299999922, "Nx": 200, "Ny": 200, "M": 4000, "u_min": 0.19771016252737958, "u_max": 0.6776770251952294}

### Сравнительная таблица

| Метод | Процессы | Время, с | Ускорение |
|---|---:|---:|---:|
| Последовательный | 1 | 4.975 | 1.00 |
| Одномерная декомпозиция | 2 | 3.02 | 1.65 |
| Одномерная декомпозиция | 4 | 2.512 | 1.98 |
| Одномерная декомпозиция | 8 | 6.07 | 0.82 |
| Одномерная декомпозиция | 16 | 4.212 | 1.18 |
| Двумерная декомпозиция | 2 | 2.973 | 1.67 |
| Двумерная декомпозиция | 4 | 2.674 | 1.86 |
| Двумерная декомпозиция | 8 | 9.935 | 0.5 |
| Двумерная декомпозиция | 16 | 5.055 | 0.98 |

### Сводная таблица результатов
| Задача | Статус | Ключевые наблюдения |
|--------|--------|---------------------|
| 1 | ✅ Выполнено | Реализована последовательная программа для решения двумерного уравнения теплопроводности с использованием явной схемы |
| 2 | ✅ Выполнено | Реализована параллельная версия с разбиением области по одному измерению |
| 3 | ✅ Выполнено | Реализована параллельная версия с разбиением области по двум измерениям |
| 4 | ✅ Выполнено | Был проведён сравнительный анализ эффективности последовательной и параллельных версий |

## Выводы

В ходе выполнения лабораторной работы № 10 были освоены методы распараллеливания алгоритмов решения многомерных уравнений в частных производных, были реализованы параллельные версии решения двумерного уравнения теплопроводности с использованием одномерной и двумерной декомпозиции расчетной области, а также были изучены эффективность различных подходов к распараллеливанию.
Параллельный метод лучше последовательного при малом числе процессоров (оптимальное число процессоров - 4) и при очень больших объёмах данных, в то время как последовательный метод лучше подойдёт под малое число входных данных.