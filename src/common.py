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
