"""Checagens matemáticas do Gini/Lorenz e do lift. Rode: python -m pytest tests  (ou python tests/test_metricas.py)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nucleo import metricas as M  # noqa: E402


def test_gini():
    rng = np.random.default_rng(0)
    y = rng.gamma(2.0, 500.0, 20_000)
    w = rng.uniform(0.1, 1.0, 20_000)
    assert abs(M.gini_normalizado(y, y, w) - 1) < 1e-12           # oráculo = 1
    assert abs(M.gini(y, np.ones_like(y), w)) < 1e-12              # previsão constante = 0
    assert abs(M.gini_normalizado(y, rng.permutation(y), w)) < 0.05  # aleatório ~ 0
    assert M.gini_normalizado(y, -y, w) < -0.99                    # ordem invertida ~ -1
    ruido = y * rng.lognormal(0, 0.5, len(y))
    assert 0 < M.gini_normalizado(y, ruido, w) < 1
    # Gini com y constante e pesos: a curva é a diagonal
    assert abs(M.gini(np.ones(100), np.arange(100.0))) < 1e-12


def test_lift():
    rng = np.random.default_rng(1)
    y = rng.gamma(2.0, 500.0, 10_000)
    w = rng.uniform(0.1, 1.0, 10_000)
    t = M.tabela_lift(y, y, w)
    assert len(t) == 10 and t["lift"].is_monotonic_increasing
    assert np.allclose(t["exposicao"].sum(), w.sum())
    assert np.allclose(t["exposicao"] / w.sum(), 0.1, atol=0.01)


if __name__ == "__main__":
    test_gini(); test_lift(); print("OK")
