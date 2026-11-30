"""Confere o IRLS em blocos contra o GammaRegressor do scikit-learn (alpha=0)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.linear_model import GammaRegressor  # noqa: E402

from nucleo import glm  # noqa: E402


def test_glm_vs_sklearn():
    rng = np.random.default_rng(0)
    n, p = 50_000, 6
    Z = rng.normal(size=(n, p))
    beta = rng.normal(scale=0.3, size=p)
    w = rng.uniform(0.1, 2, n)
    mu = np.exp(6 + Z @ beta)
    y = rng.gamma(shape=2 * w, scale=mu / (2 * w))
    glm.BLOCO = 7_000  # força vários blocos
    X = np.hstack([np.ones((n, 1)), Z]).astype(np.float32)
    meu = glm.GLMGammaLog(verbose=False).fit(X, y, var_weights=w)
    sk = GammaRegressor(alpha=0, solver="newton-cholesky", tol=1e-12, max_iter=1000).fit(Z, y, sample_weight=w)
    assert np.allclose(meu.params_[1:], sk.coef_, atol=1e-4), (meu.params_[1:], sk.coef_)
    assert abs(meu.params_[0] - sk.intercept_) < 1e-4
    # offset: y total = taxa * e  ->  mesmo coeficiente de taxa
    e = rng.uniform(0.2, 3, n)
    meu2 = glm.GLMGammaLog(verbose=False).fit(X, y * e, offset=np.log(e))
    assert meu2.convergiu_ and np.allclose(meu2.params_[1:], beta, atol=0.05)
    assert meu.null_deviance_ > meu.deviance_


if __name__ == "__main__":
    test_glm_vs_sklearn(); print("OK")
