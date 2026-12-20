"""Split conformal prediction for ddG regression.

Two variants:
  SplitConformal          -- constant-width intervals. Guaranteed marginal
                             coverage, but the width tells you nothing per-row.
  NormalizedConformal     -- width scaled by the ensemble's own sigma, so
                             intervals are narrow where the model is confident.
                             This is the one worth reporting.

Both give finite-sample coverage >= 1 - alpha under exchangeability. That
assumption is broken by grouped splits (a held-out complex is not exchangeable
with training complexes), so measure empirical coverage on the test set and
say plainly whether it holds. Honest under-coverage is a result, not a bug.
"""
from __future__ import annotations

import numpy as np


class SplitConformal:
    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.q_: float | None = None

    def calibrate(self, y_cal: np.ndarray, mu_cal: np.ndarray) -> "SplitConformal":
        scores = np.abs(np.asarray(y_cal, float) - np.asarray(mu_cal, float))
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q_ = float(np.quantile(scores, level, method="higher"))
        return self

    def predict(self, mu: np.ndarray):
        if self.q_ is None:
            raise RuntimeError("call calibrate() first")
        mu = np.asarray(mu, float)
        return mu - self.q_, mu + self.q_


class NormalizedConformal:
    """Scores are |y - mu| / (sigma + eps), so interval width tracks sigma."""

    def __init__(self, alpha: float = 0.10, eps: float = 1e-2):
        self.alpha, self.eps = alpha, eps
        self.q_: float | None = None

    def calibrate(self, y_cal, mu_cal, sigma_cal) -> "NormalizedConformal":
        y, mu, s = (np.asarray(v, float) for v in (y_cal, mu_cal, sigma_cal))
        scores = np.abs(y - mu) / (s + self.eps)
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q_ = float(np.quantile(scores, level, method="higher"))
        return self

    def predict(self, mu, sigma):
        if self.q_ is None:
            raise RuntimeError("call calibrate() first")
        mu, s = np.asarray(mu, float), np.asarray(sigma, float)
        half = self.q_ * (s + self.eps)
        return mu - half, mu + half


def ensemble_statistics(predictions: np.ndarray, log_vars: np.ndarray | None = None):
    """predictions: (n_models, n_samples) -> (mean, sigma).

    Without `log_vars` the spread is EPISTEMIC ONLY: how much the ensemble
    members disagree. On this task that is roughly an order of magnitude smaller
    than the actual error, because the error is dominated by measurement noise
    (~0.4 kcal/mol between papers for the same mutation) and by model
    misspecification, neither of which seed disagreement can see.

    With `log_vars` from heteroscedastic members, total predictive variance is

        var = mean(var_i)          <- aleatoric, learned per input
            + var(mu_i)            <- epistemic, ensemble disagreement

    which is the standard deep-ensemble decomposition and is on the right scale.
    """
    p = np.asarray(predictions, float)
    mean = p.mean(axis=0)
    epistemic = p.var(axis=0, ddof=1 if p.shape[0] > 1 else 0)
    if log_vars is None:
        return mean, np.sqrt(epistemic)
    aleatoric = np.exp(np.asarray(log_vars, float)).mean(axis=0)
    return mean, np.sqrt(aleatoric + epistemic)
