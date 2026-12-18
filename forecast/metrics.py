"""Метрики вероятностного прогноза и сводные таблицы."""

from __future__ import annotations

import numpy as np
import pandas as pd

QCOLS = ["p10", "p50", "p90"]
TAUS = {"p10": 0.1, "p50": 0.5, "p90": 0.9}


def pinball(y, q, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def add_errors(f: pd.DataFrame) -> pd.DataFrame:
    """Добавляет к таблице прогнозов поточечные ошибки.

    Колонки *_s делятся на масштаб товара (средний дневной спрос в train),
    чтобы товары с разным объёмом продаж весили одинаково.
    """
    f = f.copy()
    f["ae"] = (f["y"] - f["p50"]).abs()
    for c, tau in TAUS.items():
        f[f"pl_{c}"] = pinball(f["y"], f[c], tau)
    f["pl_mean"] = f[["pl_p10", "pl_p50", "pl_p90"]].mean(axis=1)
    f["covered"] = ((f["y"] >= f["p10"]) & (f["y"] <= f["p90"])).astype(float)
    f["width"] = f["p90"] - f["p10"]
    for c in ["ae", "pl_p10", "pl_p50", "pl_p90", "pl_mean", "width"]:
        f[c + "_s"] = f[c] / f["scale"]
    return f


NAMES = {
    "ae": "MAE P50",
    "pl_p10": "pinball P10",
    "pl_p50": "pinball P50",
    "pl_p90": "pinball P90",
    "pl_mean": "pinball среднее",
    "covered": "coverage P10-P90",
    "width": "ширина P10-P90",
}


def summary(f: pd.DataFrame, by=None, scaled: bool = False) -> pd.DataFrame:
    """Средние метрики по строкам (товар, день, точка прогноза).

    scaled=False: в штуках, scaled=True: в долях среднего дневного спроса товара.
    Coverage в обоих случаях одно и то же.
    """
    cols = list(NAMES)
    src = {c: (c + "_s" if scaled and c != "covered" else c) for c in cols}
    keys = ["model"] + ([by] if isinstance(by, str) else list(by or []))
    agg = f.groupby(keys, observed=True)[[src[c] for c in cols]].mean()
    agg.columns = [NAMES[c] for c in cols]
    return agg


def comparison(f: pd.DataFrame, by: str | None = None, scaled: bool = False,
               models=("baseline", "nn")) -> pd.DataFrame:
    """Таблица нейросеть против baseline: метрики двух моделей и изменение в процентах."""
    s = summary(f, by=by, scaled=scaled)
    a, b = models
    if by is None:
        left, right = s.loc[a], s.loc[b]
        out = pd.DataFrame({a: left, b: right})
        out["изменение, %"] = 100 * (right - left) / left
        out.loc["coverage P10-P90", "изменение, %"] = np.nan
        return out
    left = s.xs(a, level="model")
    right = s.xs(b, level="model")
    out = pd.concat({a: left, b: right}, axis=1)
    return out


def wins_share(f: pd.DataFrame, col: str = "pl_mean", by: str = "group",
               models=("baseline", "nn")) -> pd.DataFrame:
    """Доля товаров, у которых нейросеть лучше baseline по средней ошибке за весь test."""
    a, b = models
    per_item = f.groupby(["model", by, "item"], observed=True)[col].mean().unstack("model")
    per_item["nn_better"] = per_item[b] < per_item[a]
    per_item["tie"] = np.isclose(per_item[b], per_item[a])
    out = per_item.groupby(level=by, observed=True).agg(
        товаров=("nn_better", "size"), доля_где_нейросеть_лучше=("nn_better", "mean"))
    return out


def by_horizon(f: pd.DataFrame, col: str = "pl_mean_s") -> pd.DataFrame:
    return f.groupby(["h", "model"])[col].mean().unstack("model")


def spike_table(f: pd.DataFrame, k: float = 5.0) -> pd.DataFrame:
    """Метрики отдельно на всплесках (продажи больше k средних дневных) и на нулевых днях."""
    kind = np.select([f["y"] == 0, f["y"] > k * f["scale"]],
                     ["нулевые дни", f"всплески (> {k:g} средних)"], default="обычные дни")
    g = f.assign(тип_дня=kind)
    t = summary(g, by="тип_дня", scaled=True)
    n = g[g["model"] == g["model"].iloc[0]].groupby("тип_дня").size().rename("строк")
    t = t.join(n, on="тип_дня")
    return t
