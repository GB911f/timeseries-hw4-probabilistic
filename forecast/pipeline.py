"""Связка шагов: прогнозы в длинную таблицу, перебор по validation, финальное обучение."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import model as M
from .baseline import seasonal_naive_quantiles
from .data import Panel


def to_frame(pred: np.ndarray, panel: Panel, items: pd.Index, origins, name: str,
             groups: pd.Series, scale: pd.Series) -> pd.DataFrame:
    """Массив (n_items, n_origins, H, 3) в таблицу: товар, дата, точка прогноза, факт, P10, P50, P90."""
    idx = panel.items.get_indexer(items)
    H = pred.shape[2]
    parts = []
    for j, o in enumerate(origins):
        t = panel.day(o)
        y = panel.values[idx, t:t + H]
        dates = panel.dates[t:t + H]
        parts.append(pd.DataFrame({
            "model": name,
            "origin": o,
            "item": np.repeat(items.to_numpy(), H),
            "date": np.tile(dates, len(items)),
            "h": np.tile(np.arange(1, H + 1), len(items)),
            "y": y.ravel(),
            "p10": pred[:, j, :, 0].ravel(),
            "p50": pred[:, j, :, 1].ravel(),
            "p90": pred[:, j, :, 2].ravel(),
        }))
    f = pd.concat(parts, ignore_index=True)
    f["group"] = pd.Categorical(groups.reindex(f["item"]).to_numpy(), categories=groups.cat.categories)
    f["scale"] = scale.reindex(f["item"]).to_numpy()
    return f


def baseline_predict(panel: Panel, items: pd.Index, origins, cfg: dict) -> np.ndarray:
    """Сезонный наивный прогноз из каждой точки, история строго до точки прогноза."""
    idx = panel.items.get_indexer(items)
    out = []
    for o in origins:
        t = panel.day(o)
        out.append(seasonal_naive_quantiles(panel.values[idx, :t], cfg["split"]["horizon"],
                                            cfg["quantiles"], cfg["baseline"]["season"],
                                            cfg["baseline"]["resid_weeks"]))
    return np.stack(out, axis=1)


def tune(cfg: dict, sd: M.SeriesData, panel: Panel, val: dict, verbose: bool = False):
    """Перебор сетки из cfg['tuning'] по validation. Каждая конфигурация учится на train
    с ранней остановкой по scaled pinball на validation."""
    grid = cfg["tuning"]
    keys = list(grid)
    rows, hists = [], {}
    train_end = panel.day(cfg["split"]["val_start"]) - 1
    for values in itertools.product(*(grid[k] for k in keys)):
        mcfg = cfg["model"] | dict(zip(keys, values))
        model, hist = M.fit(mcfg, cfg["train"], sd, train_end, cfg["quantiles"], val=val,
                            seed=cfg["seed"], verbose=verbose)
        best = hist.loc[hist["val_spl"].idxmin()]
        name = " ".join(f"{k}={v}" for k, v in zip(keys, values))
        hists[name] = hist
        rows.append(dict(zip(keys, values)) | {
            "параметров": M.n_params(model),
            "лучшая эпоха": int(best["epoch"]),
            "val scaled pinball": round(float(best["val_spl"]), 4),
            "секунд": round(float(hist["sec"].sum()), 1),
        })
        if verbose:
            print(name, rows[-1])
    res = pd.DataFrame(rows).sort_values("val scaled pinball").reset_index(drop=True)
    return res, hists


def fit_final(cfg: dict, mcfg: dict, sd: M.SeriesData, last_day: int, epochs: int,
              verbose: bool = False):
    """Финальные модели на train + validation, по одной на каждое зерно."""
    models = []
    for s in range(cfg["train"]["n_seeds"]):
        m, _ = M.fit(mcfg, cfg["train"], sd, last_day, cfg["quantiles"], epochs=epochs,
                     seed=cfg["seed"] + s, verbose=verbose)
        models.append(m)
    return models


def ensemble_predict(models, sd: M.SeriesData, items_idx: np.ndarray, origins_idx, L: int) -> np.ndarray:
    """Среднее квантилей нескольких моделей (усреднение квантилей, а не смесь распределений)."""
    preds = [M.predict(m, sd, items_idx, origins_idx, L) for m in models]
    return np.sort(np.mean(preds, axis=0), axis=-1)


def leakage_check(models, sd: M.SeriesData, items_idx, origin_idx: int, L: int, seed: int = 0) -> float:
    """Портим все значения начиная с точки прогноза и сравниваем прогнозы.
    Если модель не заглядывает в будущее, разница равна нулю."""
    before = ensemble_predict(models, sd, items_idx, [origin_idx], L)
    Y_saved = sd.Y.copy()
    seen_saved = sd.seen.copy()
    rng = np.random.default_rng(seed)
    t = origin_idx + sd.pad
    sd.Y[:, t:] = rng.integers(0, 10_000, size=sd.Y[:, t:].shape)
    sd.seen = (np.cumsum(sd.Y > 0, axis=1) > 0).astype(np.float32)
    try:
        after = ensemble_predict(models, sd, items_idx, [origin_idx], L)
    finally:
        sd.Y, sd.seen = Y_saved, seen_saved
    return float(np.abs(after - before).max())
