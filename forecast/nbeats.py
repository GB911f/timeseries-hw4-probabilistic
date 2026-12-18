"""Интерпретируемый N-BEATS (ДЗ 5): прогноз = тренд + недельная сезонность.

Устройство как в N-BEATS-I (Oreshkin et al., 2019): два стека полносвязных блоков, у каждого
блока два выхода, backcast и forecast, оба линейны по коэффициентам theta с фиксированным базисом.
Следующий блок получает остаток x - backcast. Прогноз стека равен сумме forecast его блоков,
прогноз модели равен сумме двух стеков.

* стек тренда: базис 1, tau, tau^2, где tau = j / H, j = 0..H-1 (номер дня горизонта);
* стек сезонности: гармоники cos(2 pi k d / 7) и sin(2 pi k d / 7), k = 1..3, где d это
  календарный день недели прогнозируемого дня. Шесть таких функций задают любой недельный
  профиль с нулевым средним за неделю, а постоянная часть остаётся у тренда.

Отличия от исходной статьи:
* базис сезонности привязан к дню недели, а не к номеру шага, поэтому одни и те же
  коэффициенты означают один и тот же недельный профиль при любой точке прогноза;
* к входу каждого блока добавлены день недели точки прогноза (one-hot) и log s. Это
  внешние признаки в духе N-BEATSx, в остаток они не входят.

Масштаб и постобработка. На вход идёт x = y / s, s = 1 + среднее по контексту (как в ДЗ 4).
Сеть выдаёт компоненты в долях s, в штуках

    raw = s * trend + s * season,
    итог = open * max(raw, 0),

где open = 0 в дни, когда магазин закрыт по календарю. Разница итог - raw выделяется в
отдельную компоненту «постобработка», поэтому сумма компонент равна итогу точно.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .model import SeriesData, train_pairs

SATURDAY = 5
COMPONENTS = ["trend", "season", "post"]


# ---------------------------------------------------------------------------
# Базисы
# ---------------------------------------------------------------------------

def trend_basis(n: int, degree: int, denom: int) -> torch.Tensor:
    """Полиномы tau^p, tau = j / denom, j = 0..n-1. Форма (degree + 1, n)."""
    tau = torch.arange(n, dtype=torch.float32) / denom
    return torch.stack([tau ** p for p in range(degree + 1)])


def season_basis(dow: torch.Tensor, harmonics: int) -> torch.Tensor:
    """Гармоники недельного периода по дню недели. dow: (B, n), выход (B, 2 * harmonics, n)."""
    ang = 2 * np.pi * dow.float() / 7
    parts = []
    for k in range(1, harmonics + 1):
        parts += [torch.cos(k * ang), torch.sin(k * ang)]
    return torch.stack(parts, dim=1)


# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------

class Block(nn.Module):
    """Полносвязная часть блока и две линейные головы для theta backcast и theta forecast."""

    def __init__(self, n_in: int, width: int, layers: int, n_theta: int, dropout: float):
        super().__init__()
        mods, d = [], n_in
        for _ in range(layers):
            mods += [nn.Linear(d, width), nn.ReLU()]
            if dropout:
                mods.append(nn.Dropout(dropout))
            d = width
        self.fc = nn.Sequential(*mods)
        self.theta_b = nn.Linear(width, n_theta, bias=False)
        self.theta_f = nn.Linear(width, n_theta, bias=False)

    def forward(self, x):
        h = self.fc(x)
        return self.theta_b(h), self.theta_f(h)


class NBeatsI(nn.Module):
    def __init__(self, context: int, horizon: int, width: int = 256, layers: int = 4,
                 trend_blocks: int = 3, season_blocks: int = 3, degree: int = 2,
                 harmonics: int = 3, share_weights: bool = True, dropout: float = 0.0, **_):
        super().__init__()
        self.L, self.H = context, horizon
        self.degree, self.harmonics = degree, harmonics
        n_exog = 7 + 1
        n_in = context + n_exog
        n_tr, n_se = degree + 1, 2 * harmonics

        def stack(n_blocks, n_theta):
            if share_weights:
                b = Block(n_in, width, layers, n_theta, dropout)
                return nn.ModuleList([b] * n_blocks)
            return nn.ModuleList([Block(n_in, width, layers, n_theta, dropout) for _ in range(n_blocks)])

        self.trend = stack(trend_blocks, n_tr)
        self.season = stack(season_blocks, n_se)
        # backcast тренда на сетке контекста, forecast на сетке горизонта
        self.register_buffer("Pb", trend_basis(context, degree, context))
        self.register_buffer("Pf", trend_basis(horizon, degree, horizon))

    def forward(self, b: dict) -> dict:
        res = b["x"]
        exog = b["exog"]
        Sb = season_basis(b["dow_ctx"], self.harmonics)          # (B, 2K, L)
        Sf = season_basis(b["dow_fut"], self.harmonics)          # (B, 2K, H)
        B = res.shape[0]
        forecast = torch.zeros(B, self.H)
        trend_f = torch.zeros(B, self.H)
        season_f = torch.zeros(B, self.H)
        th_trend = torch.zeros(B, self.Pf.shape[0])
        th_season = torch.zeros(B, Sf.shape[1])
        for blk in self.trend:
            tb, tf = blk(torch.cat([res, exog], dim=-1))
            res = res - tb @ self.Pb
            f = tf @ self.Pf
            forecast = forecast + f
            trend_f = trend_f + f
            th_trend = th_trend + tf
        for blk in self.season:
            tb, tf = blk(torch.cat([res, exog], dim=-1))
            res = res - torch.einsum("bk,bkl->bl", tb, Sb)
            f = torch.einsum("bk,bkh->bh", tf, Sf)
            forecast = forecast + f
            season_f = season_f + f
            th_season = th_season + tf
        return dict(forecast=forecast, trend=trend_f, season=season_f,
                    theta_trend=th_trend, theta_season=th_season, Sf=Sf, residual=res)


# ---------------------------------------------------------------------------
# Окна
# ---------------------------------------------------------------------------

def make_batch(y_ctx: np.ndarray, dow_origin: np.ndarray, closed_fut: np.ndarray,
               hol_fut: np.ndarray | None = None, y_fut: np.ndarray | None = None) -> dict:
    """Батч из готовых массивов. y_ctx: (B, L) продажи до точки прогноза в штуках,
    dow_origin: (B,) день недели первого дня прогноза, closed_fut: (B, H) магазин закрыт."""
    B, L = y_ctx.shape
    H = closed_fut.shape[1]
    scale = 1.0 + y_ctx.mean(1)
    dow_ctx = (dow_origin[:, None] + np.arange(-L, 0)[None]) % 7
    dow_fut = (dow_origin[:, None] + np.arange(H)[None]) % 7
    onehot = np.eye(7, dtype=np.float32)[dow_origin]
    exog = np.concatenate([onehot, np.log(scale)[:, None]], axis=1)
    out = dict(
        x=torch.from_numpy((y_ctx / scale[:, None]).astype(np.float32)),
        exog=torch.from_numpy(exog.astype(np.float32)),
        dow_ctx=torch.from_numpy(dow_ctx.astype(np.int64)),
        dow_fut=torch.from_numpy(dow_fut.astype(np.int64)),
        closed_fut=torch.from_numpy(closed_fut.astype(np.float32)),
        scale=torch.from_numpy(scale.astype(np.float32)),
    )
    if hol_fut is not None:
        out["hol_fut"] = torch.from_numpy(hol_fut.astype(np.float32))
    if y_fut is not None:
        out["y_fut"] = torch.from_numpy((y_fut / scale[:, None]).astype(np.float32))
    return out


def series_batch(sd: SeriesData, items: np.ndarray, origins: np.ndarray, L: int,
                 with_target: bool = False) -> dict:
    """Окна из панели. origins в индексах исходной панели (без отступа)."""
    H = sd.horizon
    t = origins + sd.pad
    ctx_idx = t[:, None] + np.arange(-L, 0)[None]
    fut_idx = np.minimum(t[:, None] + np.arange(H)[None], sd.Y.shape[1] - 1)
    closed = sd.closed[fut_idx]
    hol = closed * (sd.dow[fut_idx] != SATURDAY)
    y_fut = sd.Y[items[:, None], fut_idx] if with_target else None
    return make_batch(sd.Y[items[:, None], ctx_idx], sd.dow[t], closed, hol, y_fut)


def l1_loss(pred: torch.Tensor, b: dict) -> torch.Tensor:
    """MAE в долях s. Праздники (закрыто не в субботу) из функции потерь убраны: сеть не знает
    о них заранее, а нулевая цель в такой день только добавляет шум. Субботы оставлены."""
    w = 1.0 - b["hol_fut"]
    return ((pred - b["y_fut"]).abs() * w).sum() / w.sum()


# ---------------------------------------------------------------------------
# Прогноз и компоненты
# ---------------------------------------------------------------------------

@torch.no_grad()
def components(models, b: dict) -> dict:
    """Компоненты прогноза в штуках для одного батча, среднее по моделям ансамбля.

    trend и season усредняются по моделям, это законно: s у всех моделей одно и то же,
    а сумма линейна. Обрезка нуля и маска закрытых дней применяются уже к среднему.
    """
    outs = []
    for m in models:
        m.eval()
        outs.append(m(b))
    s = b["scale"][:, None]
    trend = torch.stack([o["trend"] for o in outs]).mean(0) * s
    season = torch.stack([o["season"] for o in outs]).mean(0) * s
    forecast = torch.stack([o["forecast"] for o in outs]).mean(0) * s   # накоплено блоками
    th_t = torch.stack([o["theta_trend"] for o in outs]).mean(0) * s
    th_s = torch.stack([o["theta_season"] for o in outs]).mean(0) * s
    raw = trend + season
    final = (1 - b["closed_fut"]) * raw.clamp_min(0)
    return dict(trend=trend, season=season, post=final - raw, raw=raw, final=final,
                forecast_blocks=forecast, theta_trend=th_t, theta_season=th_s,
                level=th_t[:, 0:1].expand_as(trend), scale=b["scale"])


def predict(models, sd: SeriesData, items: np.ndarray, origins, L: int,
            batch_size: int = 4096) -> dict:
    """Компоненты для всех пар (товар, точка). Массивы (n_items, n_origins, H) или (.., p)."""
    res = {}
    for j, t in enumerate(origins):
        chunks = []
        for k in range(0, len(items), batch_size):
            it = items[k:k + batch_size]
            b = series_batch(sd, it, np.full(len(it), t), L)
            chunks.append({key: v.numpy() for key, v in components(models, b).items()})
        for key in chunks[0]:
            arr = np.concatenate([c[key] for c in chunks])
            res.setdefault(key, []).append(arr)
    return {k: np.stack(v, axis=1) for k, v in res.items()}


def scaled_mae(final: np.ndarray, Y: np.ndarray, items, origins, scale_items, open_mask) -> float:
    """MAE в долях среднего дневного спроса товара, без дней, когда магазин закрыт."""
    H = final.shape[2]
    y = np.stack([Y[items][:, t:t + H] for t in origins], axis=1)
    m = np.stack([open_mask[t:t + H] for t in origins])[None]
    err = np.abs(y - final) / scale_items[:, None, None]
    return float((err * m).sum() / (m.sum() * len(items)))


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------

def fit(cfg_model: dict, cfg_train: dict, sd: SeriesData, last_day: int, val: dict | None = None,
        epochs: int | None = None, seed: int = 0, verbose: bool = True):
    """Обучение с ранней остановкой по scaled MAE на validation (если val передан),
    иначе ровно epochs эпох. Окна те же, что в ДЗ 4: train_pairs из forecast.model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(cfg_train.get("threads", 8))
    L = cfg_model["context"]
    model = NBeatsI(horizon=sd.horizon, **cfg_model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg_train["lr"])
    pi, pt = train_pairs(sd, last_day, L, cfg_train["min_history"])
    n_ep = epochs or cfg_train["max_epochs"]
    bs, npe = cfg_train["batch_size"], cfg_train["windows_per_epoch"]
    open_mask = 1.0 - sd.closed[sd.pad:]
    hist, best, best_state, bad = [], np.inf, None, 0
    for ep in range(1, n_ep + 1):
        t0 = time.time()
        model.train()
        idx = rng.choice(len(pi), size=npe, replace=False)
        losses = []
        for k in range(0, npe, bs):
            sel = idx[k:k + bs]
            b = series_batch(sd, pi[sel], pt[sel], L, with_target=True)
            loss = l1_loss(model(b)["forecast"], b)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        rec = {"epoch": ep, "train_loss": float(np.mean(losses))}
        if val is not None:
            p = predict([model], sd, val["items"], val["origins"], L)
            rec["val_smae"] = scaled_mae(p["final"], sd.Y[:, sd.pad:], val["items"], val["origins"],
                                         val["scale"], open_mask)
            if rec["val_smae"] < best - 1e-5:
                best, best_state, bad = rec["val_smae"], copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
        rec["sec"] = time.time() - t0
        hist.append(rec)
        if verbose:
            print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
        if val is not None and bad >= cfg_train["patience"]:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


def n_params(model: nn.Module) -> int:
    # при общих весах внутри стека один и тот же блок не считаем повторно
    return sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())


def to_frame(comp: dict, panel, items: pd.Index, origins, groups: pd.Series,
             scale: pd.Series) -> pd.DataFrame:
    """Компоненты в длинную таблицу с теми же ключами, что прогнозы ДЗ 4."""
    idx = panel.items.get_indexer(items)
    H = comp["final"].shape[2]
    parts = []
    for j, o in enumerate(origins):
        t = panel.day(o)
        parts.append(pd.DataFrame({
            "model": "nbeats",
            "origin": o,
            "item": np.repeat(items.to_numpy(), H),
            "date": np.tile(panel.dates[t:t + H], len(items)),
            "h": np.tile(np.arange(1, H + 1), len(items)),
            "y": panel.values[idx, t:t + H].ravel(),
            "p50": comp["final"][:, j].ravel(),
            "trend": comp["trend"][:, j].ravel(),
            "level": comp["level"][:, j].ravel(),
            "season": comp["season"][:, j].ravel(),
            "post": comp["post"][:, j].ravel(),
            "raw": comp["raw"][:, j].ravel(),
        }))
    f = pd.concat(parts, ignore_index=True)
    f["group"] = pd.Categorical(groups.reindex(f["item"]).to_numpy(), categories=groups.cat.categories)
    f["scale"] = scale.reindex(f["item"]).to_numpy()
    return f


def tune(ncfg: dict, sd: SeriesData, train_last_day: int, val: dict, seed: int, verbose: bool = False):
    """Перебор сетки ncfg['tuning'] по validation, каждая конфигурация с ранней остановкой."""
    import itertools
    grid = ncfg["tuning"]
    keys = list(grid)
    rows, hists = [], {}
    for values in itertools.product(*(grid[k] for k in keys)):
        mcfg = ncfg["model"] | dict(zip(keys, values))
        model, hist = fit(mcfg, ncfg["train"], sd, train_last_day, val=val, seed=seed, verbose=verbose)
        best = hist.loc[hist["val_smae"].idxmin()]
        name = " ".join(f"{k}={v}" for k, v in zip(keys, values))
        hists[name] = hist
        rows.append(dict(zip(keys, values)) | {
            "параметров": n_params(model),
            "лучшая эпоха": int(best["epoch"]),
            "val scaled MAE": round(float(best["val_smae"]), 4),
            "секунд": round(float(hist["sec"].sum()), 1),
        })
    res = pd.DataFrame(rows).sort_values("val scaled MAE").reset_index(drop=True)
    return res, hists


def fit_final(ncfg: dict, mcfg: dict, sd: SeriesData, last_day: int, epochs: int, seed: int):
    """Финальные модели на train + validation, по одной на зерно."""
    return [fit(mcfg, ncfg["train"], sd, last_day, epochs=epochs, seed=seed + s, verbose=False)[0]
            for s in range(ncfg["train"]["n_seeds"])]
