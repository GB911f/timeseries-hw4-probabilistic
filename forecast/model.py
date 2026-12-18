"""Глобальная рекуррентная модель с прямым прогнозом квантилей (в духе MQ-RNN).

Энкодер (GRU или LSTM) читает контекст из последних L дней, декодер (MLP) для каждого
дня горизонта выдаёт P10, P50 и P90 сразу, без рекурсии. Параметры общие для всех товаров.
Ряд перед подачей в сеть делится на масштаб s = 1 + среднее по контексту, как в DeepAR,
поэтому товары с продажами 0.3 и 300 штук в день обучаются на сопоставимых числах.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from .metrics import pinball


@dataclass
class SeriesData:
    """Всё, что нужно для нарезки окон: панель и календарь в numpy."""
    Y: np.ndarray        # (n_items, n_days)
    dow: np.ndarray      # (n_days,) 0..6
    closed: np.ndarray   # (n_days,) 1 = магазин не работает
    pad: int             # сколько нулевых дней добавлено слева

    @classmethod
    def build(cls, Y: np.ndarray, cal: pd.DataFrame, pad: int, horizon: int):
        n, T = Y.shape
        Yp = np.concatenate([np.zeros((n, pad), np.float32), Y.astype(np.float32)], axis=1)
        # календарь продлеваем влево фиктивными днями, они всё равно нулевые
        dow = np.concatenate([(cal["dow"].to_numpy()[0] - np.arange(pad, 0, -1)) % 7,
                              cal["dow"].to_numpy()]).astype(np.int64)
        closed = np.concatenate([np.zeros(pad), cal["closed"].to_numpy()]).astype(np.float32)
        # признак «товар уже продавался» считается только по прошлому
        seen = (np.cumsum(Yp > 0, axis=1) > 0).astype(np.float32)
        obj = cls(Yp, dow, closed, pad)
        obj.seen = seen
        obj.horizon = horizon
        return obj

    def batch(self, items: np.ndarray, origins: np.ndarray, L: int):
        """Окна для пар (товар, точка прогноза). origins в индексах исходной панели."""
        H = self.horizon
        t = origins + self.pad
        ctx_idx = t[:, None] + np.arange(-L, 0)[None, :]
        fut_idx = t[:, None] + np.arange(H)[None, :]
        y_ctx = self.Y[items[:, None], ctx_idx]
        fut_idx_c = np.minimum(fut_idx, self.Y.shape[1] - 1)
        y_fut = self.Y[items[:, None], fut_idx_c]
        scale = 1.0 + y_ctx.mean(1)
        seen = self.seen[items[:, None], ctx_idx]
        age = np.log1p(seen.sum(1)) / np.log1p(L)
        x_ctx = np.stack([
            np.log1p(y_ctx / scale[:, None]),
            (y_ctx > 0).astype(np.float32),
            self.closed[ctx_idx],
            seen,
        ], axis=-1).astype(np.float32)
        static = np.stack([np.log(scale), age], axis=-1).astype(np.float32)
        return dict(
            x_ctx=torch.from_numpy(x_ctx),
            dow_ctx=torch.from_numpy(self.dow[ctx_idx]),
            dow_fut=torch.from_numpy(self.dow[fut_idx_c]),
            closed_fut=torch.from_numpy(self.closed[fut_idx_c]),
            static=torch.from_numpy(static),
            scale=torch.from_numpy(scale.astype(np.float32)),
            y_fut=torch.from_numpy((y_fut / scale[:, None]).astype(np.float32)),
        )


class QuantileRNN(nn.Module):
    def __init__(self, horizon: int, n_q: int = 3, cell: str = "gru", hidden: int = 64,
                 layers: int = 1, dow_emb: int = 4, decoder_hidden: int = 64,
                 dropout: float = 0.1, n_ctx_feat: int = 4, n_static: int = 2, **_):
        super().__init__()
        self.H, self.n_q = horizon, n_q
        self.dow = nn.Embedding(7, dow_emb)
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(n_ctx_feat + dow_emb, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.h_emb = nn.Embedding(horizon, dow_emb)
        dec_in = hidden + n_static + 2 * dow_emb + 1
        self.dec = nn.Sequential(
            nn.Linear(dec_in, decoder_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(decoder_hidden, decoder_hidden), nn.ReLU(),
            nn.Linear(decoder_hidden, 3),
        )

    def forward(self, b):
        x = torch.cat([b["x_ctx"], self.dow(b["dow_ctx"])], dim=-1)
        out, _ = self.rnn(x)
        last = out[:, -1]                                          # (B, hidden)
        B = last.shape[0]
        hz = self.h_emb.weight[None].expand(B, -1, -1)             # (B, H, e)
        dec_x = torch.cat([
            last[:, None].expand(-1, self.H, -1),
            b["static"][:, None].expand(-1, self.H, -1),
            self.dow(b["dow_fut"]),
            hz,
            b["closed_fut"][..., None],
        ], dim=-1)
        raw = self.dec(dec_x)                                      # (B, H, 3)
        mid = raw[..., 1]
        lo = mid - nn.functional.softplus(raw[..., 0])
        hi = mid + nn.functional.softplus(raw[..., 2])
        return torch.stack([lo, mid, hi], dim=-1)                  # в масштабе y / s


def quantile_loss(pred, y, taus):
    d = y[..., None] - pred
    t = torch.as_tensor(taus, dtype=pred.dtype)
    return torch.maximum(t * d, (t - 1) * d).mean()


def train_pairs(sd: SeriesData, last_day: int, L: int, min_history: int) -> tuple[np.ndarray, np.ndarray]:
    """Все допустимые пары (товар, точка прогноза) для обучения.

    Окно целиком лежит не позже last_day, у товара к точке прогноза есть хотя бы
    min_history дней с первой продажи.
    """
    H = sd.horizon
    raw_seen = sd.seen[:, sd.pad:]
    first = np.where(raw_seen.any(1), raw_seen.argmax(1), 10 ** 9)
    t_hi = last_day - H + 1
    items, origins = [], []
    for i, f in enumerate(first):
        lo = f + min_history
        if lo > t_hi:
            continue
        ts = np.arange(lo, t_hi + 1)
        items.append(np.full(len(ts), i))
        origins.append(ts)
    return np.concatenate(items), np.concatenate(origins)


@torch.no_grad()
def predict(model: QuantileRNN, sd: SeriesData, items: np.ndarray, origins, L: int,
            batch_size: int = 2048) -> np.ndarray:
    """Квантили в штуках: массив (n_items, n_origins, H, 3), отрицательные обрезаны до 0."""
    model.eval()
    out = np.zeros((len(items), len(origins), sd.horizon, 3), np.float32)
    for j, t in enumerate(origins):
        for k in range(0, len(items), batch_size):
            it = items[k:k + batch_size]
            b = sd.batch(it, np.full(len(it), t), L)
            q = model(b) * b["scale"][:, None, None]
            q, _ = torch.sort(q, dim=-1)
            # в дни, когда магазин закрыт по календарю, продаж не бывает
            q = q * (1 - b["closed_fut"])[..., None]
            out[k:k + batch_size, j] = q.clamp_min(0).numpy()
    return out


def scaled_pinball(pred: np.ndarray, Y: np.ndarray, items, origins, scale_items, taus) -> float:
    """Средний pinball по трём квантилям, делённый на масштаб товара. Метрика для validation."""
    H = pred.shape[2]
    y = np.stack([Y[items][:, t:t + H] for t in origins], axis=1)  # (n, o, H)
    pl = np.stack([pinball(y, pred[..., k], tau) for k, tau in enumerate(taus)], -1).mean(-1)
    return float((pl / scale_items[:, None, None]).mean())


def fit(cfg_model: dict, cfg_train: dict, sd: SeriesData, last_day: int, taus,
        val: dict | None = None, epochs: int | None = None, seed: int = 0, verbose: bool = True):
    """Обучает модель.

    Если передан val (items, origins, scale), после каждой эпохи считается scaled pinball
    на validation, лучшая эпоха сохраняется, работает ранняя остановка.
    Если val нет, учим ровно epochs эпох (финальное обучение на train + validation).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(cfg_train.get("threads", 8))
    L = cfg_model["context"]
    model = QuantileRNN(sd.horizon, **cfg_model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg_train["lr"],
                           weight_decay=cfg_train["weight_decay"])
    pi, pt = train_pairs(sd, last_day, L, cfg_train["min_history"])
    n_ep = epochs or cfg_train["max_epochs"]
    bs, npe = cfg_train["batch_size"], cfg_train["windows_per_epoch"]
    hist, best, best_state, bad = [], np.inf, None, 0
    for ep in range(1, n_ep + 1):
        t0 = time.time()
        model.train()
        idx = rng.choice(len(pi), size=npe, replace=False)
        losses = []
        for k in range(0, npe, bs):
            sel = idx[k:k + bs]
            b = sd.batch(pi[sel], pt[sel], L)
            loss = quantile_loss(model(b), b["y_fut"], taus)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        rec = {"epoch": ep, "train_loss": float(np.mean(losses))}
        if val is not None:
            pred = predict(model, sd, val["items"], val["origins"], L)
            rec["val_spl"] = scaled_pinball(pred, sd.Y[:, sd.pad:], val["items"], val["origins"],
                                            val["scale"], taus)
            if rec["val_spl"] < best - 1e-5:
                best, best_state, bad = rec["val_spl"], copy.deepcopy(model.state_dict()), 0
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
    return sum(p.numel() for p in model.parameters())
