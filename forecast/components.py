"""Анализ и графики компонент N-BEATS (ДЗ 5)."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import Panel

COLORS = {"trend": "#1f77b4", "season": "#2ca02c", "post": "#9467bd",
          "final": "#d62728", "fact": "black", "baseline": "#7f7f7f"}
NAMES = {"trend": "тренд", "season": "сезонность", "post": "постобработка",
         "final": "прогноз N-BEATS", "fact": "факт", "baseline": "baseline P50"}
DOW_RU = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]


def plot_components(panel: Panel, f: pd.DataFrame, item: str, origin, history_days: int = 42,
                    axes=None, base: pd.DataFrame | None = None, title: str | None = None):
    """Верх: история, факт, итоговый прогноз, тренд и тренд + сезонность.
    Низ: вклады компонент по дням горизонта столбиками, точки это итоговый прогноз."""
    origin = pd.Timestamp(origin)
    part = f[(f["item"] == item) & (f["origin"] == origin)].sort_values("date")
    t0 = panel.day(origin)
    i = panel.items.get_loc(item)
    hist_dates = panel.dates[t0 - history_days:t0]
    hist = panel.values[i, t0 - history_days:t0]
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1]})
    a, b = axes
    a.plot(hist_dates, hist, color=COLORS["fact"], lw=1, marker=".", ms=3)
    a.plot(part["date"], part["y"], color=COLORS["fact"], lw=1, ls="--", marker="o", ms=3,
           label=NAMES["fact"])
    a.plot(part["date"], part["p50"], color=COLORS["final"], lw=2, label=NAMES["final"])
    a.plot(part["date"], part["trend"], color=COLORS["trend"], lw=1.5, label=NAMES["trend"])
    a.plot(part["date"], part["trend"] + part["season"], color=COLORS["season"], lw=1, ls=":",
           label="тренд + сезонность")
    if base is not None:
        bp = base[(base["item"] == item) & (base["origin"] == origin)].sort_values("date")
        a.plot(bp["date"], bp["p50"], color=COLORS["baseline"], lw=1, ls="-.", label=NAMES["baseline"])
    a.axvline(origin - pd.Timedelta(hours=12), color="gray", lw=0.8)
    a.set_ylabel("шт.")
    a.grid(alpha=0.3)
    a.set_title(title or f"{panel.label(item)[:45]}, точка {origin:%d.%m}", fontsize=10, loc="left")
    # столбики вкладов: положительные вверх от нуля, отрицательные вниз
    x = mdates.date2num(part["date"])
    pos = np.zeros(len(part))
    neg = np.zeros(len(part))
    for c in ["trend", "season", "post"]:
        v = part[c].to_numpy()
        bottom = np.where(v >= 0, pos, neg)
        b.bar(x, v, bottom=bottom, width=0.8, color=COLORS[c], label=NAMES[c], alpha=0.85)
        pos += np.where(v >= 0, v, 0)
        neg += np.where(v < 0, v, 0)
    b.plot(x, part["p50"], "o", color=COLORS["final"], ms=3.5, label="сумма = прогноз")
    b.axhline(0, color="k", lw=0.6)
    b.set_ylabel("вклад, шт.")
    b.grid(alpha=0.3)
    b.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    return axes


def plot_grid(panel, f, cases, base=None, history_days=42, ncols=2):
    """Несколько пар (товар, точка, подпись) на одном рисунке."""
    n = len(cases)
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(7.5 * ncols, 5.2 * nrows))
    gs = fig.add_gridspec(2 * nrows, ncols, height_ratios=[2.2, 1] * nrows, hspace=0.35, wspace=0.18,
                          top=1 - 0.75 / (5.2 * nrows))
    for k, (item, origin, title) in enumerate(cases):
        r, c = divmod(k, ncols)
        a = fig.add_subplot(gs[2 * r, c])
        b = fig.add_subplot(gs[2 * r + 1, c], sharex=a)
        plot_components(panel, f, item, origin, history_days, axes=(a, b), base=base, title=title)
        plt.setp(a.get_xticklabels(), visible=False)
    h1, l1 = fig.axes[0].get_legend_handles_labels()
    h2, l2 = fig.axes[1].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), fontsize=9)
    return fig


def weekly_profile(f: pd.DataFrame) -> pd.DataFrame:
    """Сезонная компонента по дням недели на первой неделе горизонта (дни 1-7 покрывают
    все семь дней недели), строка на пару (товар, точка)."""
    w = f[f["h"] <= 7].assign(dow=lambda d: d["date"].dt.day_of_week)
    return w.pivot_table(index=["item", "origin"], columns="dow", values="season")


def empirical_profile(panel: Panel, items, origin, weeks: int = 8) -> pd.DataFrame:
    """Средние продажи по дням недели за последние weeks недель до точки прогноза
    минус среднее за эти недели: эмпирический аналог сезонной компоненты."""
    t = panel.day(origin)
    idx = panel.items.get_indexer(items)
    Y = panel.values[idx, t - 7 * weeks:t]
    dow = panel.dates[t - 7 * weeks:t].day_of_week
    prof = np.stack([Y[:, dow == d].mean(1) for d in range(7)], 1)
    prof = prof - prof.mean(1, keepdims=True)
    return pd.DataFrame(prof, index=pd.Index(items, name="item"), columns=range(7))


def rowwise_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(1) / den, np.nan)
