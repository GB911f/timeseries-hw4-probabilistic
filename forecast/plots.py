"""Графики для ноутбука."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import GROUP_ORDER, Panel, Split

GROUP_COLORS = {"частые": "#1f77b4", "средние": "#ff7f0e", "редкие": "#2ca02c"}
MODEL_COLORS = {"baseline": "#7f7f7f", "nn": "#d62728"}
MODEL_NAMES = {"baseline": "сезонный наивный", "nn": "нейросеть"}


def _date_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.grid(alpha=0.3)


def plot_split(panel: Panel, split: Split, ax=None):
    """Суммарные продажи всех товаров и границы выборок."""
    total = panel.frame().sum(1)
    ax = ax or plt.subplots(figsize=(13, 3.5))[1]
    ax.plot(total.index, total.values, lw=0.8, color="black")
    ax.axvspan(split.val_start, split.test_start, color="#ff7f0e", alpha=0.15, label="validation")
    ax.axvspan(split.test_start, split.end, color="#d62728", alpha=0.12, label="test")
    for t in split.val_origins + split.test_origins:
        ax.axvline(t, color="gray", lw=0.5, ls=":")
    ax.set_title("Суммарные продажи всех товаров по дням, пунктиром отмечены точки прогноза")
    ax.set_ylabel("шт.")
    ax.legend(loc="upper left")
    _date_axis(ax)
    return ax


def plot_examples(panel: Panel, codes_by_group: dict[str, list[str]], split: Split):
    """Примеры рядов из разных групп."""
    n = sum(len(v) for v in codes_by_group.values())
    fig, axes = plt.subplots(n, 1, figsize=(13, 2.2 * n), sharex=True)
    df = panel.frame()
    k = 0
    for g, codes in codes_by_group.items():
        for c in codes:
            ax = axes[k]
            ax.bar(df.index, df[c], width=1.0, color=GROUP_COLORS[g])
            ax.axvline(split.val_start, color="k", lw=0.8, ls="--")
            ax.axvline(split.test_start, color="k", lw=0.8, ls="--")
            ax.set_title(f"{g}: {panel.label(c)}", fontsize=10, loc="left")
            ax.set_ylabel("шт.")
            _date_axis(ax)
            k += 1
    fig.tight_layout()
    return fig


def plot_distributions(stats: pd.DataFrame, groups: pd.Series, bounds):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    s = stats.loc[groups.index]
    axes[0].hist(s["active_share"], bins=40, color="gray")
    for b in bounds:
        axes[0].axvline(b, color="k", ls="--")
    axes[0].set_title("Доля дней с продажами (train)")
    axes[0].set_xlabel("доля рабочих дней с продажами")
    for g in GROUP_ORDER:
        part = s[groups == g]
        axes[1].hist(np.log10(part["mean_daily"]), bins=40, alpha=0.6, label=g, color=GROUP_COLORS[g])
    axes[1].set_title("Средний спрос в день, log10")
    axes[1].set_xlabel("log10(шт. в день)")
    axes[1].legend()
    for g in GROUP_ORDER:
        part = s[groups == g]
        axes[2].scatter(part["ADI"], part["CV2"], s=5, alpha=0.5, label=g, color=GROUP_COLORS[g])
    axes[2].axvline(1.32, color="k", ls=":")
    axes[2].axhline(0.49, color="k", ls=":")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("ADI")
    axes[2].set_ylabel("CV$^2$")
    axes[2].set_title("Классы Syntetos-Boylan")
    axes[2].legend(markerscale=3)
    fig.tight_layout()
    return fig


def plot_value_hist(panel: Panel, items, upto):
    """Распределение дневных продаж на рабочих днях (без нулей), логарифмическая шкала."""
    t1 = panel.day(upto) + 1
    Y = panel.values[panel.items.isin(items), :t1]
    open_day = panel.values[:, :t1].sum(0) > 0
    v = Y[:, open_day].ravel()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(np.log10(v[v > 0]), bins=60, color="gray")
    ax.set_title(f"Ненулевые дневные продажи, нулей {np.mean(v == 0):.0%} от рабочих дней")
    ax.set_xlabel("log10(шт. в день)")
    return fig


def plot_learning(hist: pd.DataFrame, title: str = ""):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    ax[0].plot(hist["epoch"], hist["train_loss"], marker="o")
    ax[0].set_title("pinball на train (в масштабе y / s)")
    if "val_spl" in hist:
        ax[1].plot(hist["epoch"], hist["val_spl"], marker="o", color="#ff7f0e")
        best = hist["val_spl"].idxmin()
        ax[1].axvline(hist.loc[best, "epoch"], color="k", ls="--")
        ax[1].set_title("scaled pinball на validation")
    for a in ax:
        a.set_xlabel("эпоха")
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_forecasts(panel: Panel, f: pd.DataFrame, codes, origin, history_days: int = 56,
                   groups: pd.Series | None = None):
    """История, факт, P50 и интервал P10-P90 у нейросети и baseline для одной точки прогноза."""
    origin = pd.Timestamp(origin)
    fig, axes = plt.subplots(len(codes), 2, figsize=(15, 2.6 * len(codes)), sharex=True)
    axes = np.atleast_2d(axes)
    df = panel.frame()
    for r, c in enumerate(codes):
        hist = df.loc[origin - pd.Timedelta(days=history_days):origin - pd.Timedelta(days=1), c]
        for j, m in enumerate(["nn", "baseline"]):
            ax = axes[r, j]
            part = f[(f["item"] == c) & (f["origin"] == origin) & (f["model"] == m)].sort_values("date")
            ax.plot(hist.index, hist.values, color="black", lw=1, label="история")
            ax.plot(part["date"], part["y"], color="black", lw=1, ls="--", marker=".", label="факт")
            ax.plot(part["date"], part["p50"], color=MODEL_COLORS[m], lw=1.5, label="P50")
            ax.fill_between(part["date"], part["p10"], part["p90"], color=MODEL_COLORS[m],
                            alpha=0.25, label="P10-P90")
            ax.axvline(origin, color="gray", lw=0.8)
            g = f", {groups[c]}" if groups is not None else ""
            ax.set_title(f"{MODEL_NAMES[m]}: {panel.label(c)[:45]}{g}", fontsize=9, loc="left")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
            ax.grid(alpha=0.3)
            if r == 0 and j == 0:
                ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def plot_group_bars(tab: pd.DataFrame, metric: str, title: str):
    """Столбики метрики по группам для двух моделей. tab = metrics.summary(..., by='group')."""
    t = tab[metric].unstack("model")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.arange(len(t))
    for k, m in enumerate(["baseline", "nn"]):
        ax.bar(x + (k - 0.5) * 0.38, t[m], width=0.38, color=MODEL_COLORS[m], label=MODEL_NAMES[m])
    ax.set_xticks(x, t.index)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    return fig


def plot_by_horizon(tab: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for m in ["baseline", "nn"]:
        ax.plot(tab.index, tab[m], marker="o", color=MODEL_COLORS[m], label=MODEL_NAMES[m])
    ax.set_xlabel("шаг горизонта, дней")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_coverage(f: pd.DataFrame):
    """Coverage P10-P90 по группам: идеал 0.8."""
    t = f.groupby(["group", "model"], observed=True)["covered"].mean().unstack("model")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    x = np.arange(len(t))
    for k, m in enumerate(["baseline", "nn"]):
        ax.bar(x + (k - 0.5) * 0.38, t[m], width=0.38, color=MODEL_COLORS[m], label=MODEL_NAMES[m])
    ax.axhline(0.8, color="k", ls="--", lw=1, label="номинал 0.8")
    ax.set_xticks(x, t.index)
    ax.set_ylim(0, 1)
    ax.set_title("Coverage интервала P10-P90 на test")
    ax.legend(loc="lower right")
    return fig
