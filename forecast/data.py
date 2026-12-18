"""Загрузка Online Retail, очистка, дневная панель, разбиение и группы товаров."""

from __future__ import annotations

import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_URLS = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx",
    "https://archive.ics.uci.edu/static/public/352/online+retail.zip",
)
XLSX_NAME = "Online Retail.xlsx"

# Банковские праздники Великобритании и рождественские каникулы магазина.
# Эти даты известны заранее, поэтому их можно подавать модели и на горизонте прогноза.
UK_HOLIDAYS = pd.to_datetime([
    "2010-12-24", "2010-12-25", "2010-12-26", "2010-12-27", "2010-12-28", "2010-12-29",
    "2010-12-30", "2010-12-31", "2011-01-01", "2011-01-02", "2011-01-03",
    "2011-04-22", "2011-04-25", "2011-04-29", "2011-05-02", "2011-05-30", "2011-08-29",
])


def download_dataset(data_dir: str | Path) -> Path:
    """Скачивает Online Retail.xlsx в data_dir, если файла там ещё нет."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    xlsx = data_dir / XLSX_NAME
    if xlsx.exists():
        return xlsx
    for url in DATA_URLS:
        target = data_dir / Path(url).name.replace("%20", " ")
        try:
            urllib.request.urlretrieve(url, target)
        except OSError:
            continue
        if target.suffix == ".zip":
            with zipfile.ZipFile(target) as zf:
                zf.extract(XLSX_NAME, data_dir)
        if xlsx.exists():
            return xlsx
    raise RuntimeError(f"Не удалось скачать датасет, положите {XLSX_NAME} в {data_dir} вручную")


def load_transactions(xlsx_path: str | Path) -> pd.DataFrame:
    """Читает Excel и кэширует его в pickle рядом с файлом."""
    xlsx_path = Path(xlsx_path)
    cache = xlsx_path.with_suffix(".pkl")
    if cache.exists() and cache.stat().st_mtime >= xlsx_path.stat().st_mtime:
        return pd.read_pickle(cache)
    df = pd.read_excel(xlsx_path, dtype={"InvoiceNo": str, "StockCode": str})
    df["StockCode"] = df["StockCode"].str.strip().str.upper()
    df["Description"] = df["Description"].astype("string").str.strip()
    df.to_pickle(cache)
    return df


def _drop_cancelled_pairs(pos: pd.DataFrame, canc: pd.DataFrame) -> pd.Index:
    """Индексы продаж, которые потом отменены целиком.

    Пара ищется по покупателю, товару и количеству, отмена должна быть позже продажи.
    Так уходят, например, ошибочные заказы на 80995 и 74215 штук.
    """
    key = ["CustomerID", "StockCode", "Qabs"]
    p = pos.dropna(subset=["CustomerID"]).assign(Qabs=lambda d: d["Quantity"])
    c = canc.dropna(subset=["CustomerID"]).assign(Qabs=lambda d: -d["Quantity"])
    p = p.reset_index().sort_values("InvoiceDate")
    c = c.sort_values("InvoiceDate")
    drop = []
    used = set()
    groups = p.groupby(key)
    for k, row in c.groupby(key):
        if k not in groups.groups:
            continue
        cand = groups.get_group(k)
        for t in row["InvoiceDate"]:
            ok = cand[(cand["InvoiceDate"] <= t) & ~cand["index"].isin(used)]
            if len(ok):
                i = ok["index"].iloc[-1]
                used.add(i)
                drop.append(i)
    return pd.Index(drop)


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Очистка транзакций. Возвращает чистые продажи и таблицу с числом удалённых строк."""
    steps = []
    n0 = len(df)
    is_product = df["StockCode"].str.match(r"^\d{5}")
    steps.append(("служебные коды (POST, DOT, M, BANK CHARGES и т.п.)", int((~is_product).sum())))
    d = df[is_product]
    canc = d[d["InvoiceNo"].str.startswith("C")]
    steps.append(("строки отмен (счёт начинается на C)", len(canc)))
    d = d[~d["InvoiceNo"].str.startswith("C")]
    bad = (d["Quantity"] <= 0) | (d["UnitPrice"] <= 0)
    steps.append(("Quantity <= 0 или цена <= 0 (списания, корректировки)", int(bad.sum())))
    d = d[~bad]
    pairs = _drop_cancelled_pairs(d, canc)
    steps.append(("продажи, отменённые позже тем же покупателем", len(pairs)))
    d = d.drop(index=pairs).copy()
    d["Date"] = d["InvoiceDate"].dt.normalize()
    report = pd.DataFrame(steps, columns=["что удалено", "строк"])
    report.loc[len(report)] = ["осталось строк", len(d)]
    report.loc[len(report)] = ["было строк", n0]
    return d, report


@dataclass
class Panel:
    """Дневная панель: values[i, t] = суммарный Quantity товара i в день t."""
    values: np.ndarray          # (n_items, n_days), float32
    dates: pd.DatetimeIndex
    items: pd.Index             # StockCode
    descr: pd.Series            # StockCode -> описание

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def n_days(self) -> int:
        return len(self.dates)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.values.T, index=self.dates, columns=self.items)

    def day(self, date) -> int:
        return int(self.dates.get_loc(pd.Timestamp(date)))

    def first_sale(self) -> np.ndarray:
        """Номер дня первой продажи каждого товара."""
        nz = self.values > 0
        return np.where(nz.any(1), nz.argmax(1), self.n_days)

    def label(self, code: str) -> str:
        return f"{code} {self.descr.get(code, '')}".strip()


def build_panel(clean: pd.DataFrame, start: str, end: str) -> Panel:
    """Панель по календарным дням. День без продаж товара = 0."""
    part = clean[(clean["Date"] >= start) & (clean["Date"] <= end)]
    q = part.groupby(["StockCode", "Date"])["Quantity"].sum().unstack("Date")
    dates = pd.date_range(start, end, freq="D")
    q = q.reindex(columns=dates).fillna(0.0)
    descr = clean.groupby("StockCode")["Description"].agg(
        lambda s: s.value_counts().index[0] if s.notna().any() else "")
    return Panel(q.to_numpy(np.float32), dates, q.index, descr.reindex(q.index).fillna(""))


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Календарь, известный заранее: день недели и признак выходного дня магазина."""
    cal = pd.DataFrame(index=dates)
    cal["dow"] = dates.day_of_week
    cal["closed"] = ((dates.day_of_week == 5) | dates.isin(UK_HOLIDAYS)).astype(np.float32)
    return cal


# ---------------------------------------------------------------------------
# Разбиение по времени
# ---------------------------------------------------------------------------

@dataclass
class Split:
    """Границы выборок и точки прогноза (origin = первый день прогноза)."""
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    test_start: pd.Timestamp
    end: pd.Timestamp
    val_origins: list[pd.Timestamp]
    test_origins: list[pd.Timestamp]
    horizon: int

    def table(self) -> pd.DataFrame:
        rows = [
            ("train", None, self.train_end, "-", "обучение"),
            ("validation", self.val_start, self.test_start - pd.Timedelta(days=1),
             len(self.val_origins), "подбор гиперпараметров и ранняя остановка"),
            ("test", self.test_start, self.end, len(self.test_origins), "итоговое сравнение"),
        ]
        out = pd.DataFrame(rows, columns=["выборка", "с", "по", "точек прогноза", "для чего"])
        return out


def make_split(cfg: dict, panel: Panel) -> Split:
    h = cfg["horizon"]
    step = cfg["origin_step"]
    val_start = pd.Timestamp(cfg["val_start"])
    test_start = pd.Timestamp(cfg["test_start"])
    end = panel.dates[-1]

    def origins(lo, hi):
        out, t = [], lo
        while t + pd.Timedelta(days=h - 1) <= hi:
            out.append(t)
            t += pd.Timedelta(days=step)
        return out

    return Split(
        train_end=val_start - pd.Timedelta(days=1),
        val_start=val_start,
        test_start=test_start,
        end=end,
        val_origins=origins(val_start, test_start - pd.Timedelta(days=1)),
        test_origins=origins(test_start, end),
        horizon=h,
    )


# ---------------------------------------------------------------------------
# Статистики товаров и группы (только по train)
# ---------------------------------------------------------------------------

def item_stats(panel: Panel, upto: pd.Timestamp) -> pd.DataFrame:
    """Характеристики рядов по дням до upto включительно.

    Доли считаются по дням, когда магазин работал (были хоть какие-то продажи),
    и только начиная с первой продажи товара. ADI и CV^2 как у Syntetos и Boylan.
    """
    t1 = panel.day(upto) + 1
    Y = panel.values[:, :t1]
    open_day = Y.sum(0) > 0
    first = panel.first_sale()
    rows = []
    for i, code in enumerate(panel.items):
        f = first[i]
        if f >= t1:
            rows.append((code, np.nan, 0, 0, np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        mask = open_day.copy()
        mask[:f] = False
        y = Y[i, mask]
        nz = y[y > 0]
        n_days = int(mask.sum())
        active = len(nz) / n_days
        adi = n_days / len(nz)
        cv2 = (nz.std() / nz.mean()) ** 2 if len(nz) > 1 else 0.0
        rows.append((code, f, n_days, len(nz), active, adi, cv2, Y[i, f:].mean(), y.sum()))
    out = pd.DataFrame(rows, columns=["StockCode", "first_day", "open_days", "active_days",
                                      "active_share", "ADI", "CV2", "mean_daily", "total"])
    out = out.set_index("StockCode")
    out["first_sale"] = [panel.dates[int(f)] if f == f else pd.NaT for f in out["first_day"]]
    return out


def eval_items(stats: pd.DataFrame, panel: Panel, train_end: pd.Timestamp, cfg: dict) -> pd.Index:
    """Товары, на которых считаем качество. Правила используют только train."""
    t_end = panel.day(train_end)
    min_age = cfg["min_history_days"]
    recent = cfg["recent_window"]
    last_sale = np.array([
        np.flatnonzero(panel.values[i, :t_end + 1])[-1] if panel.values[i, :t_end + 1].any() else -1
        for i in range(panel.n_items)])
    ok = (
        (stats["first_day"] <= t_end - min_age + 1)
        & (stats["active_days"] >= cfg["min_active_days"])
        & (pd.Series(last_sale, index=panel.items) >= t_end - recent + 1)
    )
    return stats.index[ok.to_numpy()]


GROUP_ORDER = ["частые", "средние", "редкие"]


def assign_groups(stats: pd.DataFrame, items: pd.Index, bounds: tuple[float, float]) -> pd.Series:
    """Группа по доле дней с продажами (по train): редкие < b1 <= средние < b2 <= частые."""
    s = stats.loc[items, "active_share"]
    b1, b2 = bounds
    g = np.where(s >= b2, "частые", np.where(s >= b1, "средние", "редкие"))
    return pd.Series(pd.Categorical(g, categories=GROUP_ORDER), index=items, name="группа")


def syntetos_boylan(stats: pd.DataFrame) -> pd.Series:
    """Классы спроса по ADI и CV^2 (границы 1.32 и 0.49)."""
    adi, cv2 = stats["ADI"], stats["CV2"]
    cls = np.select(
        [(adi < 1.32) & (cv2 < 0.49), (adi < 1.32), (cv2 < 0.49)],
        ["smooth", "erratic", "intermittent"], default="lumpy")
    return pd.Series(cls, index=stats.index)


def group_profile(stats: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Сравнение групп товаров по train."""
    s = stats.loc[groups.index].assign(группа=groups)
    total = s["total"].sum()
    out = s.groupby("группа", observed=True).agg(
        товаров=("total", "size"),
        доля_дней_с_продажами=("active_share", "median"),
        ADI=("ADI", "median"),
        CV2=("CV2", "median"),
        средний_спрос_в_день=("mean_daily", "median"),
        доля_объёма=("total", lambda x: x.sum() / total),
    )
    return out.round(3)
