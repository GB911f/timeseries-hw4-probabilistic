"""Вероятностный сезонный наивный прогноз с недельной сезонностью."""

from __future__ import annotations

import numpy as np


def seasonal_naive_quantiles(history: np.ndarray, horizon: int, quantiles, season: int = 7,
                             resid_weeks: int = 16) -> np.ndarray:
    """Прогноз всех товаров из одной точки.

    history: (n_items, T), только дни до точки прогноза.
    Возвращает массив (n_items, horizon, n_quantiles).

    P50 на день T+h-1 равен продажам в тот же день недели k недель назад, где k = ceil(h / 7):
    на первой неделе горизонта берём прошлую неделю, на второй неделе позапрошлую.
    Интервал строится по эмпирическим квантилям остатков такого же прогноза с тем же
    шагом k. Остатки берём отдельно для каждого дня недели за последние resid_weeks недель,
    поэтому в субботу, когда магазин закрыт, интервал вырождается в ноль.
    """
    n, T = history.shape
    q = np.asarray(quantiles)
    out = np.zeros((n, horizon, len(q)), dtype=np.float32)
    for h in range(1, horizon + 1):
        k = int(np.ceil(h / season))
        lag = k * season
        point = history[:, T + h - 1 - lag]
        # тот же день недели, что и прогнозируемый: t = T+h-1 - 7j
        days = T + h - 1 - season * np.arange(1, resid_weeks + 3)
        days = days[(days < T) & (days - lag >= 0)][:resid_weeks]
        resid = history[:, days] - history[:, days - lag]
        rq = np.quantile(resid, q, axis=1).T              # (n, n_q)
        rq = rq - rq[:, [len(q) // 2]]                    # медиана остатков переносится в ноль
        out[:, h - 1, :] = np.maximum(point[:, None] + rq, 0.0)
    return np.sort(out, axis=-1)
