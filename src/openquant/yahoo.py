"""Zero-dependency Yahoo Finance daily price fetcher returning MarketData."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections.abc import Sequence
from datetime import datetime, timezone

import numpy as np

from openquant.data import MarketData, handle_missing


def fetch_yahoo_prices(
    symbols: Sequence[str],
    range_period: str = "2y",
    interval: str = "1d",
    timeout: float = 15.0,
) -> MarketData:
    """Fetch daily adjusted close prices from Yahoo Finance Chart API using Python stdlib only.

    Args:
        symbols: Tickers such as ["SPY", "QQQ", "TLT", "GLD"] or ["005930.KS", "000660.KS"].
        range_period: Yahoo Finance range string ('6mo', '1y', '2y', '5y', 'max').
        interval: Bar interval ('1d', '1wk').
        timeout: HTTP timeout in seconds.
    """
    syms = [s.strip().upper() for s in symbols if s.strip()]
    if not syms:
        raise ValueError("symbols must contain at least one ticker")

    series_by_sym: dict[str, dict[str, float]] = {}
    headers = {"User-Agent": "Mozilla/5.0 (OpenQuant-AI/0.1)"}

    for sym in syms:
        q = urllib.parse.quote(sym, safe="")
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{q}"
            f"?range={urllib.parse.quote(range_period)}&interval={urllib.parse.quote(interval)}"
        )
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        chart = payload.get("chart", {})
        if chart.get("error"):
            raise RuntimeError(f"Yahoo Finance error for {sym}: {chart['error']}")
        results = chart.get("result") or []
        if not results:
            raise RuntimeError(f"No data returned for symbol {sym}")

        res0 = results[0]
        timestamps = res0.get("timestamp") or []
        ind = res0.get("indicators", {})
        adj = (ind.get("adjclose") or [{}])[0].get("adjclose")
        closes = adj if adj else (ind.get("quote") or [{}])[0].get("close")
        if not timestamps or not closes:
            raise RuntimeError(f"Empty price series for symbol {sym}")

        day_map: dict[str, float] = {}
        for ts, val in zip(timestamps, closes):
            if val is None:
                continue
            dt_str = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
            day_map[dt_str] = float(val)
        series_by_sym[sym] = day_map

    # Align on sorted union of dates and forward-fill holiday gaps without lookahead
    all_dates = sorted({d for m in series_by_sym.values() for d in m})
    if not all_dates:
        raise RuntimeError("No overlapping price observations found.")

    mat = np.full((len(all_dates), len(syms)), np.nan, dtype=float)
    for j, sym in enumerate(syms):
        dm = series_by_sym[sym]
        for i, dt in enumerate(all_dates):
            if dt in dm:
                mat[i, j] = dm[dt]

    mat = handle_missing(mat, method="ffill")
    return MarketData(dates=all_dates, symbols=syms, close=mat)
