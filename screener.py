"""Your stock-selection screener (Screener.in formula), checked on every daily candle.

    Market Capitalization > 10000 AND
    Current price > 100 AND
    Current price > DMA 50 AND
    Current price > DMA 200 AND
    DMA 50 > DMA 200 AND
    RSI > 60 AND RSI <= 65 AND
    Volume > Volume 1month average * 1.5 AND
    Volume 1month average * Current price > 50000000 AND
    Down from 52w high < 15

Free data has no daily market-cap history, so `scan` checks today's market cap
and backtests skip that one condition.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from indicators import rsi, sma


@dataclass
class ScreenerParams:
    min_mcap_cr: float = 10000.0
    min_price: float = 100.0
    dma_fast: int = 50
    dma_slow: int = 200
    rsi_len: int = 14
    rsi_above: float = 60.0
    rsi_at_most: float = 65.0
    vol_avg_len: int = 21  # about one month of trading days
    vol_mult: float = 1.5
    min_turnover: float = 5e7  # 1-month average volume x price, in rupees (5 crore)
    max_down_pct: float = 15.0  # % below the 52-week high


HIGH52_LEN = 252


def add_screener(d: pd.DataFrame, sp: ScreenerParams) -> pd.DataFrame:
    close = d["close"]
    d["dma_fast"] = sma(close, sp.dma_fast)
    d["dma_slow"] = sma(close, sp.dma_slow)
    d["rsi"] = rsi(close, sp.rsi_len)
    d["vol_avg"] = sma(d["volume"], sp.vol_avg_len)
    d["high52"] = d["high"].rolling(HIGH52_LEN).max()
    d["down_pct"] = (d["high52"] - close) / d["high52"] * 100
    d["screener"] = (
        (close > sp.min_price)
        & (close > d["dma_fast"])
        & (close > d["dma_slow"])
        & (d["dma_fast"] > d["dma_slow"])
        & (d["rsi"] > sp.rsi_above)
        & (d["rsi"] <= sp.rsi_at_most)
        & (d["volume"] > d["vol_avg"] * sp.vol_mult)
        & (d["vol_avg"] * close > sp.min_turnover)
        & (d["down_pct"] < sp.max_down_pct)
    )
    return d
