"""Indicator maths written to match TradingView's built-ins (ta.*), so the Python
scripts and swing_strategy.pine give the same signals on the same candles."""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import pandas as pd


def sma(src: pd.Series, length: int) -> pd.Series:
    return src.rolling(length).mean()


def ema(src: pd.Series, length: int) -> pd.Series:
    return src.ewm(span=length, adjust=False).mean()


def rma(src: pd.Series, length: int) -> pd.Series:
    """Wilder smoothing (ta.rma): starts from an SMA, then alpha = 1 / length."""
    vals = src.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    alpha = 1.0 / length
    prev = np.nan
    for i in range(len(vals)):
        if np.isnan(prev):
            if i >= length - 1:
                window = vals[i - length + 1 : i + 1]
                if not np.isnan(window).any():
                    prev = window.mean()
        else:
            prev = alpha * vals[i] + (1 - alpha) * prev
        out[i] = prev
    return pd.Series(out, index=src.index)


def true_range(df: pd.DataFrame, first_bar_hl: bool = True) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1, skipna=False)
    if first_bar_hl and len(tr):
        tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]
    return tr


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    return rma(true_range(df, first_bar_hl=True), length)


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    change = close.diff()
    up = rma(change.clip(lower=0), length)
    down = rma((-change).clip(lower=0), length)
    value = 100 - 100 / (1 + up / down)
    value = value.where(up != 0, 0.0)
    return value.where(down != 0, 100.0).where(up.notna() & down.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def adx_dmi(df: pd.DataFrame, di_len: int = 14, adx_len: int = 14):
    """Returns (+DI, -DI, ADX) like ta.dmi."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0).where(up.notna())
    minus_dm = down.where((down > up) & (down > 0), 0.0).where(down.notna())
    tr = rma(true_range(df, first_bar_hl=False), di_len)
    plus = (100 * rma(plus_dm, di_len) / tr).ffill()
    minus = (100 * rma(minus_dm, di_len) / tr).ffill()
    total = plus + minus
    adx = 100 * rma((plus - minus).abs() / total.where(total != 0, 1.0), adx_len)
    return plus, minus, adx


def supertrend(df: pd.DataFrame, factor: float = 3.0, atr_len: int = 10):
    """Returns (line, direction) like ta.supertrend. direction -1 = uptrend, 1 = downtrend."""
    atr_v = atr(df, atr_len).to_numpy()
    hl2 = ((df["high"] + df["low"]) / 2).to_numpy()
    close = df["close"].to_numpy()
    n = len(df)
    lower = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    line = np.full(n, np.nan)
    direction = np.full(n, np.nan)

    def nz(x: float) -> float:
        return 0.0 if np.isnan(x) else x

    for i in range(n):
        lb = hl2[i] - factor * atr_v[i]
        ub = hl2[i] + factor * atr_v[i]
        prev_lb = nz(lower[i - 1]) if i else 0.0
        prev_ub = nz(upper[i - 1]) if i else 0.0
        prev_close = close[i - 1] if i else np.nan
        lower[i] = lb if (lb > prev_lb or prev_close < prev_lb) else prev_lb
        upper[i] = ub if (ub < prev_ub or prev_close > prev_ub) else prev_ub
        if i == 0 or np.isnan(atr_v[i - 1]):
            d = 1
        elif line[i - 1] == prev_ub:
            d = -1 if close[i] > upper[i] else 1
        else:
            d = 1 if close[i] < lower[i] else -1
        direction[i] = d
        line[i] = lower[i] if d == -1 else upper[i]
    return pd.Series(line, index=df.index), pd.Series(direction, index=df.index)


def pivots(df: pd.DataFrame, length: int = 5):
    """Swing highs and lows: a bar whose high (low) is the highest (lowest) of
    `length` bars on each side. Values sit on the pivot bar; the last `length`
    bars are never pivots because they are not confirmed yet."""
    win = 2 * length + 1
    ph = df["high"].where(df["high"] == df["high"].rolling(win, center=True).max())
    pl = df["low"].where(df["low"] == df["low"].rolling(win, center=True).min())
    return ph, pl


def swing_levels(df: pd.DataFrame, length: int = 5, keep: int = 20):
    """Nearest support below and resistance above each day's close, from the last `keep`
    swing highs and swing lows. A swing point counts only from the day it is confirmed,
    `length` bars later, so every value was known at that day's close (safe for backtests).
    Returns (support, resistance); NaN where there is no level on that side."""
    ph, pl = pivots(df, length)
    ph_v, pl_v = ph.to_numpy(dtype=float), pl.to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    n = len(df)
    support, resistance = np.full(n, np.nan), np.full(n, np.nan)
    highs, lows = deque(maxlen=keep), deque(maxlen=keep)
    for i in range(n):
        k = i - length
        if k >= 0:
            if not math.isnan(ph_v[k]):
                highs.append(ph_v[k])
            if not math.isnan(pl_v[k]):
                lows.append(pl_v[k])
        above = [v for v in highs if v > close[i]]
        below = [v for v in lows if v < close[i]]
        if above:
            resistance[i] = min(above)
        if below:
            support[i] = max(below)
    return pd.Series(support, index=df.index), pd.Series(resistance, index=df.index)
