"""Buy rules and the exit plan. There are two systems, picked with `system`.

breakout (default)
  BUY (decided at the daily close, bought at the next open) when all of these are true:
    1. Uptrend: close above the 50 and 200 DMA, and 50 DMA above 200 DMA.
    2. Close above 100, and 1-month average volume x price above 5 crore.
    3. Volume above 1.5x its 1-month average.
    4. The day closes above the nearest resistance: the lowest swing high above the
       previous close, or the 52w high when there is none.
    5. Nifty 50 is above its 200 DMA (market filter).
  Optional, off by default: Supertrend is up (supertrend_filter).
  SELL:
    T1 = buy price + 3 ATR (or a fixed % above the buy price when t1_fixed_pct is set). Book 50% there.
    After T1: sell the rest when a day closes below max(buy price, highest close since the buy - 3 ATR).
    With trail_floor off, the buy price is not used.

screener (the first version)
  BUY: your screener passed today or in the last `setup_window - 1` days, and Nifty 50 is above its 200 DMA.
  SELL: T1 as above. After T1: sell the rest when a day closes below the buy price, or Supertrend turns down.

Both systems, before T1, depend on exit_mode:
    hold: sell only when a day closes below the 200 DMA (the uptrend is over)
    stop: sell when a day closes below buy price - 2 ATR

Optional for both: at least `min_score` of these 5 confirmations. Off by default (min_score = 0)
because on Nifty 500 over 10 years they cut trades without improving the average trade.
    MACD above its signal line
    ADX >= 20 and +DI above -DI
    Close in the upper half of the day's range
    Close not more than 3 ATR above the 20 EMA
    Close above the previous 52w high, or at least 2 ATR below it

scan, holdings and backtest all run through this file, so they follow the same rules.
swing_strategy.pine implements the same rules for TradingView.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from indicators import adx_dmi, atr, ema, macd, sma, supertrend, swing_levels
from screener import ScreenerParams, add_screener

SYSTEMS = ("breakout", "screener")
ATR_TARGETS = (1, 2, 3)  # target levels shown in every report: buy price + 1, 2 and 3 ATR


@dataclass
class Params:
    system: str = "breakout"  # "breakout" or "screener" (the first version)
    # Buy rules
    setup_window: int = 3  # screener system: a screener hit stays valid this many days (1 = same day only)
    breakout_window: int = 1  # breakout system: a breakout stays valid this many days (1 = same day only)
    supertrend_filter: bool = False  # breakout system: buy only while Supertrend is up (off: tested no better)
    pivot_len: int = 5  # a swing high / low is the extreme of this many bars on each side
    pivot_keep: int = 20  # recent swing highs / lows kept as resistance / support levels
    use_market_filter: bool = True
    market_symbol: str = "^NSEI"  # Nifty 50 on Yahoo (NSE:NIFTY on TradingView)
    market_dma: int = 200
    min_score: int = 0  # optional confirmations needed, out of 5 (0 = off)
    ema_len: int = 20
    st_atr_len: int = 10
    st_factor: float = 3.0
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    adx_len: int = 14
    adx_min: float = 20.0
    max_ext_atr: float = 3.0
    min_room_atr: float = 2.0
    # Exit plan
    exit_mode: str = "hold"  # "hold" or "stop"
    atr_len: int = 14
    stop_atr: float = 2.0
    t1_atr: float = 3.0
    t1_fixed_pct: float = 0.0  # above 0: T1 = buy price + this %, and t1_atr is not used
    t1_book_pct: float = 50.0
    trail_atr: float = 3.0  # breakout system: after T1, sell on a close this many ATR below the highest close
    trail_floor: bool = True  # breakout system: after T1, also sell on a close below the buy price
    trend_dma: int = 200
    # Backtest
    cost_pct: float = 0.15  # per side: STT, exchange, stamp duty, GST, DP charges
    capital: float = 1_000_000.0


CONFIRMATIONS = {
    "c_macd": "MACD above signal",
    "c_adx": "ADX strong with +DI above -DI",
    "c_candle": "Close in upper half of day's range",
    "c_ext": "Not stretched above 20 EMA",
    "c_room": "Room below 52w high, or breakout",
}


def market_ok(market: Optional[pd.DataFrame], p: Params) -> Optional[pd.Series]:
    """True on days the index closed above its DMA."""
    if market is None or not p.use_market_filter:
        return None
    return market["close"] > sma(market["close"], p.market_dma)


def build_signals(
    prices: pd.DataFrame, p: Params, sp: ScreenerParams, market: Optional[pd.Series] = None
) -> pd.DataFrame:
    """`market` is the output of market_ok(). None means no market filter."""
    d = add_screener(prices.copy(), sp)
    d["ema"] = ema(d["close"], p.ema_len)
    d["atr"] = atr(d, p.atr_len)
    d["st_line"], d["st_dir"] = supertrend(d, p.st_factor, p.st_atr_len)
    d["st_bull"] = d["st_dir"] < 0
    d["macd"], d["macd_sig"], _ = macd(d["close"], p.macd_fast, p.macd_slow, p.macd_signal)
    d["di_plus"], d["di_minus"], d["adx"] = adx_dmi(d, p.adx_len, p.adx_len)
    d["trend_dma"] = sma(d["close"], p.trend_dma)

    prev_high52 = d["high52"].shift(1)
    d["c_macd"] = d["macd"] > d["macd_sig"]
    d["c_adx"] = (d["adx"] >= p.adx_min) & (d["di_plus"] > d["di_minus"])
    d["c_candle"] = (d["close"] - d["low"]) >= 0.5 * (d["high"] - d["low"])
    d["c_ext"] = (d["close"] - d["ema"]) <= p.max_ext_atr * d["atr"]
    d["c_room"] = (d["close"] >= prev_high52) | ((prev_high52 - d["close"]) >= p.min_room_atr * d["atr"])
    d["score"] = d[list(CONFIRMATIONS)].sum(axis=1).astype(int)

    d["support"], d["resistance"] = swing_levels(d, p.pivot_len, p.pivot_keep)
    d["resistance"] = d["resistance"].fillna(d["high52"].where(d["high52"] > d["close"]))
    d["broke"] = d["resistance"].shift(1)  # the level a breakout has to close above
    d["uptrend"] = (d["close"] > d["dma_fast"]) & (d["close"] > d["dma_slow"]) & (d["dma_fast"] > d["dma_slow"])
    d["liquid"] = (d["close"] > sp.min_price) & (d["vol_avg"] * d["close"] > sp.min_turnover)
    d["vol_ok"] = d["volume"] > d["vol_avg"] * sp.vol_mult
    d["breakout"] = d["close"] > d["broke"]

    if p.system == "breakout":
        d["signal"] = d["uptrend"] & d["liquid"] & d["vol_ok"] & d["breakout"]
        if p.supertrend_filter:
            d["signal"] &= d["st_bull"]
        window = p.breakout_window
    else:
        d["signal"] = d["screener"]
        window = p.setup_window
    d["setup"] = d["signal"].astype(int).rolling(window, min_periods=1).max().astype(bool)
    if market is None:
        d["market_ok"] = True
    else:
        d["market_ok"] = market.astype(float).reindex(d.index).ffill().fillna(0.0) > 0
    d["buy"] = d["setup"] & d["market_ok"] & (d["score"] >= p.min_score)
    return d


def nearest_levels(d: pd.DataFrame):
    """Nearest swing-low support below and swing-high resistance above the last close.
    Resistance falls back to the 52w high when no swing high is above."""
    return d["support"].iloc[-1], d["resistance"].iloc[-1]


# ---------------------------------------------------------------------------
# Position handling (shared by backtest and holdings)
# ---------------------------------------------------------------------------


def t1_level(price: float, atr_value: float, p: Params) -> float:
    """First target for a buy at `price`: a fixed % above it if t1_fixed_pct is set, else t1_atr x ATR above it."""
    if p.t1_fixed_pct > 0:
        return price * (1 + p.t1_fixed_pct / 100)
    return price + p.t1_atr * atr_value


@dataclass
class Position:
    entry_idx: int
    entry_price: float
    qty: float
    stop: float
    t1: float
    qty_left: float
    t1_idx: Optional[int] = None
    high_close: float = -np.inf  # highest close since the buy, for the trailing exit
    entry_atr: float = np.nan  # ATR on the day before the buy, used for T1 and the stop
    legs: List[tuple] = field(default_factory=list)  # (fill_idx, price, qty, reason, signal_idx)

    @classmethod
    def open(cls, idx: int, price: float, atr_value: float, qty: float, p: Params) -> "Position":
        stop = price - p.stop_atr * atr_value
        return cls(idx, price, qty, stop, t1_level(price, atr_value, p), qty, entry_atr=atr_value)

    @property
    def t1_done(self) -> bool:
        return self.t1_idx is not None


def trail_level(pos: Position, atr_now: float, p: Params) -> float:
    """Breakout system after T1: the trail, 3 ATR below the highest close since the buy."""
    return pos.high_close - p.trail_atr * atr_now


def sell_below_after_t1(pos: Position, atr_now: float, p: Params) -> float:
    """Breakout system after T1: a close below this sells the rest. With trail_floor, never below the buy price."""
    level = trail_level(pos, atr_now, p)
    return max(pos.entry_price, level) if p.trail_floor else level


def exit_reason(
    pos: Position, close: float, st_bull: bool, trend_dma: float, atr_now: float, p: Params
) -> Optional[str]:
    """Reason to sell at the next open, judged at a day's close. Also records that close on `pos`."""
    pos.high_close = max(pos.high_close, close)
    if pos.t1_done:
        if p.system == "breakout":
            if p.trail_floor and close < pos.entry_price:
                return "Closed below buy price after T1"
            if close < trail_level(pos, atr_now, p):
                return f"Closed {p.trail_atr:g} ATR below the highest close"
            return None
        if close < pos.entry_price:
            return "Closed below buy price after T1"
        if not st_bull:
            return "Supertrend turned down"
        return None
    if p.exit_mode == "stop":
        return "Stop-loss" if close < pos.stop else None
    return f"Closed below {p.trend_dma} DMA" if close < trend_dma else None


def holding_status(d: pd.DataFrame, pos: Position, p: Params):
    """For a stock you already own: marks T1 on `pos` if it was reached since the buy,
    and returns (first earlier exit signal as (idx, reason) or None, exit reason at today's close or None)."""
    h = d["high"].to_numpy(dtype=float)
    c = d["close"].to_numpy(dtype=float)
    st_bull = d["st_bull"].to_numpy(dtype=bool)
    trend = d["trend_dma"].to_numpy(dtype=float)
    atr_v = d["atr"].to_numpy(dtype=float)
    last = len(d) - 1
    first_exit, reason = None, None
    for i in range(pos.entry_idx, last + 1):
        if not pos.t1_done and i > pos.entry_idx and h[i] >= pos.t1:
            pos.t1_idx = i
        reason = exit_reason(pos, c[i], st_bull[i], trend[i], atr_v[i], p)
        if reason and first_exit is None and i < last:
            first_exit = (i, reason)
    return first_exit, reason


@dataclass
class SimResult:
    trades: list
    equity: pd.Series
    in_market: np.ndarray
    position: Optional[Position]  # still open after the last candle


def simulate(d: pd.DataFrame, p: Params, start_idx: int = 0) -> SimResult:
    """Walk candle by candle. Decisions use the close; orders fill at the next open.
    T1 is a limit order that is live from the day after entry."""
    o = d["open"].to_numpy(dtype=float)
    h = d["high"].to_numpy(dtype=float)
    c = d["close"].to_numpy(dtype=float)
    atr_v = d["atr"].to_numpy(dtype=float)
    st_bull = d["st_bull"].to_numpy(dtype=bool)
    trend = d["trend_dma"].to_numpy(dtype=float)
    buy = d["buy"].to_numpy(dtype=bool)
    cost = p.cost_pct / 100
    n = len(d)

    cash = p.capital
    pos: Optional[Position] = None
    pending_entry, pending_exit = False, None
    trades = []
    equity = np.full(n, np.nan)
    in_market = np.zeros(n, dtype=bool)

    for i in range(start_idx, n):
        # 1. Orders from yesterday's close fill at today's open.
        if pending_exit and pos is not None:
            cash += pos.qty_left * o[i] * (1 - cost)
            pos.legs.append((i, o[i], pos.qty_left, pending_exit, i - 1))
            pos.qty_left = 0.0
            trades.append(trade_record(d, pos, p))
            pos = None
        if pending_entry and pos is None:
            qty = cash / c[i - 1]  # 100% of equity, sized on the signal close like TradingView
            pos = Position.open(i, o[i], atr_v[i - 1], qty, p)
            cash -= qty * o[i] * (1 + cost)
        pending_entry, pending_exit = False, None

        # 2. T1 limit order.
        if pos is not None and not pos.t1_done and i > pos.entry_idx and h[i] >= pos.t1:
            px = max(o[i], pos.t1)
            sell = pos.qty * p.t1_book_pct / 100
            cash += sell * px * (1 - cost)
            pos.qty_left -= sell
            pos.t1_idx = i
            pos.legs.append((i, px, sell, "T1", i))
            if pos.qty_left <= 1e-9:
                trades.append(trade_record(d, pos, p))
                pos = None

        # 3. Decide at the close.
        if pos is not None:
            pending_exit = exit_reason(pos, c[i], st_bull[i], trend[i], atr_v[i], p)
        elif buy[i]:
            pending_entry = True

        equity[i] = cash + (pos.qty_left * c[i] if pos is not None else 0.0)
        in_market[i] = pos is not None

    return SimResult(trades, pd.Series(equity, index=d.index), in_market, pos)


def trade_record(d: pd.DataFrame, pos: Position, p: Params, mark_price: Optional[float] = None) -> dict:
    cost = p.cost_pct / 100
    idx = d.index
    is_open = mark_price is not None
    basis = pos.qty * pos.entry_price * (1 + cost)
    proceeds = sum(q * px * (1 - cost) for _, px, q, _, _ in pos.legs)
    if is_open:
        proceeds += pos.qty_left * mark_price * (1 - cost)
    last = pos.legs[-1] if pos.legs else None
    final_idx = len(d) - 1 if is_open else last[0]
    t1 = next((leg for leg in pos.legs if leg[3] == "T1"), None)
    # Highest price from the day after the buy (like T1) to the day the last sale was decided.
    peak_end = len(d) - 1 if is_open else last[4]
    peak_start = pos.entry_idx + 1 if peak_end > pos.entry_idx else pos.entry_idx
    peak = float(d["high"].iloc[peak_start : peak_end + 1].max())
    targets = {f"+{n} ATR": round(pos.entry_price + n * pos.entry_atr, 2) for n in ATR_TARGETS}
    return {
        "entry_date": idx[pos.entry_idx].date(),
        "entry_price": round(pos.entry_price, 2),
        "atr": round(pos.entry_atr, 2),
        **targets,
        "t1_target": round(pos.t1, 2),
        "max_gain_atr": round((peak - pos.entry_price) / pos.entry_atr, 2),
        "t1_date": idx[t1[0]].date() if t1 else None,
        "t1_price": round(t1[1], 2) if t1 else None,
        "exit_signal_date": None if is_open else idx[last[4]].date(),
        "exit_date": None if is_open else idx[last[0]].date(),
        "exit_price": round(mark_price if is_open else last[1], 2),
        "exit_reason": "still open" if is_open else last[3],
        "return_pct": round((proceeds / basis - 1) * 100, 2),
        "days": int((idx[final_idx] - idx[pos.entry_idx]).days),
        "status": "open" if is_open else "closed",
    }


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


def summarize(trades: list) -> dict:
    r = np.array([t["return_pct"] for t in trades], dtype=float)
    if len(r) == 0:
        return {"trades": 0}
    wins, losses = r[r > 0], r[r <= 0]
    gross_loss = -losses.sum()
    reached = {
        f"reached_{n}atr_pct": float(np.mean([t.get("max_gain_atr", np.nan) >= n for t in trades])) * 100 for n in ATR_TARGETS
    }
    return {
        "trades": len(r),
        "t1_pct": float(np.mean([t.get("t1_date") is not None for t in trades])) * 100,  # share that booked at T1
        **reached,
        "win_pct": len(wins) / len(r) * 100,
        "avg_pct": r.mean(),
        "avg_win_pct": wins.mean() if len(wins) else np.nan,
        "avg_loss_pct": losses.mean() if len(losses) else np.nan,
        "profit_factor": wins.sum() / gross_loss if gross_loss > 0 else np.inf,
        "avg_days": float(np.mean([t["days"] for t in trades])),
        "best_pct": r.max(),
        "worst_pct": r.min(),
    }


def backtest(d: pd.DataFrame, p: Params, start) -> Optional[dict]:
    start_idx = int(d.index.searchsorted(pd.Timestamp(start)))
    if start_idx >= len(d) - 1:
        return None
    res = simulate(d, p, start_idx=start_idx)
    trades = list(res.trades)
    if res.position is not None:
        trades.append(trade_record(d, res.position, p, mark_price=d["close"].iloc[-1]))
    eq = res.equity.iloc[start_idx:]
    stats = summarize([t for t in trades if t["status"] == "closed"])
    stats.update(
        open_trades=sum(t["status"] == "open" for t in trades),
        strategy_pct=(eq.iloc[-1] / p.capital - 1) * 100,
        buy_hold_pct=(d["close"].iloc[-1] / d["close"].iloc[start_idx] - 1) * 100,
        max_dd_pct=((eq / eq.cummax()) - 1).min() * 100,
        in_market_pct=res.in_market[start_idx:].mean() * 100,
        years=(d.index[-1] - d.index[start_idx]).days / 365.25,
    )
    return {"stats": stats, "trades": trades}
