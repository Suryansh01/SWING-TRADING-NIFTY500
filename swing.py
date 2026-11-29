#!/usr/bin/env python3
"""Swing / positional trading helper for NSE stocks on daily candles.

  python swing.py scan                              BUY list for today on Nifty 500
  python swing.py scan TCS INFY --backtest-years 10 same, plus each stock's backtest
  python swing.py holdings holdings.csv             plan for stocks you already own
  python swing.py backtest TCS INFY --years 10      test the same rules on past data

Two systems: breakout (default) and screener (the first version, --system screener).
Change any rule without editing code:  --set t1_atr=2 --set trail_atr=3
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import time
import urllib.request
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from screener import ScreenerParams
from strategy import (
    ATR_TARGETS,
    CONFIRMATIONS,
    SYSTEMS,
    Params,
    Position,
    backtest,
    build_signals,
    holding_status,
    market_ok,
    nearest_levels,
    sell_below_after_t1,
    summarize,
    t1_level,
    trail_level,
)

warnings.filterwarnings("ignore", module="urllib3")

HERE = Path(__file__).resolve().parent
CACHE = HERE / "data_cache"
NIFTY500_URL = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
IST = timezone(timedelta(hours=5, minutes=30))
WARMUP_DAYS = 3 * 365  # extra history so the 200 DMA and 52w high are settled
MIN_BARS = 260
CACHE_MINUTES = 60  # downloaded prices are reused this long, so a run after the close gets the final candle


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def yahoo_symbol(sym: str) -> str:
    return sym if "." in sym or sym.startswith("^") else f"{sym}.NS"


def repair_price_steps(df: pd.DataFrame) -> tuple:
    """Yahoo sometimes leaves a split, bonus or demerger out of the older prices. It shows as a
    jump of 25% or more that is already there at the open, which NSE price bands do not allow in
    normal trading. Everything before such a jump is scaled so the history is continuous again.
    Returns (prices, dates of the jumps)."""
    prev_close = df["close"].shift(1)
    gap = df["open"] / prev_close
    move = df["close"] / prev_close
    step = ((gap < 0.75) & (move < 0.80)) | ((gap > 1.40) & (move > 1.25))
    if not step.any():
        return df, []
    ratio = gap.where(step, 1.0).to_numpy(dtype=float, copy=True)
    at = np.flatnonzero(step.to_numpy())
    for a, b in zip(at[:-1], at[1:]):
        if b == a + 1 and 0.85 < ratio[a] * ratio[b] < 1.15:
            ratio[a] = 1.0 / ratio[b]  # one wrongly scaled candle (up and straight back): fix that candle only
    factor = np.append(np.cumprod(ratio[::-1])[::-1][1:], 1.0)  # product of every later jump
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col] * factor
    out["volume"] = out["volume"] / factor
    return out, [df.index[i] for i in at]


def load_prices(symbols: list, start: date) -> dict:
    """Daily OHLCV from Yahoo (split-adjusted, like TradingView). Cached for the day."""
    data = _download_prices(symbols, start)
    repaired = []
    for s, df in data.items():
        data[s], steps = repair_price_steps(df)
        repaired += [f"{s} {day:%d %b %Y}" for day in steps]
    if repaired:
        print(f"Fixed a split, bonus or demerger missing from Yahoo's older prices: {', '.join(repaired)}")
    return data


def _download_prices(symbols: list, start: date) -> dict:
    import yfinance as yf

    CACHE.mkdir(exist_ok=True)
    today = date.today().isoformat()
    for f in CACHE.glob("*__*.csv"):
        if not f.stem.endswith(today):
            f.unlink()

    data, missing = {}, []
    fresh_after = time.time() - CACHE_MINUTES * 60
    for s in symbols:
        f = CACHE / f"{s}__{start.isoformat()}__{today}.csv"
        if f.exists() and f.stat().st_mtime > fresh_after:
            data[s] = pd.read_csv(f, index_col=0, parse_dates=True)
        else:
            missing.append(s)

    failed = []
    for k in range(0, len(missing), 50):
        chunk = missing[k : k + 50]
        if len(missing) > 50:
            print(f"Downloading {k + 1}-{k + len(chunk)} of {len(missing)} ...")
        raw = yf.download(
            [yahoo_symbol(s) for s in chunk],
            start=start.isoformat(),
            auto_adjust=False,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        for s in chunk:
            try:
                df = raw[yahoo_symbol(s)] if isinstance(raw.columns, pd.MultiIndex) else raw
                df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
            except KeyError:
                failed.append(s)
                continue
            df = df.dropna(subset=["open", "high", "low", "close"])
            if df.empty:
                failed.append(s)
                continue
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df.to_csv(CACHE / f"{s}__{start.isoformat()}__{today}.csv")
            data[s] = df
    if failed:
        print(f"No data for: {', '.join(failed)}")
    return data


def load_market(p: Params, start: date):
    """Daily True/False: Nifty 50 above its DMA. None when the filter is off."""
    if not p.use_market_filter:
        return None
    m = load_prices([p.market_symbol], start).get(p.market_symbol)
    if m is None:
        print("Could not load Nifty 50, so the market filter is off for this run.")
        return None
    return market_ok(m, p)


def market_cap_cr(sym: str) -> float:
    import yfinance as yf

    try:
        mc = yf.Ticker(yahoo_symbol(sym)).fast_info["marketCap"]
        return mc / 1e7 if mc else np.nan
    except Exception:
        return np.nan


def nifty500() -> list:
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "nifty500.csv"
    if not f.exists() or time.time() - f.stat().st_mtime > 7 * 86400:
        try:
            req = urllib.request.Request(NIFTY500_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                f.write_bytes(r.read())
        except Exception as e:
            if not f.exists():
                raise SystemExit(f"Could not download the Nifty 500 list ({e}). Pass symbols or --file instead.")
    return pd.read_csv(f)["Symbol"].astype(str).str.strip().tolist()


def read_symbol_file(path: str) -> list:
    text = Path(path).read_text()
    first = text.splitlines()[0] if text.strip() else ""
    if "," in first or "symbol" in first.lower():
        df = pd.read_csv(path)
        col = next((c for c in df.columns if c.strip().lower() == "symbol"), df.columns[0])
        return df[col].astype(str).str.strip().tolist()
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def resolve_symbols(args, default_universe: bool) -> list:
    syms = [s.upper() for s in args.symbols]
    if args.file:
        syms += [s.upper() for s in read_symbol_file(args.file)]
    if args.universe == "nifty500" or (default_universe and not syms):
        syms += nifty500()
    return list(dict.fromkeys(syms))


def warn_if_live(last_day: pd.Timestamp) -> None:
    now = datetime.now(IST)
    if last_day.date() == now.date() and now.weekday() < 5 and (9, 15) <= (now.hour, now.minute) < (15, 30):
        print("Note: market is open, so today's candle is still forming. Signals are final after 3:30 PM IST.\n")


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def make_params(args) -> tuple:
    p, sp = Params(), ScreenerParams()
    if getattr(args, "system", None):
        p.system = args.system
    if getattr(args, "mode", None) in ("hold", "stop"):
        p.exit_mode = args.mode
    for item in args.set or []:
        key, sep, raw = item.partition("=")
        target = p if hasattr(p, key) else sp if hasattr(sp, key) else None
        if not sep or target is None:
            names = ", ".join(f.name for f in dataclasses.fields(p) + dataclasses.fields(sp))
            raise SystemExit(f"Bad --set {item!r}. Use key=value with one of: {names}")
        current = getattr(target, key)
        if isinstance(current, bool):
            value = raw.strip().lower() in ("1", "true", "yes", "on")
        else:
            value = type(current)(raw)
        setattr(target, key, value)
    if p.exit_mode not in ("hold", "stop"):
        raise SystemExit("exit_mode must be hold or stop")
    if p.system not in SYSTEMS:
        raise SystemExit(f"system must be one of: {', '.join(SYSTEMS)}")
    return p, sp


def fmt(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, (float, np.floating)) and math.isnan(x)):
        return "-"
    if isinstance(x, (float, np.floating)) and math.isinf(x):
        return "inf"
    return f"{x:,.{nd}f}"


def parse_date(value) -> pd.Timestamp:
    """YYYY-MM-DD, or DD-MM-YYYY / DD/MM/YYYY."""
    s = str(value).strip()
    if len(s) >= 10 and s[4] in "-/":
        return pd.Timestamp(s)
    return pd.to_datetime(s, dayfirst=True)


def print_table(rows: list, cols: list) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)[cols]
    print(df.to_string(index=False, float_format=lambda x: f"{x:,.2f}", na_rep="-"))


def exit_rule_text(p: Params) -> str:
    """How a trade is sold before T1."""
    if p.exit_mode == "stop":
        return f"stop-loss at buy - {p.stop_atr:g} ATR"
    return f"hold losers until a close below the {p.trend_dma} DMA"


def t1_rule_text(p: Params) -> str:
    return f"buy + {p.t1_fixed_pct:g}%" if p.t1_fixed_pct > 0 else f"buy + {p.t1_atr:g} ATR"


def t1_is_atr_target(p: Params) -> bool:
    """True when T1 equals one of the +1/+2/+3 ATR columns, so a separate T1 column would repeat it."""
    return p.t1_fixed_pct <= 0 and p.t1_atr in ATR_TARGETS


def rest_rule_text(p: Params) -> str:
    """How the rest is sold after T1."""
    if p.system == "breakout":
        trail = f"{p.trail_atr:g} ATR below the highest close since the buy"
        return f"a close below the higher of the buy price and {trail}" if p.trail_floor else f"a close more than {trail}"
    return "a close below the buy price, or Supertrend turning down"


def buy_rule_text(p: Params, sp: ScreenerParams) -> str:
    if p.system == "breakout":
        st = ", Supertrend up" if p.supertrend_filter else ""
        return f"Breakout system: uptrend, volume above {sp.vol_mult:g}x average, close above the nearest resistance{st}"
    return f"Screener system: your screener passed in the last {p.setup_window} days"


def signal_gaps(last: pd.Series, p: Params, sp: ScreenerParams) -> list:
    """The stock's own buy conditions that are not met on the last candle."""
    if p.system != "breakout":
        return [f"Screener not passed in last {p.setup_window} days"]
    gaps = []
    if not last["uptrend"]:
        gaps.append(f"Not in an uptrend (price above {sp.dma_fast} and {sp.dma_slow} DMA, {sp.dma_fast} DMA above {sp.dma_slow} DMA)")
    if not last["liquid"]:
        gaps.append("Price or turnover too low")
    if not last["vol_ok"]:
        gaps.append(f"Volume below {sp.vol_mult:g}x average")
    if not last["breakout"]:
        gaps.append("No close above resistance")
    if p.supertrend_filter and not last["st_bull"]:
        gaps.append("Supertrend is down")
    return gaps


# ---------------------------------------------------------------------------
# scan
# ---------------------------------------------------------------------------


def cmd_scan(args) -> None:
    p, sp = make_params(args)
    explicit = bool(args.symbols or args.file)
    symbols = resolve_symbols(args, default_universe=True)
    start = date.today() - timedelta(days=WARMUP_DAYS)
    prices = load_prices(symbols, start)
    if not prices:
        raise SystemExit("No price data downloaded.")
    market = load_market(p, start)
    last_day = max(df.index[-1] for df in prices.values())
    warn_if_live(last_day)

    rows = []
    for sym, df in prices.items():
        if len(df) < MIN_BARS:
            if explicit:
                print(f"{sym}: only {len(df)} days of history, need {MIN_BARS}.")
            continue
        d = build_signals(df, p, sp, market)
        last = d.iloc[-1]
        if not (last["setup"] or explicit):
            continue
        sup, res = nearest_levels(d)
        not_met = []
        if not last["setup"]:
            not_met += signal_gaps(last, p, sp)
        if not last["market_ok"]:
            not_met.append(f"Nifty 50 below its {p.market_dma} DMA")
        if p.min_score and last["score"] < p.min_score:
            not_met += [label for col, label in CONFIRMATIONS.items() if not last[col]]
        if last["buy"]:
            signal = "BUY"
        elif last["setup"] and not last["market_ok"]:
            signal = "WAIT"
        else:
            signal = "WATCH" if last["setup"] else "-"
        hits = d.index[d["signal"].to_numpy()]
        rows.append(
            {
                "Symbol": sym,
                "Signal": signal,
                "Hit": f"{hits[-1]:%d %b %y}" if len(hits) else "-",
                "Close": last["close"],
                "ATR": last["atr"],
                "ATR %": last["atr"] / last["close"] * 100,
                "Broke": d["broke"].at[hits[-1]] if len(hits) else np.nan,
                "Score": f"{int(last['score'])}/5",
                **{f"+{n} ATR": last["close"] + n * last["atr"] for n in ATR_TARGETS},
                "T1": t1_level(last["close"], last["atr"], p),
                "Exit below": last["close"] - p.stop_atr * last["atr"] if p.exit_mode == "stop" else last["trend_dma"],
                "Supertrend": last["st_line"],
                "Support": sup,
                "Resistance": res,
                "RSI": last["rsi"],
                "Vol x": last["volume"] / last["vol_avg"],
                "6m %": (last["close"] / d["close"].iloc[-127] - 1) * 100 if len(d) > 126 else np.nan,
                "_not_met": not_met,
            }
        )

    for r in rows:
        r["MCap Cr"] = market_cap_cr(r["Symbol"])
    if not explicit:
        rows = [r for r in rows if np.isnan(r["MCap Cr"]) or r["MCap Cr"] > sp.min_mcap_cr]
    # Strongest 6-month gain first: the pick order used in testing when there are more signals than money.
    rows.sort(key=lambda r: ({"BUY": 0, "WAIT": 1, "WATCH": 2}.get(r["Signal"], 3), -np.nan_to_num(r["6m %"], nan=-1e9)))

    print(f"Scanned {len(prices)} stocks, last candle {last_day:%d %b %Y}.")
    print(f"{buy_rule_text(p, sp)}. T1 = {t1_rule_text(p)}. Exit mode: {exit_rule_text(p)}.")
    if market is not None:
        state = "above" if bool(market.iloc[-1]) else "BELOW"
        print(f"Market filter: Nifty 50 is {state} its {p.market_dma} DMA.")
    if not rows:
        print("No stock has a signal right now.")
        return

    breakout = p.system == "breakout"
    show_score = p.min_score > 0 or not breakout
    cols = ["Symbol", "Signal", "Hit", "Close", "ATR", "ATR %"] + (["Broke"] if breakout else []) + (["Score"] if show_score else [])
    cols += [f"+{n} ATR" for n in ATR_TARGETS] + ([] if t1_is_atr_target(p) else ["T1"])
    cols += ["Exit below", "Supertrend", "Support", "Resistance", "RSI", "Vol x", "6m %", "MCap Cr"]
    if args.backtest_years:
        add_backtest_columns(rows, p, sp, args.backtest_years)
        cols += ["BT trades", "BT win%", "BT avg%", "BT PF"]
    print()
    print_table(rows, cols)

    for r in rows:
        if not np.isnan(r["MCap Cr"]) and r["MCap Cr"] <= sp.min_mcap_cr:
            r["_not_met"].append(f"Market cap below {sp.min_mcap_cr:,.0f} Cr")
    blocked = [r for r in rows if r["_not_met"]]
    if blocked:
        print("\nWhy not BUY:")
        for r in blocked:
            print(f"  {r['Symbol']:<12} {'; '.join(r['_not_met'])}")
    print(
        f"\nBUY: buy at the next open. Book {p.t1_book_pct:g}% at T1, then sell the rest on {rest_rule_text(p)}."
        " Before T1, exit on a close below 'Exit below'."
    )
    print("Rows are sorted by 6m % (gain over the last 6 months). If you cannot buy every BUY, take them from the top.")
    t1_note = f"T1 is the +{p.t1_atr:g} ATR column" if t1_is_atr_target(p) else f"T1 = close + {t1_rule_text(p)[6:]}"
    print("ATR = the stock's average daily move in rupees (14 days). ATR % = ATR as a % of the close.")
    print(f"+1 / +2 / +3 ATR = targets if you buy at the close: close + 1, 2 and 3 x ATR. {t1_note}.")
    if breakout:
        print("Broke = the resistance the stock closed above on the Hit day.")
    if show_score:
        print("Score = optional confirmations met (MACD, ADX, candle, not stretched, room). Information only unless min_score is set.")
    if args.out:
        pd.DataFrame([{k: v for k, v in r.items() if k != "_not_met"} | {"Not met": "; ".join(r["_not_met"])} for r in rows]).to_csv(args.out, index=False)
        print(f"Saved {args.out}")


def add_backtest_columns(rows: list, p: Params, sp: ScreenerParams, years: int) -> None:
    start = date.today() - timedelta(days=int(365.25 * years))
    prices = load_prices([r["Symbol"] for r in rows], start - timedelta(days=WARMUP_DAYS))
    market = load_market(p, start - timedelta(days=WARMUP_DAYS))
    for r in rows:
        df = prices.get(r["Symbol"])
        bt = backtest(build_signals(df, p, sp, market), p, start) if df is not None and len(df) > MIN_BARS else None
        st = bt["stats"] if bt else {"trades": 0}
        r["BT trades"] = st["trades"]
        r["BT win%"] = st.get("win_pct", np.nan)
        r["BT avg%"] = st.get("avg_pct", np.nan)
        r["BT PF"] = st.get("profit_factor", np.nan)


# ---------------------------------------------------------------------------
# holdings
# ---------------------------------------------------------------------------


def cmd_holdings(args) -> None:
    p, sp = make_params(args)
    h = pd.read_csv(args.file)
    h.columns = [c.strip().lower() for c in h.columns]
    missing_cols = {"symbol", "buy_price", "buy_date"} - set(h.columns)
    if missing_cols:
        raise SystemExit(f"{args.file} needs columns symbol,buy_price,buy_date[,qty]. Missing: {', '.join(sorted(missing_cols))}")
    h["symbol"] = h["symbol"].astype(str).str.strip().str.upper()
    h["buy_date"] = h["buy_date"].map(parse_date)
    start = (h["buy_date"].min() - timedelta(days=WARMUP_DAYS)).date()
    prices = load_prices(h["symbol"].tolist(), start)
    market = load_market(p, start)
    if prices:
        warn_if_live(max(df.index[-1] for df in prices.values()))
    print(f"T1 = {t1_rule_text(p)}. Before T1: {exit_rule_text(p)}. After T1: sell the rest on {rest_rule_text(p)}.\n")

    for _, row in h.iterrows():
        sym = row["symbol"]
        df = prices.get(sym)
        if df is None or len(df) < MIN_BARS:
            print(f"{sym}: not enough price data.\n")
            continue
        d = build_signals(df, p, sp, market)
        i = min(int(d.index.searchsorted(row["buy_date"])), len(d) - 1)
        if i < 1:
            print(f"{sym}: buy date is before the downloaded history.\n")
            continue
        qty = float(row["qty"]) if "qty" in h.columns and pd.notna(row.get("qty")) else 0.0
        pos = Position.open(i, float(row["buy_price"]), d["atr"].iloc[i - 1], qty or 1.0, p)
        first_exit, exit_now = holding_status(d, pos, p)
        print_holding(sym, row, qty, d, pos, first_exit, exit_now, p)


def atr_targets_text(d: pd.DataFrame, pos: Position, p: Params) -> str:
    """Buy + 1, 2 and 3 ATR (ATR from the day before the buy), each with the day it was reached or the distance left."""
    close = d["close"].iloc[-1]
    highs = d["high"].iloc[pos.entry_idx + 1 :]  # like T1, a target counts from the day after the buy
    parts = []
    for n in ATR_TARGETS:
        level = pos.entry_price + n * pos.entry_atr
        hit = highs.index[highs.to_numpy() >= level]
        status = f"reached {hit[0]:%d %b %Y}" if len(hit) else f"{(level / close - 1) * 100:+.1f}% from here"
        is_t1 = t1_is_atr_target(p) and n == p.t1_atr
        parts.append(f"+{n} ATR {fmt(level)} ({status}{', T1' if is_t1 else ''})")
    return f"Targets from your buy, ATR {fmt(pos.entry_atr)}: " + ", ".join(parts) + "."


def print_holding(sym, row, qty, d, pos, first_exit, exit_now, p) -> None:
    last = d.iloc[-1]
    buy = pos.entry_price
    pnl = (last["close"] / buy - 1) * 100
    days = (d.index[-1] - row["buy_date"]).days
    book_qty = f" ({math.floor(qty * p.t1_book_pct / 100)} shares)" if qty else ""
    qty_txt = f", {int(qty)} shares" if qty else ""
    print(f"{sym}: bought {fmt(buy)} on {row['buy_date']:%d %b %Y}{qty_txt}. Now {fmt(last['close'])} ({pnl:+.1f}%), {days} days.")

    lines = []
    if exit_now:
        action = f"SELL at the next open. Today's close triggered: {exit_now}."
        if pos.t1_done:
            lines.append(f"T1 was reached on {d.index[pos.t1_idx]:%d %b %Y}.")
    elif pos.t1_done:
        action = f"T1 reached on {d.index[pos.t1_idx]:%d %b %Y}. Book {p.t1_book_pct:g}%{book_qty} if not done, hold the rest."
        if p.system == "breakout":
            trail = trail_level(pos, last["atr"], p)
            level = sell_below_after_t1(pos, last["atr"], p)
            why = f"{p.trail_atr:g} ATR below the highest close, {fmt(pos.high_close)}"
            if p.trail_floor and level == buy:
                why = f"your buy price, since the trail ({fmt(trail)}, {why}) is still below it"
            lines.append(f"Sell the rest if a day closes below {fmt(level)} ({why}). This level rises with new highs.")
        else:
            trail = max(buy, last["st_line"])
            lines.append(f"Sell the rest if a day closes below {fmt(trail)} (higher of buy price and Supertrend).")
    else:
        action = "HOLD."
        how = f"buy + {p.t1_fixed_pct:g}%" if p.t1_fixed_pct > 0 else f"buy + {p.t1_atr:g} x ATR {fmt(pos.entry_atr)} from the day before the buy"
        lines.append(f"T1 {fmt(pos.t1)} ({(pos.t1 / last['close'] - 1) * 100:+.1f}% from here, {how}): book {p.t1_book_pct:g}%{book_qty} there.")
        if p.exit_mode == "stop":
            lines.append(f"Exit if a day closes below {fmt(pos.stop)} (stop-loss).")
        else:
            lines.append(f"Exit if a day closes below the {p.trend_dma} DMA, now {fmt(last['trend_dma'])}.")
    if first_exit and not exit_now:
        lines.append(
            f"Earlier exit signal on {d.index[first_exit[0]]:%d %b %Y} ({first_exit[1]}). "
            "Price has recovered since, so the rule no longer says sell."
        )

    sup, res_lvl = nearest_levels(d)
    trend = "up" if last["st_bull"] else "down"
    lines.append(atr_targets_text(d, pos, p))
    lines.append(f"ATR now {fmt(last['atr'])} ({last['atr'] / last['close'] * 100:.1f}% of price).")
    lines.append(f"Supertrend {trend} at {fmt(last['st_line'])}, RSI {last['rsi']:.0f}, ADX {last['adx']:.0f}. Support {fmt(sup)}, resistance {fmt(res_lvl)}.")
    if last["buy"]:
        lines.append("Fresh BUY signal today, so adding is allowed by the rules.")
    if last["rsi"] > 75:
        lines.append("RSI above 75: stretched, do not add here.")

    print(f"  Action: {action}")
    for line in lines:
        print(f"  {line}")
    print()


# ---------------------------------------------------------------------------
# backtest
# ---------------------------------------------------------------------------


def cmd_backtest(args) -> None:
    p, sp = make_params(args)
    symbols = resolve_symbols(args, default_universe=False)
    if not symbols:
        raise SystemExit("Give symbols, --file, or --universe nifty500.")
    start = date.today() - timedelta(days=int(365.25 * args.years))
    prices = load_prices(symbols, start - timedelta(days=WARMUP_DAYS))
    market = load_market(p, start - timedelta(days=WARMUP_DAYS))
    signals = {s: build_signals(df, p, sp, market) for s, df in prices.items() if len(df) > MIN_BARS}
    if not signals:
        raise SystemExit("No usable price data.")
    last_day = max(d.index[-1] for d in signals.values())
    modes = ["hold", "stop"] if args.mode == "both" else [args.mode]
    print(f"{buy_rule_text(p, sp)}.")
    print(f"T1 = {t1_rule_text(p)}, book {p.t1_book_pct:g}%. After T1, sell the rest on {rest_rule_text(p)}.")

    all_trades, overall = [], {}
    for mode in modes:
        pm = dataclasses.replace(p, exit_mode=mode)
        rows, mode_trades = [], []
        for s, d in signals.items():
            r = backtest(d, pm, start)
            if r is None:
                continue
            st = r["stats"]
            rows.append(
                {
                    "Symbol": s,
                    "Trades": st["trades"],
                    "Open": st["open_trades"],
                    "ATR now": d["atr"].iloc[-1],
                    "ATR %": d["atr"].iloc[-1] / d["close"].iloc[-1] * 100,
                    "T1 %": st.get("t1_pct", np.nan),
                    "Win %": st.get("win_pct", np.nan),
                    "Avg %": st.get("avg_pct", np.nan),
                    "PF": st.get("profit_factor", np.nan),
                    "Avg days": st.get("avg_days", np.nan),
                    "Strategy %": st["strategy_pct"],
                    "Buy&Hold %": st["buy_hold_pct"],
                    "Max DD %": st["max_dd_pct"],
                    "In market %": st["in_market_pct"],
                }
            )
            mode_trades += [{"symbol": s, "mode": mode, **t} for t in r["trades"]]
        print(f"\n=== {mode.upper()} mode ({exit_rule_text(pm)}), {start:%d %b %Y} to {last_day:%d %b %Y} ===")
        print_table(rows, list(rows[0].keys()) if rows else [])
        if len(signals) == 1 or args.trades:
            print_trades(mode_trades, pm)
        closed = [t for t in mode_trades if t["status"] == "closed"]
        overall[mode] = summarize(closed)
        overall[mode]["avg_strategy_pct"] = np.mean([r["Strategy %"] for r in rows]) if rows else np.nan
        overall[mode]["avg_buy_hold_pct"] = np.mean([r["Buy&Hold %"] for r in rows]) if rows else np.nan
        overall[mode]["avg_max_dd_pct"] = np.mean([r["Max DD %"] for r in rows]) if rows else np.nan
        all_trades += mode_trades

    print("\n=== All stocks together (closed trades) ===")
    labels = [
        ("trades", "Trades", 0),
        *[(f"reached_{n}atr_pct", f"Reached +{n} ATR before the sale %", 1) for n in ATR_TARGETS],
        ("t1_pct", "Reached T1 (profit booked) %", 1),
        ("win_pct", "Win %", 1),
        ("avg_pct", "Avg return per trade %", 2),
        ("avg_win_pct", "Avg win %", 2),
        ("avg_loss_pct", "Avg loss %", 2),
        ("profit_factor", "Profit factor", 2),
        ("avg_days", "Avg days held", 0),
        ("best_pct", "Best trade %", 1),
        ("worst_pct", "Worst trade %", 1),
        ("avg_strategy_pct", "Avg strategy return per stock %", 1),
        ("avg_buy_hold_pct", "Avg buy & hold per stock %", 1),
        ("avg_max_dd_pct", "Avg max drawdown per stock %", 1),
    ]
    width = max(len(l) for _, l, _ in labels)
    print(" " * width + "".join(f"{m.upper():>12}" for m in modes))
    for key, label, nd in labels:
        print(f"{label:<{width}}" + "".join(f"{fmt(overall[m].get(key, np.nan), nd):>12}" for m in modes))
    print(
        "\nMarket cap is not applied in backtests (no history), and the stock list is today's,"
        " so results lean optimistic. Costs: "
        f"{p.cost_pct:g}% per side."
    )
    if args.out:
        pd.DataFrame(all_trades).to_csv(args.out, index=False)
        print(f"Saved {len(all_trades)} trades to {args.out}")


def print_trades(trades: list, p: Params) -> None:
    if not trades:
        print("  No trades.")
        return
    cols = ["symbol", "entry_date", "entry_price", "atr", *[f"+{n} ATR" for n in ATR_TARGETS]]
    if not t1_is_atr_target(p):
        cols.append("t1_target")
    cols += ["max_gain_atr", "t1_date", "t1_price", "exit_signal_date", "exit_date", "exit_price", "exit_reason", "return_pct", "days"]
    print()
    print(pd.DataFrame(trades)[cols].to_string(index=False, na_rep="-"))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(sp_, modes):
        sp_.add_argument("--system", choices=list(SYSTEMS), help="breakout (default) or screener, the first version")
        sp_.add_argument("--mode", choices=modes, help="exit mode for losing trades before T1")
        sp_.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a rule, e.g. t1_atr=2")

    def add_symbols(sp_):
        sp_.add_argument("symbols", nargs="*", help="NSE symbols, e.g. TCS INFY (add .BO for BSE)")
        sp_.add_argument("--file", help="text file with one symbol per line, or a CSV with a Symbol column")
        sp_.add_argument("--universe", choices=["nifty500"], help="add all Nifty 500 stocks")

    s = sub.add_parser("scan", help="find BUY / WATCH stocks today")
    add_symbols(s)
    add_common(s, ["hold", "stop"])
    s.add_argument("--backtest-years", type=int, help="also backtest each result over this many years")
    s.add_argument("--out", help="save results to CSV")
    s.set_defaults(func=cmd_scan)

    h = sub.add_parser("holdings", help="plan for stocks you already own")
    h.add_argument("file", nargs="?", default=str(HERE / "holdings.csv"), help="CSV: symbol,buy_price,buy_date[,qty]")
    add_common(h, ["hold", "stop"])
    h.set_defaults(func=cmd_holdings)

    b = sub.add_parser("backtest", help="test the rules on past data")
    add_symbols(b)
    add_common(b, ["hold", "stop", "both"])
    b.set_defaults(mode="both")
    b.add_argument("--years", type=int, default=10)
    b.add_argument("--trades", action="store_true", help="print every trade")
    b.add_argument("--out", help="save all trades to CSV")
    b.set_defaults(func=cmd_backtest)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
