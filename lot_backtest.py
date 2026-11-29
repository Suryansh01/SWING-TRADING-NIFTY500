#!/usr/bin/env python3
"""Fixed-lot backtest: every BUY signal buys a fresh lot of fixed rupees, even if the stock is
already held. Each lot sells 50% at buy + 2 ATR and the other 50% at buy + 3 ATR.

Buy signals are the breakout system's (strategy.build_signals), decided at the close and
bought at the next open. ATR is the 14-day ATR on the day before the buy. Targets are limit
orders live from the day after the buy and fill at max(open, target).

Exit for a lot that has not reached +2 ATR: a close below the 200 DMA, sold at the next open
(the package's hold mode).
Exit for the second half after +2 ATR (--after-first):
  breakeven (default): +3 ATR, or a close below the buy price, sold at the next open
  dma:                 +3 ATR, or a close below the 200 DMA, sold at the next open

  .venv/bin/python lot_backtest.py --years 10 --lot 20000 --out lot_trades.csv
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta

import numpy as np
import pandas as pd

from screener import ScreenerParams
from strategy import Params, build_signals
from swing import MIN_BARS, WARMUP_DAYS, load_market, load_prices, nifty500


def simulate_lots(sym, d, start_idx, lot, first_atr, second_atr, after_first, cost):
    o, h, c = (d[k].to_numpy(dtype=float) for k in ("open", "high", "close"))
    atr_v = d["atr"].to_numpy(dtype=float)
    dma = d["trend_dma"].to_numpy(dtype=float)
    buy = d["buy"].to_numpy(dtype=bool)
    idx = d.index
    n = len(d)

    lots, trades = [], []
    pending_buy = False
    locked = np.zeros(n)  # cost basis of shares still held
    mtm = np.zeros(n)  # market value of shares still held
    realized = np.zeros(n)  # cumulative realized profit
    real_total = 0.0

    def sell(L, i, px, q, reason):
        nonlocal real_total
        L["proceeds"] += q * px * (1 - cost)
        real_total += q * px * (1 - cost) - q * L["entry"] * (1 + cost)
        L["qty_left"] -= q
        L["legs"].append((i, px, q, reason))

    def close_lot(L, i, reason, is_open=False):
        basis = L["qty"] * L["entry"] * (1 + cost)
        proceeds = L["proceeds"] + (L["qty_left"] * c[-1] * (1 - cost) if is_open else 0.0)
        t1 = next((leg for leg in L["legs"] if leg[3] == "+2 ATR"), None)
        t2 = next((leg for leg in L["legs"] if leg[3] == "+3 ATR"), None)
        end = n - 1 if is_open else i
        trades.append(
            {
                "symbol": sym,
                "entry_date": idx[L["i"]].date(),
                "entry_price": round(L["entry"], 2),
                "atr": round(L["atr"], 2),
                "target_2atr": round(L["t1"], 2),
                "target_3atr": round(L["t2"], 2),
                "date_2atr": idx[t1[0]].date() if t1 else None,
                "date_3atr": idx[t2[0]].date() if t2 else None,
                "exit_date": None if is_open else idx[i].date(),
                "exit_price": round(c[-1] if is_open else L["legs"][-1][1], 2),
                "exit_reason": "still open" if is_open else reason,
                "invested": round(basis, 2),
                "profit": round(proceeds - basis, 2),
                "return_pct": round((proceeds / basis - 1) * 100, 2),
                "days": int((idx[end] - idx[L["i"]]).days),
                "status": "open" if is_open else "closed",
            }
        )

    for i in range(start_idx, n):
        # 1. Orders from yesterday's close fill at today's open.
        for L in lots:
            if L["pending_exit"]:
                sell(L, i, o[i], L["qty_left"], L["pending_exit"])
        for L in [L for L in lots if L["qty_left"] <= 1e-12]:
            close_lot(L, i, L["legs"][-1][3])
        lots = [L for L in lots if L["qty_left"] > 1e-12]
        if pending_buy:
            a = atr_v[i - 1]
            lots.append(
                {
                    "i": i, "entry": o[i], "atr": a, "qty": lot / o[i], "qty_left": lot / o[i],
                    "t1": o[i] + first_atr * a, "t2": o[i] + second_atr * a,
                    "t1_done": False, "proceeds": 0.0, "legs": [], "pending_exit": None,
                }
            )
        pending_buy = False

        # 2. Target limit orders, live from the day after the buy.
        for L in lots:
            if i <= L["i"]:
                continue
            if not L["t1_done"] and h[i] >= L["t1"]:
                sell(L, i, max(o[i], L["t1"]), L["qty"] / 2, "+2 ATR")
                L["t1_done"] = True
            if L["t1_done"] and L["qty_left"] > 1e-12 and h[i] >= L["t2"]:
                sell(L, i, max(o[i], L["t2"]), L["qty_left"], "+3 ATR")
        for L in [L for L in lots if L["qty_left"] <= 1e-12]:
            close_lot(L, i, "+3 ATR")
        lots = [L for L in lots if L["qty_left"] > 1e-12]

        # 3. Decide at the close.
        for L in lots:
            if not L["t1_done"]:
                L["pending_exit"] = "Closed below 200 DMA" if c[i] < dma[i] else None
            elif after_first == "breakeven":
                L["pending_exit"] = "Closed below buy price after +2 ATR" if c[i] < L["entry"] else None
            else:
                L["pending_exit"] = "Closed below 200 DMA after +2 ATR" if c[i] < dma[i] else None
        if buy[i] and i < n - 1:
            pending_buy = True

        locked[i] = sum(L["qty_left"] * L["entry"] * (1 + cost) for L in lots)
        mtm[i] = sum(L["qty_left"] * c[i] * (1 - cost) for L in lots)
        realized[i] = real_total

    for L in lots:
        close_lot(L, n - 1, "still open", is_open=True)
    daily = pd.DataFrame({"locked": locked, "mtm": mtm, "realized": realized}, index=idx).iloc[start_idx:]
    return trades, daily


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, default=10)
    ap.add_argument("--lot", type=float, default=20000.0, help="rupees per buy")
    ap.add_argument("--first-atr", type=float, default=2.0)
    ap.add_argument("--second-atr", type=float, default=3.0)
    ap.add_argument("--after-first", choices=["breakeven", "dma"], default="breakeven")
    ap.add_argument("--out", help="save every trade to CSV")
    args = ap.parse_args()

    p, sp = Params(), ScreenerParams()
    cost = p.cost_pct / 100
    start = date.today() - timedelta(days=int(365.25 * args.years))
    symbols = nifty500()
    prices = load_prices(symbols, start - timedelta(days=WARMUP_DAYS))
    market = load_market(p, start - timedelta(days=WARMUP_DAYS))

    all_trades, dailies = [], []
    for s, df in prices.items():
        if len(df) <= MIN_BARS:
            continue
        d = build_signals(df, p, sp, market)
        start_idx = int(d.index.searchsorted(pd.Timestamp(start)))
        if start_idx >= len(d) - 1:
            continue
        trades, daily = simulate_lots(s, d, start_idx, args.lot, args.first_atr, args.second_atr, args.after_first, cost)
        all_trades += trades
        dailies.append(daily)

    t = pd.DataFrame(all_trades)
    cal = sorted(set().union(*[x.index for x in dailies]))
    agg = sum(x.reindex(cal).ffill().fillna(0.0) for x in dailies)
    peak_capital = agg["locked"].max()
    pnl = agg["realized"] + agg["mtm"] - agg["locked"]  # realized + unrealized profit
    equity = peak_capital + pnl
    years = (cal[-1] - cal[0]).days / 365.25
    dd = (equity / equity.cummax() - 1).min() * 100

    closed = t[t.status == "closed"]
    wins, losses = closed[closed.profit > 0], closed[closed.profit <= 0]
    total_inv, total_profit = t.invested.sum(), t.profit.sum()
    after = "+3 ATR or a close below the buy price" if args.after_first == "breakeven" else "+3 ATR or a close below the 200 DMA"

    print(f"\nNifty 500 ({len(dailies)} stocks with data), {cal[0]:%d %b %Y} to {cal[-1]:%d %b %Y} ({years:.1f} years)")
    print(f"Rs {args.lot:,.0f} per BUY signal, a new lot on every signal. 50% sold at +{args.first_atr:g} ATR, "
          f"the rest at {after}.")
    print(f"Before +{args.first_atr:g} ATR: sell on a close below the 200 DMA. Costs {p.cost_pct:g}% per side.\n")

    rows = [
        ("Lots bought", f"{len(t):,}"),
        ("  closed / still open", f"{len(closed):,} / {(t.status == 'open').sum():,}"),
        ("Reached +2 ATR (half sold)", f"{t.date_2atr.notna().mean() * 100:.1f}%"),
        ("Reached +3 ATR (fully sold at targets)", f"{t.date_3atr.notna().mean() * 100:.1f}%"),
        ("Win rate (closed)", f"{len(wins) / len(closed) * 100:.1f}%"),
        ("Avg win / avg loss (closed)", f"{wins.return_pct.mean():+.2f}% / {losses.return_pct.mean():+.2f}%"),
        ("Profit factor (closed)", f"{wins.profit.sum() / -losses.profit.sum():.2f}"),
        ("Avg days held (closed)", f"{closed.days.mean():.0f}"),
        ("Total money put into lots", f"Rs {total_inv:,.0f}"),
        ("Total profit (closed + open at last close)", f"Rs {total_profit:,.0f}"),
        ("Profit % on money put in (= avg per lot)", f"{total_profit / total_inv * 100:+.2f}%"),
        ("Peak money tied up at once", f"Rs {peak_capital:,.0f}  ({agg['locked'].idxmax():%d %b %Y})"),
        ("Average money tied up", f"Rs {agg['locked'].mean():,.0f}"),
        ("Total profit / peak money", f"{total_profit / peak_capital * 100:+.1f}%"),
        ("Yearly return on peak money (no reinvest)", f"{((1 + pnl.iloc[-1] / peak_capital) ** (1 / years) - 1) * 100:.1f}%"),
        ("Worst fall of (peak money + profit)", f"{dd:.1f}%"),
    ]
    w = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"{k:<{w}}  {v}")

    print("\nExit reasons (closed lots):")
    for reason, g in closed.groupby("exit_reason"):
        print(f"  {reason:<40} {len(g):>6,}  avg {g.return_pct.mean():+6.2f}%")

    print("\nBy calendar year (profit includes open lots marked at each year's last close):")
    yr_end = pnl.groupby(pd.Index(cal).year).last()
    yr_pnl = yr_end.diff().fillna(yr_end.iloc[0])
    buys = t.groupby(pd.to_datetime(t.entry_date).dt.year).size()
    print(f"  {'Year':<6}{'Lots':>7}{'Profit Rs':>15}{'% of peak money':>18}")
    for y, v in yr_pnl.items():
        print(f"  {y:<6}{buys.get(y, 0):>7,}{v:>15,.0f}{v / peak_capital * 100:>17.1f}%")

    print("\nToday's Nifty 500 list is used for the past, so stocks that dropped out are missing. Results lean optimistic.")
    if args.out:
        t.to_csv(args.out, index=False)
        print(f"Saved {len(t):,} lots to {args.out}")


if __name__ == "__main__":
    main()
