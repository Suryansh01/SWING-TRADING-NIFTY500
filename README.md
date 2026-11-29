# Swing trading system (NSE, daily candles)

Buy rules and a full exit plan for swing and positional trades. The same rules run in Python (`swing.py`) and on TradingView (`swing_strategy.pine`).

There are two systems. The breakout system is the default. The screener system is the first version and is still available.

## Breakout system (default)

**Buy** at the next open when all of these are true at the close:
1. Uptrend: price above the 50 DMA and the 200 DMA, and 50 DMA above 200 DMA.
2. Price above 100, and 1 month average volume x price above 5 Cr.
3. Volume above 1.5x its 1 month average.
4. The day closes above the nearest resistance. Resistance is the lowest swing high above the previous day's close. If there is none, it is the 52 week high.
5. Nifty 50 closed above its 200 DMA.

Optional: buy only while Supertrend (10, 3) is up. It is off by default because it did not improve the yearly return in testing. Turn it on with `--set supertrend_filter=true`, or the "Only buy while Supertrend is up" input on TradingView.

`scan` also drops stocks with a market cap under 10,000 Cr.

**Sell**
- T1 = buy price + 3 ATR. Book 50% there.
- After T1, sell the rest when a day closes below the higher of these two:
  - your buy price
  - 3 ATR below the highest close since you bought. This trail moves up as the stock makes new highs.

  So once T1 is reached, the rest is never held below your buy price. Turn the buy price part off with `--set trail_floor=false`.
- Before T1, it depends on the mode:
  - `hold` (default): sell only when a day closes below the 200 DMA.
  - `stop`: sell when a day closes below buy price − 2 ATR.

All decisions use the daily close. Orders fill at the next open.

A swing high is a day whose high is the highest of 5 days on each side. It counts as resistance only from the day it is confirmed, 5 days later.

## Screener system (first version)

Run any command with `--system screener`.

- **Buy** when your screener passed today or in the last 2 days (see `screener.py`) and Nifty 50 closed above its 200 DMA.
- **Sell**: T1 and the rules before T1 are the same. After T1, sell the rest when a day closes below the buy price or Supertrend turns down.

## What the testing showed (Nifty 500, 10 years, 0.15% cost per side)

Breakout system with the default rules, hold mode:

| | T1 = 3 ATR (default) | T1 = 2 ATR | T1 = fixed 5% |
|---|---|---|---|
| Trades | 4,898 | 5,447 | 5,848 |
| Reached T1 (profit booked) | 64% | 72% | 76% |
| Average profit booked at T1 | +9.9% | +6.7% | +5.3% |
| Whole trade in profit when T1 was reached | 99.5% | 98% | 96% |
| Win rate | 64% | 71% | 73% |
| Average trade | +4.1% | +3.2% | +2.7% |
| Average loss | −11.0% | −11.1% | −10.4% |
| Profit factor | 2.03 | 2.00 | 1.97 |
| Average days held | 80 | 68 | 61 |
| Yearly return, strongest first | 23.2% | 23.0% | 17.6% |
| Yearly return, random pick | 18.5% | 17.7% | 14.5% |
| Worst fall | −19.7% | −27.7% | −29.5% |

The yearly return comes from a portfolio test with a fixed amount of money. A new stock is bought whenever free cash covers one position, which is 1/10 of the money. Money freed by booking at T1 is reused. "Strongest first" buys the stocks with the biggest 6 month gain first when there are more BUY signals than money. "Random pick" is the average of 5 runs that picked at random.

- 3 ATR and 2 ATR gave about the same yearly return. The gap is under 1 point, which is within noise.
- A fixed 5% target did worse in both pick orders. It books profit sooner and frees money faster, but each trade earns less in the same proportion. Profit per month of money in a trade was about 2% for all three targets, and about a quarter of the money sat unused in every version because there are not always enough BUY signals.
- Selling at the higher of the buy price and the trail, instead of the trail alone, stopped trades that reached T1 from ending in a loss. With a 5% target, such losses fell from 18% of those trades to 4%. The yearly return did not change in a reliable way.
- Of all trades, 82% reached +1 ATR before being sold, 72% reached +2 ATR and 64% reached +3 ATR.
- The screener system returned 17.0% a year (strongest first) and 14.3% (random pick) in the same test, with a worst fall of −28%.
- The sell rule mattered more than the buy rule. Trailing 3 ATR below the highest close kept much more of the big moves than the Supertrend exit.
- Putting T1 at the next resistance did not help, and buying bounces off support did worse.
- Buying only while Supertrend is up removes about 10% of the buys and lifts the win rate by 2 points. But the yearly return was lower with it (21.6% against 23.2%, random pick 17.6% against 18.5%) and the worst fall was bigger (−25.6% against −19.7%). With a fixed amount of money, more buy signals means less money sitting idle. The gap is within noise, but the filter never came out ahead, so it is off by default.
- MACD, ADX, candle shape, distance from the 20 EMA and room below the 52 week high did not improve entries. They are still in the code as optional checks (`min_score`, off by default).

These numbers lean optimistic. Today's Nifty 500 list is used for the past (stocks that fell out are missing), and market cap is not checked historically.

## Setup

```
cd swing_trading
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Commands

```
.venv/bin/python swing.py scan                          # Nifty 500, BUY list for today
.venv/bin/python swing.py scan --backtest-years 10      # same, with each stock's own backtest
.venv/bin/python swing.py scan TCS INFY                 # only these stocks, with what is missing for a BUY
.venv/bin/python swing.py holdings holdings.csv         # plan for stocks you own
.venv/bin/python swing.py backtest TCS --years 10       # every trade on one stock
.venv/bin/python swing.py backtest --file watchlist.example.txt --years 10 --out trades.csv
.venv/bin/python swing.py backtest --universe nifty500 --years 10
```

- `--system screener` runs the first version instead of the breakout system.
- `--mode hold` or `--mode stop` picks the exit mode before T1. Backtest runs both by default.
- `--set key=value` changes any rule without editing code. Examples: `--set t1_atr=2`, `--set t1_fixed_pct=5` (T1 at buy + 5% instead of ATR), `--set t1_book_pct=33`, `--set trail_atr=4`, `--set trail_floor=false` (after T1, use the trail alone), `--set supertrend_filter=true`, `--set breakout_window=3`. Names are in `Params` (strategy.py) and `ScreenerParams` (screener.py).
- Run after 3:30 PM IST. During market hours, today's candle is still forming.

`holdings.csv` columns: `symbol,buy_price,buy_date,qty` (qty optional, date as YYYY-MM-DD). See `holdings.example.csv`. After a split or bonus, enter the adjusted buy price.

Every column and term in the output is explained in the Terms table below.

## Terms

| Term | Where you see it | Meaning |
|---|---|---|
| DMA | Rules, scan, holdings | Daily moving average. The 50 DMA is the average close of the last 50 days. The 200 DMA is the average of the last 200 days. |
| Uptrend | Rules, scan | Price above the 50 DMA and the 200 DMA, and the 50 DMA above the 200 DMA. |
| ATR | Rules, scan, holdings, backtest | Average True Range over 14 days. It is how much the stock moves in a normal day, in rupees. Targets and trails are measured in ATR so they fit each stock. |
| ATR % | Scan, backtest | ATR as a % of the last close. 3% means the stock moves about 3% in a normal day. |
| T1 | Everywhere | Target 1. It is the buy price + 3 ATR, or a fixed % above the buy price if you set `t1_fixed_pct`. Half the shares are sold there. |
| Trail | Rules, holdings | 3 ATR below the highest close since the buy. It moves up when the stock makes a new high, and shifts a little when ATR changes. |
| Sell below (after T1) | Rules, holdings | The level for the other half after T1: the higher of your buy price and the trail. A close below it means sell the rest at the next open. |
| Highest close | Holdings | The highest daily closing price since you bought. |
| Supertrend | Rules, scan, holdings | A trend line built from ATR, with settings 10 and 3. Up means the price is above the line. Down means it is below. The number shown is the price of the line. |
| Swing high, swing low | Rules | A day whose high is the highest of 5 days on each side, or whose low is the lowest. |
| Resistance | Rules, scan, holdings | The nearest swing high above the last close. If there is none, the 52 week high. |
| Support | Scan, holdings | The nearest swing low below the last close. |
| Breakout | Rules | A day that closes above the nearest resistance. |
| 52 week high | Rules | The highest price of the last 252 trading days. |
| Turnover | Rules | 1 month average volume x price. It must be above 5 Cr so the stock is easy to buy and sell. |
| Cr | Scan | Crore. 1 Cr is 1,00,00,000 rupees. |
| Market filter | Rules, scan | Nifty 50 must close above its 200 DMA before any stock is bought. |
| Hold mode | Rules, backtest | Before T1, sell only when a day closes below the 200 DMA. |
| Stop mode | Rules, backtest | Before T1, sell when a day closes below buy price − 2 ATR. |
| RSI | Scan, holdings | Relative Strength Index over 14 days, from 0 to 100. Higher means the stock has been rising faster. Above 75 it is stretched, so do not add more. |
| ADX | Holdings | Trend strength from 0 to 100. Above 20 means a clear trend. |
| MACD | Score | A momentum indicator. It is used only in the optional Score. |
| Symbol | Scan, backtest | The NSE stock code. |
| Signal | Scan | What to do with the stock today: BUY, WAIT, WATCH or "-". |
| BUY | Scan | All rules were met at the last close. Buy at the next open. |
| WAIT | Scan | The stock gave a signal, but Nifty 50 is below its 200 DMA. |
| WATCH | Scan | The stock gave a signal, but it does not have the Score you asked for with `min_score`. |
| "-" | Scan | No signal. Shown only when you name the stocks yourself. |
| Why not BUY | Scan | The rules the stock does not meet. |
| Hit | Scan | The date of the stock's last signal. |
| Close | Scan | The last closing price. |
| ATR (in scan) | Scan | ATR on the last day. The +1, +2 and +3 ATR columns are built from it. |
| Broke | Scan | The resistance the stock closed above on the Hit day. |
| Score | Scan | How many of the 5 optional checks are met: MACD, ADX, candle shape, not stretched, room below the 52 week high. For information only, unless you set `min_score`. |
| +1 ATR, +2 ATR, +3 ATR (in scan) | Scan | Targets if you buy at the last close: close + 1, 2 and 3 x ATR. With the default rules, T1 is the +3 ATR column. Your real targets use your own buy price. |
| T1 (in scan) | Scan | Shown only when T1 is not one of the ATR columns, for example with `t1_fixed_pct`. The first target if you buy at the last close. |
| Exit below | Scan | Before T1, a close below this price means sell. In hold mode it is the 200 DMA. In stop mode it is 2 ATR below the close. |
| Vol x | Scan | The day's volume divided by its 1 month average. A buy needs more than 1.5. |
| 6m % | Scan | The gain over the last 6 months (126 trading days). Rows are sorted by it. If you cannot buy every BUY, take them from the top. |
| MCap Cr | Scan | Market cap today, in Cr. |
| BT trades, BT win%, BT avg%, BT PF | Scan with `--backtest-years` | That stock's own backtest: closed trades, win rate, average return per trade and profit factor. |
| Action | Holdings | What to do now: HOLD, book half at T1, or SELL at the next open. |
| ATR from the day before the buy | Holdings | The ATR your T1 was calculated from. It stays fixed for the whole trade. |
| Targets from your buy | Holdings | Your buy price + 1, 2 and 3 x that ATR. Each shows the date it was reached, or how far it is from today's price. The one marked T1 is where half is booked. |
| ATR now | Holdings, backtest | ATR on the last day. The trail after T1 uses this one, so it moves a little each day. |
| Earlier exit signal | Holdings | A sell rule was met on an earlier day, but the price has recovered and the rule no longer says sell. |
| Fresh BUY signal | Holdings | The stock gave a new buy signal today, so the rules allow adding more. |
| Trades | Backtest | The number of closed trades. |
| Open | Backtest | Trades not yet sold on the last day. |
| T1 %, Reached T1 (profit booked) % | Backtest | The share of closed trades that reached T1 and sold half there. |
| Reached +1 / +2 / +3 ATR before the sale % | Backtest | The share of closed trades whose price reached buy + 1, 2 or 3 x ATR at any point before the final sale. |
| Win % | Backtest | The share of closed trades that ended in profit. |
| Avg %, Avg return per trade % | Backtest | The average profit or loss per closed trade, after costs. |
| Avg win %, Avg loss % | Backtest | The average result of the winning trades, and of the losing trades. |
| PF, Profit factor | Backtest | The total of all winning trades divided by the total of all losing trades. Above 1 means the rules made money. |
| Avg days, Avg days held | Backtest | The average number of calendar days from the buy to the final sale. |
| Best trade %, Worst trade % | Backtest | The single best and the single worst trade. |
| Strategy % | Backtest | The total return from trading only this stock with the rules, with all the money in each trade. |
| Buy&Hold % | Backtest | The return from buying the stock on the first day and holding it to the last day. |
| Max DD % | Backtest | Maximum drawdown. The biggest fall of the strategy's money from a peak. |
| In market % | Backtest | The share of days with an open trade. |
| Avg strategy return per stock %, Avg buy & hold per stock %, Avg max drawdown per stock % | Backtest | The averages of Strategy %, Buy&Hold % and Max DD % across all the stocks tested. |
| Costs | Backtest | 0.15% of the trade value on every buy and every sell. |
| entry_date, entry_price | Trade list | The buy date and the buy price, which is that day's open. |
| atr | Trade list | ATR on the day before the buy. T1 is calculated from it. |
| +1 ATR, +2 ATR, +3 ATR (trade list) | Trade list | entry_price + 1, 2 and 3 x atr for that trade. |
| t1_target | Trade list | The T1 price for that trade. Shown only when T1 is not one of the ATR columns. Always in the CSV. |
| max_gain_atr | Trade list | The highest price the trade reached before the final sale, as ATRs above the buy price. 2.5 means it rose 2.5 x atr at its best. |
| t1_date, t1_price | Trade list | The date T1 was reached and the price half was sold at. "-" means T1 was never reached. |
| exit_signal_date | Trade list | The day whose close met a sell rule. |
| exit_date, exit_price | Trade list | The next day, when the rest was sold at the open, and that price. |
| exit_reason | Trade list | The sell rule that ended the trade. See the next 6 rows. |
| Closed 3 ATR below the highest close | Trade list | The trail after T1 in the breakout system. |
| Closed below buy price after T1 | Trade list | After T1, a day closed below the buy price. Used by both systems. |
| Closed below 200 DMA | Trade list | The hold mode exit before T1. |
| Stop-loss | Trade list | The stop mode exit before T1. |
| Supertrend turned down | Trade list | The other exit after T1 in the screener system. |
| still open | Trade list | The trade is not sold yet. Its return uses the last close. |
| return_pct | Trade list | The profit or loss on the whole trade after costs. Both halves are counted together. |
| days | Trade list | Calendar days from the buy to the final sale. |
| status, mode | Trades CSV | Whether the trade is open or closed, and whether it ran in hold or stop mode. |
| Average profit booked at T1 | Test results | The average gain on the half sold at T1. |
| Yearly return | Test results | The growth per year, compounded, of a fixed amount of money. Each position gets 1/10 of the money, and a new stock is bought whenever free cash covers one. |
| Strongest first, random pick | Test results | How the test chose when there were more BUY signals than money: biggest 6 month gain first, or at random (average of 5 runs). |
| Worst fall | Test results | The biggest drop of that money from a peak. |
| Profit per month of money | Test results | Profit divided by how long the money was in a trade. Each half counts only until it is sold. |
| Index above DMA, Volume x avg, Closed above resistance | TradingView table | The same as Market filter, Vol x and Breakout above. |
| RSI / ADX / ATR | TradingView table | RSI, ADX and ATR on the last day, with ATR % in brackets. |
| If bought now: +1 / +2 / +3 ATR, exit below | TradingView table | The same as the +1, +2, +3 ATR and Exit below columns in the scan, with T1. |
| My +1 / +2 / +3 ATR | TradingView table | The same as Targets from your buy in the holdings command. |
| My buy, Plan, Levels, Note | TradingView table | The plan for a stock you own, the same as the holdings command. |

## Price data

Prices come from Yahoo and are reused for 60 minutes. Yahoo's older prices sometimes miss a split, bonus or demerger, which looks like a one day crash on the chart. `swing.py` finds these jumps, fixes the older prices, and prints the stocks it fixed.

## TradingView

1. Pine Editor, paste `swing_strategy.pine`, Save, Add to chart. Use a daily chart.
2. The Strategy Tester tab shows the backtest. Set "Backtest from" in the inputs.
3. "System" in the inputs switches between Breakout and Screener.
4. For a stock you own, fill "My buy price" and "My buy date". The table shows the plan. Pink lines mark your +1 ATR, +2 ATR (thin) and T1 (thick) from the buy day. Each line stops on the day that level is hit, with a label on that candle.
5. Alerts: create an alert on the strategy and pick "alert() function calls only".

Trades should match `swing.py backtest SYMBOL --trades` for the same dates. Small differences come from the data source (Yahoo vs TradingView volume), whole-share rounding, and demergers, which TradingView shows as a price gap.
