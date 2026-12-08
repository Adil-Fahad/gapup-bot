"""
Gap-Up Pullback Swing Screener (NSE)
------------------------------------
Rules (from the reel):
 1. Gap-up day: open > prev close by >= GAP_PCT AND close >= prev close by >= CLOSE_PCT
 2. Don't buy that day. Wait for pullback to the 9 / 15 EMA.
 3. Entry: bounce off EMA or strong green candle. Stop = swing low.
 4. Manage: hold while above 9 EMA. Close below 9 EMA -> stop under that candle's low.

Setup:   pip install yfinance pandas
Run:     python gapup_screener.py
Output:  gapup_report.html (open on phone) + console table
Edit SYMBOLS below or put one symbol per line in symbols.txt (without .NS).
"""
import os, sys, datetime as dt
import pandas as pd
import yfinance as yf

# ---------------- CONFIG ----------------
GAP_PCT = 5.0          # open vs prev close
CLOSE_PCT = 5.0        # close vs prev close
LOOKBACK_DAYS = 25     # how far back a gap-up day may be
MIN_VOLUME_X = 1.5     # gap-day volume vs 20d avg volume
EMA_FAST, EMA_SLOW = 9, 15
TOUCH_TOL = 0.01       # 1% tolerance when "touching" EMA
MIN_PRICE = 50
MIN_AVG_TURNOVER = 2e7 # Rs, 20d avg (price*volume) liquidity filter

DEFAULT_SYMBOLS = [
    "RELIANCE","TCS","INFY","HDFCBANK","ICICIBANK","DIVISLAB","WOCKPHARMA",
    "MARUTI","SAMIL","TATAMOTORS","SBIN","BAJFINANCE","LT","SUNPHARMA",
    "ADANIENT","ZOMATO","TRENT","HAL","BEL","DIXON",
]  # replace with Nifty 500 list in symbols.txt for real scans
# ----------------------------------------


def load_symbols():
    if os.path.exists("symbols.txt"):
        with open("symbols.txt") as f:
            return [s.strip().upper() for s in f if s.strip()]
    return DEFAULT_SYMBOLS


def analyze(sym, df):
    if df is None or len(df) < 60:
        return None
    df = df.dropna().copy()
    df["ema9"] = df["Close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema15"] = df["Close"].ewm(span=EMA_SLOW, adjust=False).mean()
    df["vol20"] = df["Volume"].rolling(20).mean().shift(1)
    df["prev_close"] = df["Close"].shift(1)
    df["gap"] = (df["Open"] / df["prev_close"] - 1) * 100
    df["chg"] = (df["Close"] / df["prev_close"] - 1) * 100

    last = df.iloc[-1]
    if last["Close"] < MIN_PRICE:
        return None
    if (df["Close"] * df["Volume"]).tail(20).mean() < MIN_AVG_TURNOVER:
        return None

    recent = df.iloc[-LOOKBACK_DAYS:]
    cand = recent[(recent["gap"] >= GAP_PCT) & (recent["chg"] >= CLOSE_PCT)
                  & (recent["Volume"] >= MIN_VOLUME_X * recent["vol20"])]
    if cand.empty:
        return None

    gap_day = cand.index[-1]               # most recent qualifying gap
    gi = df.index.get_loc(gap_day)
    after = df.iloc[gi + 1:]
    days_since = len(after)
    gap_high = df.iloc[gi]["High"]
    gap_close = df.iloc[gi]["Close"]

    status, entry, stop = "WATCH (gap day / no pullback yet)", None, None

    if days_since >= 1:
        # candidate pullback: any day since gap that touched 9 or 15 EMA
        touched = after[(after["Low"] <= after["ema9"] * (1 + TOUCH_TOL)) |
                        (after["Low"] <= after["ema15"] * (1 + TOUCH_TOL))]
        # invalidation: closed below gap-day open (gap filled) -> setup dead
        gap_open = df.iloc[gi]["Open"]
        if (after["Close"] < gap_open).any():
            return None
        if not touched.empty:
            ti = df.index.get_loc(touched.index[0])
            pull = df.iloc[ti:]
            swing_low = pull["Low"].min()
            # trigger: green candle closing above EMA9 and above prior high, or EMA bounce
            trig = None
            for i in range(ti, len(df)):
                r, p = df.iloc[i], df.iloc[i - 1]
                green = r["Close"] > r["Open"]
                strong = green and (r["Close"] - r["Open"]) >= 0.5 * (r["High"] - r["Low"])
                bounce = r["Low"] <= r["ema9"] * (1 + TOUCH_TOL) and r["Close"] > r["ema9"]
                if (strong and r["Close"] > r["ema9"]) or (bounce and green):
                    trig = df.index[i]
                    break
            if trig is not None:
                tr = df.loc[trig]
                entry = float(tr["High"])
                stop = float(swing_low)
                fresh = df.index.get_loc(trig) == len(df) - 1
                status = "ENTRY TRIGGER TODAY" if fresh else "TRIGGERED (check if still above 9 EMA)"
                # rule 4: exit check
                post = df.loc[trig:]
                below = post[post["Close"] < post["ema9"]]
                if not below.empty:
                    status = "EXIT RULE HIT (closed below 9 EMA)"
                    stop = float(below.iloc[-1]["Low"])
            else:
                status = "PULLBACK TO EMA (wait for bounce/green candle)"
                stop = float(swing_low)
        else:
            status = "WAIT (no EMA touch yet)"

    risk = None
    if entry and stop and entry > stop:
        risk = round((entry - stop) / entry * 100, 2)

    return {
        "Symbol": sym,
        "Status": status,
        "GapDate": gap_day.strftime("%d-%b"),
        "Gap%": round(float(df.iloc[gi]["gap"]), 1),
        "GapDay%": round(float(df.iloc[gi]["chg"]), 1),
        "DaysSince": days_since,
        "LTP": round(float(last["Close"]), 2),
        "EMA9": round(float(last["ema9"]), 2),
        "EMA15": round(float(last["ema15"]), 2),
        "Entry": round(entry, 2) if entry else None,
        "Stop": round(stop, 2) if stop else None,
        "Risk%": risk,
    }


def main():
    syms = load_symbols()
    tickers = [s + ".NS" for s in syms]
    end = dt.date.today() + dt.timedelta(days=1)
    start = end - dt.timedelta(days=220)
    print(f"Downloading {len(tickers)} symbols...")
    data = yf.download(tickers, start=start, end=end, group_by="ticker",
                       auto_adjust=True, progress=False, threads=True)
    rows = []
    for s, t in zip(syms, tickers):
        try:
            df = data[t] if len(tickers) > 1 else data
            r = analyze(s, df)
            if r:
                rows.append(r)
        except Exception as e:
            print("skip", s, e, file=sys.stderr)

    if not rows:
        print("No setups found.")
        res = pd.DataFrame()
    else:
        order = {"ENTRY TRIGGER": 0, "PULLBACK": 1, "TRIGGERED": 2, "WAIT": 3, "WATCH": 4, "EXIT": 5}
        res = pd.DataFrame(rows)
        res["_o"] = res["Status"].apply(lambda s: next((v for k, v in order.items() if s.startswith(k)), 9))
        res = res.sort_values(["_o", "DaysSince"]).drop(columns="_o")
        print(res.to_string(index=False))

    write_html(res)


def write_html(res):
    cards = ""
    for _, r in res.iterrows():
        cards += f"""
<div class=c><div class=h><b>{r.Symbol}</b><span>{r.Status}</span></div>
<div class=g>Gap {r['Gap%']}% on {r.GapDate} (closed +{r['GapDay%']}%) · {r.DaysSince}d ago</div>
<div class=g>LTP {r.LTP} · EMA9 {r.EMA9} · EMA15 {r.EMA15}</div>
<div class=g>Entry {r.Entry} · Stop {r.Stop} · Risk {r['Risk%']}%</div></div>"""
    if res.empty:
        cards = "<p>No setups today.</p>"
    html = f"""<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>Gap-Up Screener</title><style>
body{{font-family:system-ui;background:#0f1115;color:#e8e8e8;margin:0;padding:12px}}
h2{{margin:4px 0 12px}}.c{{background:#1a1d24;border-radius:10px;padding:10px;margin-bottom:10px}}
.h{{display:flex;justify-content:space-between;gap:8px}}.h span{{font-size:12px;color:#7ee787;text-align:right}}
.g{{font-size:13px;color:#aab;margin-top:4px}}</style>
<h2>Gap-Up Pullback Screener</h2><small>{dt.datetime.now():%d %b %Y %H:%M} · not advice, verify on chart</small>{cards}"""
    with open("gapup_report.html", "w") as f:
        f.write(html)
    print("Saved gapup_report.html")


if __name__ == "__main__":
    main()
