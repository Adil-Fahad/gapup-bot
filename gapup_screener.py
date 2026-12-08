"""
Gap-Up Pullback Swing Screener (NSE) - v2
-----------------------------------------
Rules:
1. Gap-up day: open >= prev close + GAP_PCT AND close >= prev close + CLOSE_PCT + Volume spike
2. Wait for pullback to 9 or 15 EMA within MAX_PULLBACK_DAYS (no buying on gap day).
3. Entry: Bounce off EMA or strong green candle closing > 9 EMA. Stop = swing low before entry.
4. Manage: Hold above 9 EMA. Close below 9 EMA -> arm stop under that candle's low; exit if broken.
"""
import os
import sys
import html
import datetime as dt
import pandas as pd
import yfinance as yf

# ---------------- CONFIG ----------------
GAP_PCT = 5.0             # min % gap up at open
CLOSE_PCT = 5.0           # min % close gain vs prev close
LOOKBACK_DAYS = 20        # max trading days since gap-up
MAX_PULLBACK_DAYS = 12    # setup goes stale if no EMA touch within 12 sessions
MIN_VOLUME_X = 1.5        # gap-day volume vs 20d avg volume
EMA_FAST, EMA_SLOW = 9, 15
TOUCH_TOL = 0.012         # 1.2% proximity tolerance to 9/15 EMA
MIN_PRICE = 50
MIN_AVG_TURNOVER = 2e7    # Rs 2 Cr 20d avg daily turnover
CAPITAL_PER_TRADE = 5000  # Rs capital allocation for position sizing preview
MAX_RISK_RS = 250         # Max Rs loss per trade

DEFAULT_SYMBOLS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "DIVISLAB", "WOCKPHARMA",
    "MARUTI", "SAMIL", "TATAMOTORS", "SBIN", "BAJFINANCE", "LT", "SUNPHARMA",
    "ADANIENT", "ZOMATO", "TRENT", "HAL", "BEL", "DIXON", "MTARTECH",
    "BHARATFORG", "DATAPATTNS", "RKFORGE", "KAYNES", "CDSL", "SUZLON"
]
# ----------------------------------------

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def load_symbols():
    if os.path.exists("symbols.txt"):
        with open("symbols.txt") as f:
            syms = [s.strip().upper().replace(".NS", "") for s in f if s.strip() and not s.startswith("#")]
            if syms:
                return list(dict.fromkeys(syms))
    return DEFAULT_SYMBOLS


def fmt_num(val, prefix="₹"):
    if val is None or pd.isna(val):
        return "—"
    return f"{prefix}{val:,.2f}"


def analyze(sym, df):
    if df is None or df.empty or len(df) < 40:
        return None

    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(0, axis=1)

    req_cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in req_cols):
        return None

    df = df[req_cols].dropna().copy()
    if len(df) < 40:
        return None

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
    cand = recent[
        (recent["gap"] >= GAP_PCT)
        & (recent["chg"] >= CLOSE_PCT)
        & (recent["Volume"] >= MIN_VOLUME_X * recent["vol20"])
    ]
    if cand.empty:
        return None

    gap_day = cand.index[-1]
    gi = df.index.get_loc(gap_day)
    after = df.iloc[gi + 1 :]
    days_since = len(after)
    gap_open = float(df.iloc[gi]["Open"])
    vol_mult = round(float(df.iloc[gi]["Volume"] / df.iloc[gi]["vol20"]), 1)

    badge_type = "watch"
    status = "WATCH · Gap Day (No Pullback Yet)"
    entry, stop, target_2r = None, None, None
    ema_dist = round((float(last["Close"]) / float(last["ema9"]) - 1) * 100, 1)

    if days_since >= 1:
        # Invalidation: full gap fill (close below gap-day open)
        if (after["Close"] < gap_open).any():
            return None

        # Check when price first pulled back near 9 or 15 EMA
        touched = after[
            (after["Low"] <= after["ema9"] * (1 + TOUCH_TOL))
            | (after["Low"] <= after["ema15"] * (1 + TOUCH_TOL))
        ]

        if not touched.empty:
            ti = df.index.get_loc(touched.index[0])
            days_to_touch = ti - gi
            if days_to_touch > MAX_PULLBACK_DAYS:
                return None  # Pullback took too long; momentum faded

            # Look for bounce/strong green candle starting from touch day
            trig = None
            for i in range(ti, len(df)):
                r = df.iloc[i]
                body = r["Close"] - r["Open"]
                rng = max(r["High"] - r["Low"], 1e-6)
                green = body > 0
                strong_green = green and (body / rng >= 0.50) and (r["Close"] > r["ema9"])
                ema_bounce = (
                    green
                    and (r["Low"] <= max(r["ema9"], r["ema15"]) * (1 + TOUCH_TOL))
                    and (r["Close"] > r["ema9"])
                )
                if strong_green or ema_bounce:
                    trig = df.index[i]
                    break

            if trig is not None:
                trig_i = df.index.get_loc(trig)
                # Swing low is strictly between gap day + 1 and the trigger candle
                swing_low = float(df.iloc[gi + 1 : trig_i + 1]["Low"].min())
                tr = df.loc[trig]
                entry = float(tr["High"])
                stop = swing_low
                fresh = trig_i == len(df) - 1

                if fresh:
                    badge_type = "entry"
                    status = "ENTRY TRIGGER TODAY"
                else:
                    badge_type = "active"
                    status = "ACTIVE TRADE · Above 9 EMA"

                # Rule 4: Check closes below 9 EMA AFTER trigger day
                post_entry = df.iloc[trig_i + 1 :]
                below_ema9 = post_entry[post_entry["Close"] < post_entry["ema9"]]
                if not below_ema9.empty:
                    first_break_idx = df.index.get_loc(below_ema9.index[0])
                    trail_stop = float(df.iloc[first_break_idx]["Low"])
                    stop = max(stop, trail_stop)

                    # Did a subsequent candle break below that candle's low?
                    after_break = df.iloc[first_break_idx + 1 :]
                    stopped_out = (
                        not after_break.empty and (after_break["Low"] < trail_stop).any()
                    ) or (float(last["Close"]) < trail_stop)

                    if stopped_out:
                        badge_type = "exit"
                        status = "EXIT HIT · Broke 9-EMA Low"
                    else:
                        badge_type = "warn"
                        status = f"TRAIL STOP ARMED · Exit < {fmt_num(trail_stop)}"
            else:
                # Touched EMA, waiting for green bounce candle
                swing_low = float(df.iloc[gi + 1 :]["Low"].min())
                stop = swing_low
                badge_type = "pullback"
                status = "AT EMA ZONE · Wait for Green Bounce"
        else:
            if days_since > MAX_PULLBACK_DAYS:
                return None
            badge_type = "wait"
            status = f"WAIT · {ema_dist:+.1f}% Above 9 EMA"

    risk_pct, qty = None, None
    if entry and stop and entry > stop:
        risk_per_share = entry - stop
        risk_pct = round((risk_per_share / entry) * 100, 2)
        target_2r = round(entry + 2 * risk_per_share, 2)
        # Position size capped by both CAPITAL_PER_TRADE and MAX_RISK_RS
        qty_by_cap = int(CAPITAL_PER_TRADE // entry)
        qty_by_risk = int(MAX_RISK_RS // risk_per_share)
        qty = max(1, min(qty_by_cap, qty_by_risk)) if entry <= CAPITAL_PER_TRADE else 0

    return {
        "Symbol": sym,
        "Badge": badge_type,
        "Status": status,
        "GapDate": gap_day.strftime("%d-%b"),
        "GapPct": round(float(df.iloc[gi]["gap"]), 1),
        "ClosePct": round(float(df.iloc[gi]["chg"]), 1),
        "VolX": vol_mult,
        "DaysSince": days_since,
        "LTP": round(float(last["Close"]), 2),
        "EMA9": round(float(last["ema9"]), 2),
        "EMA15": round(float(last["ema15"]), 2),
        "Entry": round(entry, 2) if entry else None,
        "Stop": round(stop, 2) if stop else None,
        "Target2R": target_2r,
        "RiskPct": risk_pct,
        "Qty": qty,
    }


def main():
    syms = load_symbols()
    tickers = [s + ".NS" for s in syms]
    end = dt.date.today() + dt.timedelta(days=1)
    start = end - dt.timedelta(days=180)
    print(f"Scanning {len(tickers)} NSE stocks...")

    data = yf.download(
        tickers,
        start=start,
        end=end,
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    rows = []
    for s, t in zip(syms, tickers):
        try:
            df = data[t] if len(tickers) > 1 else data
            r = analyze(s, df)
            if r:
                rows.append(r)
        except Exception as e:
            print(f"Skip {s}: {e}", file=sys.stderr)

    order = {"entry": 0, "pullback": 1, "active": 2, "warn": 3, "wait": 4, "watch": 5, "exit": 6}
    if rows:
        res = pd.DataFrame(rows)
        res["_o"] = res["Badge"].map(order).fillna(9)
        res = res.sort_values(["_o", "DaysSince"]).drop(columns="_o")
        print(res[["Symbol", "Status", "GapDate", "GapPct", "LTP", "EMA9", "Entry", "Stop", "RiskPct"]].to_string(index=False))
    else:
        res = pd.DataFrame()
        print("No qualifying setups found today.")

    write_html(res, len(syms))


def write_html(res, total_scanned):
    now_ist = dt.datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST")
    counts = res["Badge"].value_counts().to_dict() if not res.empty else {}
    actionable = counts.get("entry", 0) + counts.get("pullback", 0) + counts.get("active", 0)

    cards_html = []
    for _, r in res.iterrows():
        sym = html.escape(r["Symbol"])
        badge = r["Badge"]
        tv_url = f"https://www.tradingview.com/chart/?symbol=NSE%3A{sym}"

        if pd.notna(r["Entry"]) and pd.notna(r["Stop"]):
            trade_box = f"""
            <div class="trade-grid">
              <div><span class="lbl">ENTRY (&gt;HIGH)</span><b>{fmt_num(r['Entry'])}</b></div>
              <div><span class="lbl">STOP LOSS</span><b class="red">{fmt_num(r['Stop'])}</b></div>
              <div><span class="lbl">2R TARGET</span><b class="green">{fmt_num(r['Target2R'])}</b></div>
              <div><span class="lbl">RISK / QTY</span><b>{r['RiskPct']}% · {int(r['Qty'])} sh</b></div>
            </div>"""
        elif pd.notna(r["Stop"]):
            trade_box = f"""
            <div class="trade-note">
              Swing Low Stop Ready: <b>{fmt_num(r['Stop'])}</b> · Waiting for green bounce candle above 9 EMA
            </div>"""
        else:
            trade_box = """
            <div class="trade-note">
              No entry yet · Monitoring pullback toward 9 EMA / 15 EMA
            </div>"""

        cards_html.append(f"""
        <div class="card" data-badge="{badge}" data-sym="{sym}">
          <div class="card-top">
            <div>
              <a class="sym" href="{tv_url}" target="_blank" rel="noopener">{sym} ↗</a>
              <div class="sub">Gap <b>+{r['GapPct']}%</b> (Close +{r['ClosePct']}%) · {r['VolX']}x Vol · {r['GapDate']} ({r['DaysSince']}d ago)</div>
            </div>
            <span class="pill pill-{badge}">{html.escape(r['Status'])}</span>
          </div>
          <div class="metrics">
            <span>LTP <b>{fmt_num(r['LTP'])}</b></span>
            <span>9 EMA <b>{fmt_num(r['EMA9'])}</b></span>
            <span>15 EMA <b>{fmt_num(r['EMA15'])}</b></span>
          </div>
          {trade_box}
        </div>""")

    body_content = "\n".join(cards_html) if cards_html else '<div class="empty">No active gap-up setups matching filters today.</div>'

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NSE Gap-Up Momentum Screener</title>
<style>
  :root {{
    --bg: #0b0e14; --card: #151a23; --border: #252d3d; --text: #f1f5f9; --muted: #94a3b8;
    --green: #22c55e; --amber: #f59e0b; --blue: #38bdf8; --red: #ef4444; --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 14px; max-width: 760px; margin-inline: auto; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 12px; }}
  h1 {{ font-size: 19px; margin: 0 0 4px; }}
  .meta {{ font-size: 12px; color: var(--muted); }}
  .stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }}
  .stat {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; }}
  .stat span {{ font-size: 11px; color: var(--muted); display: block; }}
  .stat b {{ font-size: 16px; }}
  .controls {{ display: flex; flex-direction: column; gap: 8px; margin-bottom: 14px; }}
  input[type="search"] {{ width: 100%; background: var(--card); border: 1px solid var(--border); color: var(--text); padding: 9px 12px; border-radius: 8px; font-size: 14px; }}
  .tabs {{ display: flex; gap: 6px; overflow-x: auto; padding-bottom: 2px; }}
  .tab {{ background: var(--card); border: 1px solid var(--border); color: var(--muted); padding: 6px 11px; border-radius: 999px; font-size: 12px; cursor: pointer; white-space: nowrap; }}
  .tab.active {{ background: #1e293b; color: #fff; border-color: var(--blue); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px; margin-bottom: 10px; }}
  .card-top {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }}
  .sym {{ font-size: 16px; font-weight: 700; color: #fff; text-decoration: none; }}
  .sym:hover {{ color: var(--blue); }}
  .sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .pill {{ font-size: 11px; font-weight: 600; padding: 4px 8px; border-radius: 6px; text-align: right; white-space: nowrap; }}
  .pill-entry {{ background: rgba(34,197,94,.18); color: var(--green); border: 1px solid rgba(34,197,94,.4); }}
  .pill-pullback {{ background: rgba(245,158,11,.18); color: var(--amber); border: 1px solid rgba(245,158,11,.4); }}
  .pill-active {{ background: rgba(56,189,248,.16); color: var(--blue); border: 1px solid rgba(56,189,248,.35); }}
  .pill-warn {{ background: rgba(168,85,247,.18); color: var(--purple); border: 1px solid rgba(168,85,247,.4); }}
  .pill-wait, .pill-watch {{ background: rgba(148,163,184,.14); color: var(--muted); }}
  .pill-exit {{ background: rgba(239,68,68,.16); color: var(--red); border: 1px solid rgba(239,68,68,.35); }}
  .metrics {{ display: flex; gap: 14px; font-size: 12.5px; color: var(--muted); margin-top: 9px; padding-top: 8px; border-top: 1px solid var(--border); }}
  .metrics b {{ color: var(--text); }}
  .trade-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; background: #0f131a; border-radius: 8px; padding: 8px 10px; margin-top: 9px; font-size: 12.5px; }}
  @media (min-width: 520px) {{ .trade-grid {{ grid-template-columns: repeat(4, 1fr); }} }}
  .lbl {{ display: block; font-size: 10px; color: var(--muted); letter-spacing: .4px; }}
  .green {{ color: var(--green); }} .red {{ color: var(--red); }}
  .trade-note {{ font-size: 12px; color: var(--muted); background: #0f131a; border-radius: 8px; padding: 7px 10px; margin-top: 9px; }}
  .empty {{ text-align: center; color: var(--muted); padding: 30px 12px; background: var(--card); border-radius: 12px; }}
</style>
</head>
<body>
  <header>
    <div>
      <h1>NSE Gap-Up Pullback Screener</h1>
      <div class="meta">Updated {now_ist} · Scanned {total_scanned} stocks · Educational only</div>
    </div>
  </header>

  <div class="stats">
    <div class="stat"><span>Setups Found</span><b>{len(res)}</b></div>
    <div class="stat"><span>Actionable / Active</span><b class="green">{actionable}</b></div>
    <div class="stat"><span>Sizing Basis</span><b>₹{CAPITAL_PER_TRADE:,} / ₹{MAX_RISK_RS} risk</b></div>
  </div>

  <div class="controls">
    <input type="search" id="search" placeholder="Filter symbol (e.g. MTARTECH, BEL)..." oninput="filterCards()">
    <div class="tabs">
      <button class="tab active" onclick="setTab('all', this)">All ({len(res)})</button>
      <button class="tab" onclick="setTab('entry', this)">Entry Today ({counts.get('entry',0)})</button>
      <button class="tab" onclick="setTab('pullback', this)">At EMA ({counts.get('pullback',0)})</button>
      <button class="tab" onclick="setTab('active', this)">Active ({counts.get('active',0)})</button>
      <button class="tab" onclick="setTab('wait', this)">Wait / Watch ({counts.get('wait',0)+counts.get('watch',0)})</button>
      <button class="tab" onclick="setTab('exit', this)">Exits ({counts.get('exit',0) + counts.get('warn',0)})</button>
    </div>
  </div>

  <div id="list">{body_content}</div>

<script>
  let currentTab = 'all';
  function setTab(tab, btn) {{
    currentTab = tab;
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    filterCards();
  }}
  function filterCards() {{
    const q = document.getElementById('search').value.trim().toUpperCase();
    document.querySelectorAll('.card').forEach(c => {{
      const badge = c.dataset.badge;
      const sym = c.dataset.sym;
      const tabMatch = currentTab === 'all'
        || (currentTab === 'wait' && (badge === 'wait' || badge === 'watch'))
        || (currentTab === 'exit' && (badge === 'exit' || badge === 'warn'))
        || badge === currentTab;
      const symMatch = !q || sym.includes(q);
      c.style.display = (tabMatch && symMatch) ? 'block' : 'none';
    }});
  }}
</script>
</body>
</html>"""
    with open("gapup_report.html", "w", encoding="utf-8") as f:
        f.write(page)
    print("Saved gapup_report.html")


if __name__ == "__main__":
    main()
