"""
NSE Gap-Up & EMA Momentum Terminal (v3)
---------------------------------------
Generates a rich interactive static web app for GitHub Pages with:
1. "Scan Market Now" button (triggers GitHub Actions workflow_dispatch)
2. "Check Any Stock" instant checker + TradingView/Screener links
3. Multiple strategy presets, capital/risk calculator, and rule-by-rule audit
"""
import os
import sys
import json
import html
import datetime as dt
import pandas as pd
import yfinance as yf

# ---------------- CONFIG ----------------
GITHUB_OWNER = "Adil-Fahad"
GITHUB_REPO = "gapup-bot"
WORKFLOW_FILE = "scan.yml"  # must match your .github/workflows/<filename>.yml

GAP_PCT = 5.0
CLOSE_PCT = 5.0
LOOKBACK_DAYS = 20
MAX_PULLBACK_DAYS = 12
MIN_VOLUME_X = 1.5
EMA_FAST, EMA_SLOW = 9, 15
TOUCH_TOL = 0.012
MIN_PRICE = 50
MIN_AVG_TURNOVER = 2e7
DEFAULT_CAPITAL = 5000
DEFAULT_RISK_RS = 250

DEFAULT_SYMBOLS = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "DIVISLAB", "WOCKPHARMA",
    "MARUTI", "SAMIL", "TATAMOTORS", "SBIN", "BAJFINANCE", "LT", "SUNPHARMA",
    "ADANIENT", "ZOMATO", "TRENT", "HAL", "BEL", "DIXON", "MTARTECH",
    "BHARATFORG", "DATAPATTNS", "RKFORGE", "KAYNES", "CDSL", "SUZLON", "RVNL",
    "IRFC", "MAZDOCK", "COCHINSHIP", "PERSISTENT", "KPITTECH", "POLYCAB"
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


def analyze(sym, df):
    if df is None or df.empty or len(df) < 40:
        return None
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
    status = "WATCH · Day 0 Gap-Up (Wait for Pullback)"
    entry, stop = None, None
    ema_dist = round((float(last["Close"]) / float(last["ema9"]) - 1) * 100, 1)

    # Checklist booleans for interactive rule breakdown
    r1_gap = True
    r2_pullback = False
    r3_bounce = False
    r4_above9 = float(last["Close"]) >= float(last["ema9"])

    if days_since >= 1:
        if (after["Close"] < gap_open).any():
            return None  # Gap filled -> invalidated

        touched = after[
            (after["Low"] <= after["ema9"] * (1 + TOUCH_TOL))
            | (after["Low"] <= after["ema15"] * (1 + TOUCH_TOL))
        ]

        if not touched.empty:
            ti = df.index.get_loc(touched.index[0])
            if (ti - gi) > MAX_PULLBACK_DAYS:
                return None

            r2_pullback = True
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
                r3_bounce = True
                trig_i = df.index.get_loc(trig)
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
                    status = "ACTIVE TRADE · Riding 9 EMA"

                post_entry = df.iloc[trig_i + 1 :]
                below_ema9 = post_entry[post_entry["Close"] < post_entry["ema9"]]
                if not below_ema9.empty:
                    first_break_idx = df.index.get_loc(below_ema9.index[0])
                    trail_stop = float(df.iloc[first_break_idx]["Low"])
                    stop = max(stop, trail_stop)

                    after_break = df.iloc[first_break_idx + 1 :]
                    stopped_out = (
                        not after_break.empty and (after_break["Low"] < trail_stop).any()
                    ) or (float(last["Close"]) < trail_stop)

                    if stopped_out:
                        badge_type = "exit"
                        status = "EXIT HIT · Broke 9-EMA Low"
                    else:
                        badge_type = "warn"
                        status = f"TRAIL ARMED · Exit < ₹{trail_stop:,.2f}"
            else:
                stop = float(df.iloc[gi + 1 :]["Low"].min())
                badge_type = "pullback"
                status = "AT EMA ZONE · Wait for Green Bounce"
        else:
            if days_since > MAX_PULLBACK_DAYS:
                return None
            badge_type = "wait"
            status = f"WAIT · {ema_dist:+.1f}% Above 9 EMA"

    # Last 10 closes for mini sparkline
    spark = [round(float(x), 2) for x in df["Close"].tail(12).tolist()]

    return {
        "symbol": sym,
        "badge": badge_type,
        "status": status,
        "gapDate": gap_day.strftime("%d-%b"),
        "gapPct": round(float(df.iloc[gi]["gap"]), 1),
        "closePct": round(float(df.iloc[gi]["chg"]), 1),
        "volX": vol_mult,
        "daysSince": int(days_since),
        "ltp": round(float(last["Close"]), 2),
        "ema9": round(float(last["ema9"]), 2),
        "ema15": round(float(last["ema15"]), 2),
        "emaDist": ema_dist,
        "entry": round(entry, 2) if entry else None,
        "stop": round(stop, 2) if stop else None,
        "rules": [r1_gap, r2_pullback, r3_bounce, r4_above9],
        "spark": spark,
    }


def main():
    syms = load_symbols()
    tickers = [s + ".NS" for s in syms]
    end = dt.date.today() + dt.timedelta(days=1)
    start = end - dt.timedelta(days=180)
    print(f"Downloading {len(tickers)} NSE symbols...")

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
    rows.sort(key=lambda x: (order.get(x["badge"], 9), x["daysSince"]))

    write_html(rows, len(syms))


def write_html(rows, total_scanned):
    now_ist = dt.datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST")
    payload_json = json.dumps(rows)

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NSE Momentum Pulse · Gap-Up Terminal</title>
<style>
  :root {{
    --bg: #090d16; --panel: #111827; --card: #161f32; --border: #26324b;
    --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8;
    --green: #22c55e; --amber: #f59e0b; --red: #ef4444; --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 14px; max-width: 960px; margin-inline: auto; }}
  
  /* Top Bar */
  .topbar {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; margin-bottom: 14px; }}
  .brand h1 {{ font-size: 19px; margin: 0; display: flex; align-items: center; gap: 8px; }}
  .live-dot {{ width: 9px; height: 9px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }}
  .meta {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  .actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .btn {{ background: #1e293b; border: 1px solid var(--border); color: var(--text); padding: 8px 13px; border-radius: 9px; font-size: 13px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; transition: .15s; }}
  .btn:hover {{ border-color: var(--accent); }}
  .btn-primary {{ background: linear-gradient(135deg, #0284c7, #2563eb); border: none; color: #fff; }}
  .btn-primary:hover {{ opacity: .92; }}

  /* Check Any Stock Bar */
  .checker {{ display: grid; grid-template-columns: 1fr auto auto; gap: 8px; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 10px; margin-bottom: 14px; }}
  .checker input {{ background: var(--bg); border: 1px solid var(--border); color: var(--text); padding: 9px 12px; border-radius: 8px; font-size: 14px; text-transform: uppercase; }}
  @media (max-width: 540px) {{ .checker {{ grid-template-columns: 1fr 1fr; }} .checker input {{ grid-column: 1 / -1; }} }}

  /* Strategy Presets & Sizing Bar */
  .toolbar {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 14px; }}
  .presets {{ display: flex; gap: 6px; overflow-x: auto; padding-bottom: 2px; }}
  .chip {{ background: var(--panel); border: 1px solid var(--border); color: var(--muted); padding: 7px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 500; cursor: pointer; white-space: nowrap; }}
  .chip.active {{ background: rgba(56,189,248,.16); color: var(--accent); border-color: var(--accent); }}
  .sizing {{ display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); background: var(--panel); border: 1px solid var(--border); padding: 5px 10px; border-radius: 9px; }}
  .sizing input {{ width: 68px; background: var(--bg); border: 1px solid var(--border); color: var(--text); padding: 4px 6px; border-radius: 6px; font-size: 12px; }}

  /* KPI Strip */
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 14px; }}
  @media (max-width: 560px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }}
  .kpi span {{ font-size: 11px; color: var(--muted); display: block; }}
  .kpi b {{ font-size: 18px; margin-top: 2px; display: block; }}

  /* Cards Grid */
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 12px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 13px; padding: 13px; display: flex; flex-direction: column; justify-content: space-between; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }}
  .sym-link {{ font-size: 17px; font-weight: 700; color: #fff; text-decoration: none; }}
  .sym-link:hover {{ color: var(--accent); }}
  .gap-meta {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  
  .badge {{ font-size: 11px; font-weight: 700; padding: 4px 8px; border-radius: 6px; white-space: nowrap; }}
  .b-entry {{ background: rgba(34,197,94,.18); color: var(--green); border: 1px solid rgba(34,197,94,.4); }}
  .b-pullback {{ background: rgba(245,158,11,.18); color: var(--amber); border: 1px solid rgba(245,158,11,.4); }}
  .b-active {{ background: rgba(56,189,248,.16); color: var(--accent); border: 1px solid rgba(56,189,248,.35); }}
  .b-warn {{ background: rgba(168,85,247,.18); color: var(--purple); border: 1px solid rgba(168,85,247,.4); }}
  .b-wait, .b-watch {{ background: rgba(148,163,184,.14); color: var(--muted); }}
  .b-exit {{ background: rgba(239,68,68,.16); color: var(--red); border: 1px solid rgba(239,68,68,.35); }}

  /* 4-Rule Stepper */
  .rules {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin: 10px 0; }}
  .r-step {{ font-size: 10.5px; text-align: center; padding: 4px 2px; border-radius: 5px; background: #0d131f; color: var(--muted); border: 1px solid #1e293b; }}
  .r-step.ok {{ background: rgba(34,197,94,.12); color: #86efac; border-color: rgba(34,197,94,.3); }}

  /* Price & EMA Row */
  .ema-row {{ display: flex; justify-content: space-between; font-size: 12.5px; color: var(--muted); padding: 8px 0; border-top: 1px solid var(--border); border-bottom: 1px solid var(--border); }}
  .ema-row b {{ color: var(--text); }}

  /* Trade Box */
  .trade-box {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; background: #0c111c; border-radius: 8px; padding: 8px; margin-top: 9px; font-size: 12px; }}
  .trade-box span {{ display: block; font-size: 10px; color: var(--muted); }}
  .wait-box {{ background: #0c111c; border-radius: 8px; padding: 8px 10px; margin-top: 9px; font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }}
  .card-links {{ display: flex; gap: 8px; margin-top: 10px; }}
  .mini-btn {{ flex: 1; text-align: center; font-size: 11.5px; padding: 6px; border-radius: 7px; background: #1e293b; color: #cbd5e1; text-decoration: none; border: 1px solid var(--border); }}
  .mini-btn:hover {{ border-color: var(--accent); color: #fff; }}

  /* Modal & Toast */
  dialog {{ background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 14px; padding: 18px; max-width: 420px; width: 92%; }}
  dialog::backdrop {{ background: rgba(0,0,0,.7); }}
  dialog input {{ width: 100%; background: var(--bg); border: 1px solid var(--border); color: var(--text); padding: 9px; border-radius: 8px; margin: 8px 0 12px; }}
  #toast {{ position: fixed; bottom: 16px; right: 16px; background: #1e293b; border: 1px solid var(--accent); color: #fff; padding: 10px 14px; border-radius: 10px; font-size: 13px; display: none; z-index: 99; }}
</style>
</head>
<body>

  <div class="topbar">
    <div class="brand">
      <h1><span class="live-dot"></span> NSE Gap-Up Momentum Terminal</h1>
      <div class="meta">Last Scan: <b>{now_ist}</b> · Universe: {total_scanned} NSE Stocks</div>
    </div>
    <div class="actions">
      <button class="btn btn-primary" onclick="triggerMarketScan()">⚡ Scan Market Now</button>
      <button class="btn" onclick="document.getElementById('cfgModal').showModal()">⚙ Token</button>
    </div>
  </div>

  <div class="checker">
    <input type="text" id="stockInput" placeholder="Check any NSE stock (e.g. MTARTECH, HAL, RVNL)..." onkeyup="if(event.key==='Enter') checkStock()">
    <button class="btn btn-primary" onclick="checkStock()">🔍 Check Stock</button>
    <button class="btn" onclick="openExternalChart()">📈 TradingView</button>
  </div>

  <div class="kpis" id="kpiStrip"></div>

  <div class="toolbar">
    <div class="presets" id="presetBar">
      <button class="chip active" data-mode="all" onclick="setMode('all', this)">All Setups</button>
      <button class="chip" data-mode="actionable" onclick="setMode('actionable', this)">🎯 Entry / At EMA</button>
      <button class="chip" data-mode="day0" onclick="setMode('day0', this)">🔥 Fresh Gap-Ups (Day 0)</button>
      <button class="chip" data-mode="active" onclick="setMode('active', this)">🚀 Riding 9 EMA</button>
      <button class="chip" data-mode="near_ema" onclick="setMode('near_ema', this)">🧲 Within 2% of 9 EMA</button>
      <button class="chip" data-mode="exits" onclick="setMode('exits', this)">🛑 Exits / Trail</button>
    </div>
    <div class="sizing">
      <span>Cap ₹</span><input type="number" id="capInput" value="{DEFAULT_CAPITAL}" oninput="render()">
      <span>Risk ₹</span><input type="number" id="riskInput" value="{DEFAULT_RISK_RS}" oninput="render()">
    </div>
  </div>

  <div class="grid" id="cardsGrid"></div>

  <dialog id="cfgModal">
    <h3 style="margin:0 0 6px">Enable 1-Click "Scan Market Now"</h3>
    <p style="font-size:12.5px;color:var(--muted);margin:0">Paste a GitHub Fine-Grained Token with <b>Actions: Read & Write</b> permission on <code>{GITHUB_OWNER}/{GITHUB_REPO}</code>. Saved only in your browser's localStorage.</p>
    <input type="password" id="ghToken" placeholder="github_pat_...">
    <div style="display:flex;justify-content:flex-end;gap:8px">
      <button class="btn" onclick="document.getElementById('cfgModal').close()">Cancel</button>
      <button class="btn btn-primary" onclick="saveToken()">Save Token</button>
    </div>
  </dialog>

  <div id="toast"></div>

<script>
  const DATA = {payload_json};
  const REPO = "{GITHUB_OWNER}/{GITHUB_REPO}";
  const WORKFLOW = "{WORKFLOW_FILE}";
  let currentMode = "all";
  let searchQuery = "";

  function toast(msg) {{
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.style.display = "block";
    setTimeout(() => el.style.display = "none", 4500);
  }}

  function saveToken() {{
    const t = document.getElementById("ghToken").value.trim();
    if (t) localStorage.setItem("gh_pat", t);
    document.getElementById("cfgModal").close();
    toast("GitHub token saved locally!");
  }}

  async function triggerMarketScan() {{
    const token = localStorage.getItem("gh_pat");
    if (!token) {{
      document.getElementById("cfgModal").showModal();
      return;
    }}
    toast("Triggering GitHub Actions market scan...");
    try {{
      const res = await fetch(`https://api.github.com/repos/${{REPO}}/actions/workflows/${{WORKFLOW}}/dispatches`, {{
        method: "POST",
        headers: {{
          "Authorization": `Bearer ${{token}}`,
          "Accept": "application/vnd.github+json"
        }},
        body: JSON.stringify({{ ref: "main" }})
      }});
      if (res.status === 204) {{
        toast("✅ Live scan started! Page will auto-reload in 45s with fresh NSE data.");
        setTimeout(() => location.reload(), 45000);
      }} else {{
        const err = await res.json();
        toast("⚠️ Error: " + (err.message || res.status));
      }}
    }} catch (e) {{
      toast("⚠️ Network error triggering scan.");
    }}
  }}

  function checkStock() {{
    searchQuery = document.getElementById("stockInput").value.trim().toUpperCase().replace(".NS", "");
    render();
    if (searchQuery && !DATA.some(d => d.symbol === searchQuery)) {{
      toast(`${{searchQuery}} has no active >5% gap-up setup in the last 20 days. Click TradingView to inspect chart.`);
    }}
  }}

  function openExternalChart() {{
    const sym = document.getElementById("stockInput").value.trim().toUpperCase().replace(".NS", "") || "NIFTY";
    window.open(`https://www.tradingview.com/chart/?symbol=NSE%3A${{sym}}`, "_blank");
  }}

  function setMode(mode, btn) {{
    currentMode = mode;
    document.querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
    btn.classList.add("active");
    render();
  }}

  function fmt(v) {{
    return (v === null || v === undefined || Number.isNaN(v)) ? "—" : "₹" + Number(v).toLocaleString("en-IN", {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
  }}

  function render() {{
    const cap = parseFloat(document.getElementById("capInput").value) || 5000;
    const maxRisk = parseFloat(document.getElementById("riskInput").value) || 250;

    // KPI counts
    const entryCnt = DATA.filter(d => d.badge === "entry" || d.badge === "pullback").length;
    const day0Cnt = DATA.filter(d => d.daysSince === 0).length;
    const activeCnt = DATA.filter(d => d.badge === "active").length;
    document.getElementById("kpiStrip").innerHTML = `
      <div class="kpi"><span>Total Qualifying</span><b>${{DATA.length}}</b></div>
      <div class="kpi"><span>Entry / At EMA</span><b style="color:var(--green)">${{entryCnt}}</b></div>
      <div class="kpi"><span>Today's Gap-Ups</span><b style="color:var(--amber)">${{day0Cnt}}</b></div>
      <div class="kpi"><span>Active Trades</span><b style="color:var(--accent)">${{activeCnt}}</b></div>
    `;

    const filtered = DATA.filter(d => {{
      if (searchQuery && !d.symbol.includes(searchQuery)) return false;
      if (currentMode === "actionable") return d.badge === "entry" || d.badge === "pullback";
      if (currentMode === "day0") return d.daysSince === 0;
      if (currentMode === "active") return d.badge === "active";
      if (currentMode === "near_ema") return Math.abs(d.emaDist) <= 2.0;
      if (currentMode === "exits") return d.badge === "exit" || d.badge === "warn";
      return true;
    }});

    const grid = document.getElementById("cardsGrid");
    if (!filtered.length) {{
      grid.innerHTML = `<div class="card" style="grid-column:1/-1;text-align:center;color:var(--muted);padding:28px">
        No stocks match this filter${{searchQuery ? ` for "<b>${{searchQuery}}</b>"` : ""}}.
        ${{searchQuery ? `<div style="margin-top:10px"><a class="btn btn-primary" href="https://www.tradingview.com/chart/?symbol=NSE%3A${{searchQuery}}" target="_blank">Open ${{searchQuery}} on TradingView ↗</a></div>` : ""}}
      </div>`;
      return;
    }}

    grid.innerHTML = filtered.map(d => {{
      const [r1, r2, r3, r4] = d.rules;
      let bottomHtml = "";
      if (d.entry && d.stop && d.entry > d.stop) {{
        const riskSh = d.entry - d.stop;
        const riskPct = ((riskSh / d.entry) * 100).toFixed(2);
        const tgt2R = d.entry + 2 * riskSh;
        const qty = d.entry <= cap ? Math.max(1, Math.min(Math.floor(cap / d.entry), Math.floor(maxRisk / riskSh))) : 0;
        bottomHtml = `
          <div class="trade-box">
            <div><span>ENTRY</span><b>${{fmt(d.entry)}}</b></div>
            <div><span>STOP LOSS</span><b style="color:var(--red)">${{fmt(d.stop)}}</b></div>
            <div><span>2R TARGET</span><b style="color:var(--green)">${{fmt(tgt2R)}}</b></div>
            <div><span>RISK / QTY</span><b>${{riskPct}}% · ${{qty}} sh</b></div>
          </div>`;
      }} else {{
        bottomHtml = `
          <div class="wait-box">
            <span>${{d.stop ? `Swing Stop: <b>${{fmt(d.stop)}}</b>` : `9 EMA Gap: <b>${{d.emaDist > 0 ? "+" : ""}}${{d.emaDist}}%</b>`}}</span>
            <span>Awaiting bounce</span>
          </div>`;
      }}

      return `
        <div class="card">
          <div>
            <div class="card-head">
              <div>
                <a class="sym-link" href="https://www.tradingview.com/chart/?symbol=NSE%3A${{d.symbol}}" target="_blank">${{d.symbol}} ↗</a>
                <div class="gap-meta">Gap <b>+${{d.gapPct}}%</b> (Close +${{d.closePct}}%) · ${{d.volX}}x Vol · ${{d.gapDate}} (${{d.daysSince}}d ago)</div>
              </div>
              <span class="badge b-${{d.badge}}">${{d.status}}</span>
            </div>

            <div class="rules">
              <div class="r-step ${{r1 ? 'ok' : ''}}">1. Gap &gt;5%</div>
              <div class="r-step ${{r2 ? 'ok' : ''}}">2. EMA Touch</div>
              <div class="r-step ${{r3 ? 'ok' : ''}}">3. Bounce</div>
              <div class="r-step ${{r4 ? 'ok' : ''}}">4. &gt;9 EMA</div>
            </div>

            <div class="ema-row">
              <span>LTP <b>${{fmt(d.ltp)}}</b></span>
              <span>9 EMA <b>${{fmt(d.ema9)}}</b></span>
              <span>15 EMA <b>${{fmt(d.ema15)}}</b></span>
            </div>
            ${{bottomHtml}}
          </div>

          <div class="card-links">
            <a class="mini-btn" href="https://www.tradingview.com/chart/?symbol=NSE%3A${{d.symbol}}" target="_blank">TradingView Chart</a>
            <a class="mini-btn" href="https://www.screener.in/company/${{d.symbol}}/consolidated/" target="_blank">Screener.in</a>
          </div>
        </div>
      `;
    }}).join("");
  }}

  render();
</script>
</body>
</html>"""
    with open("gapup_report.html", "w", encoding="utf-8") as f:
        f.write(page)
    print("Saved gapup_report.html")


if __name__ == "__main__":
    main()
