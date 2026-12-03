#!/usr/bin/env python3
"""
dca_final.py — Weekly DCA + Monthly S4 Rebalance for Kraken

- Uses Kraken /public/OHLC for daily candles resampled to month-end
- Robust Ticker mapping via /public/AssetPairs (handles XXBTZUSD, etc.)
- Weekly DCA with bucketizing (release at >= 1.5× min; skip if < 0.25× min)
- Optional maker-mode (post-only limit) with passive basis-points offset
- Monthly rebalance with tolerance band and absolute $ floor
- Idempotent by week/month via JSON state
"""

import os
import json
import time
import math
import functools
import argparse
import datetime as dt
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import krakenex

# ---------------- Console/encoding helpers ----------------
_ASCII_MAP = {
    "→": "->", "←": "<-", "↑": "^", "↓": "v", "↔": "<->",
    "—": "-", "–": "-", "‑": "-", "•": "-", "·": "-",
    "≈": "~", "≃": "~", "≅": "~", "≡": "==",
    "×": "x", "÷": "/", "±": "+/-",
    "≥": ">=", "≤": "<=",
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "’": "'", "‘": "'", "‚": "'", "′": "'",
    "…": "...",
}
def to_ascii(txt: str) -> str:
    for k, v in _ASCII_MAP.items():
        txt = txt.replace(k, v)
    return txt

def print_ascii(txt: str, force_ascii: bool = False):
    out = to_ascii(txt) if force_ascii else txt
    try:
        print(out)
    except UnicodeEncodeError:
        print(to_ascii(out))

# ---------------- Defaults ----------------
INCLUDE_ETH_DEFAULT = False
ANNUAL_BUDGET_USD_DEFAULT = 12000.0
WEEKS_PER_YEAR_DEFAULT = 52
MIN_USD_PER_ORDER_DEFAULT = 15.0
SLEEP_BETWEEN_ORDERS_SEC = 1.2
KRAKEN_SLEEP_SEC = 0.8
DAYS_HISTORY_DEFAULT = 800
RUNTIME_MEME = None   # set in main()
RUNTIME_SPEC = None   # set in main()

# S4 hyper-parameters
ALPHA = 1.2
LOOKBACKS = (3, 6, 12)                    # months
LOOKBACK_WEIGHTS = (0.3, 0.3, 0.4)
VOL_WIN = 6                                # months (recent window for vol/diag)
TARGET_ANN_VOL = 0.45
CASH_CAP = 0.40
CAP_BTC = 0.60
CAP_OTHER = 0.40
PRIOR_STRENGTH = 0.25
ABS_MOM_GROSS_CAP = 0.70

# Rebalance controls
REB_BAND_PCT_DEFAULT = 0.20               # 20% tolerance band on target weight
ROUND_UNITS = 8
ROUND_USD = 2

# Maker mode controls
MAKER_PASSIVE_BPS_DEFAULT = 2.0
MAKER_TIMEOUT_SEC_DEFAULT = 0
MAKER_FALLBACK_DEFAULT = "none"           # none|market

# ---------------- Universe (dynamic) ----------------
# We will build USD pairs dynamically from Kraken /public/AssetPairs.
# This tiny fallback is used only if dynamic discovery fails.
PAIRS = {
    "BTC": "XBTUSD",   # minimal fallback
    "SOL": "SOLUSD",   # minimal fallback
    "LINK": "LINKUSD", # minimal fallback
    # ETH/SOL/etc. will be assembled dynamically at runtime below.
}


STATE_PATH = os.path.join(os.path.dirname(__file__), "state_s4_auto_reb.json")
LOG_DIR_DEFAULT = os.path.join(os.path.dirname(__file__), "logs")
KRAKEN_KEY_PATH = os.path.join(os.path.dirname(__file__), "kraken.key")

# ---------------- Date/State helpers ----------------
def iso_week_key(now: Optional[dt.datetime] = None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc).astimezone()
    y, w, _ = now.isocalendar()
    return f"{y}-W{int(w):02d}"

def month_key(now: Optional[dt.datetime] = None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc).astimezone()
    return now.strftime("%Y-%m")

def month_readable(now: Optional[dt.datetime] = None) -> str:
    now = now or dt.datetime.now(dt.timezone.utc).astimezone()
    return now.strftime("%B %Y")

def load_state() -> Dict:
    if not os.path.exists(STATE_PATH):
        return {}
    try:
        with open(STATE_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return {}

def save_state(st: Dict) -> None:
    with open(STATE_PATH, "w") as f:
        json.dump(st, f, indent=2)

# ---------------- Kraken public data ----------------
def fetch_pair_daily_ohlc_kraken(pair: str, days: int = DAYS_HISTORY_DEFAULT) -> pd.Series:
    """
    Pulls 1-day candles for a Kraken pair (altname like XBTUSD) and returns a close-price Series indexed by UTC date.
    """
    start_dt = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=int(days) + 5)
    since_ts = int(start_dt.timestamp())
    url = "https://api.kraken.com/0/public/OHLC"
    params = {"pair": pair, "interval": 1440, "since": since_ts}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    keys = [k for k in data.get("result", {}).keys() if k != "last"]
    if not keys:
        raise RuntimeError(f"No OHLC result key for pair={pair}. Raw: {data}")
    k = keys[0]
    rows = data["result"][k]
    if not rows:
        raise RuntimeError(f"Empty OHLC rows for {pair}")
    df = pd.DataFrame(rows, columns=["time","open","high","low","close","vwap","volume","count"])
    df["DATE"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert(None)
    s = df.set_index("DATE")["close"].astype(float).sort_index()
    # Drop today's partial candle if present
    if len(s) and s.index[-1].date() == dt.datetime.now(dt.timezone.utc).date():
        s = s.iloc[:-1]
    return s

def _assetpair_alt_to_result_key_map(pairs: Dict[str, str]) -> Dict[str, str]:
    """
    Map altname (e.g., 'XBTUSD') -> Kraken Ticker result key (e.g., 'XXBTZUSD').
    Falls back to heuristics when AssetPairs response lacks exact keys.
    """
    url = "https://api.kraken.com/0/public/AssetPairs"
    pair_list = ",".join(pairs.values())
    try:
        r = requests.get(url, params={"pair": pair_list}, timeout=30)
        r.raise_for_status()
        res = r.json().get("result", {})
    except Exception:
        res = {}

    alt_to_key = {}
    # Use 'altname' mapping first
    for k, v in (res or {}).items():
        if isinstance(v, dict):
            alt = v.get("altname")
            if alt:
                alt_to_key[alt] = k

    # Heuristic fallback
    for alt in pairs.values():
        if alt in alt_to_key:
            continue
        base = alt[:-3]   # 'XBT' from 'XBTUSD'
        quote = alt[-3:]  # 'USD'
        candidates = [f"X{base}Z{quote}", f"XX{base}Z{quote}", f"{base}{quote}"]
        if res:
            for cand in candidates:
                if cand in res:
                    alt_to_key[alt] = cand
                    break
        alt_to_key.setdefault(alt, alt)
    return alt_to_key
def _desired_alt_for(sym: str) -> str:
    # Kraken basenames needed for AssetPairs discovery
    if sym == "BTC": return "XBT"
    if sym == "DOGE": return "XDG"   # important
    return sym

def _alt_for(sym: str) -> str:
    # Altname keys for balances
    if sym == "BTC": return "XBT"
    if sym == "DOGE": return "XDG"   # important
    return sym


def build_pairs_dynamic_from_assetpairs(desired_syms: list[str]) -> dict[str, str]:
    """
    Return {'SYM': 'ALTNAME'} like {'BTC':'XBTUSD','SOL':'SOLUSD',...}
    by scanning Kraken /public/AssetPairs for USD-quoted spot pairs.
    Skips any desired symbol that lacks a USD pair.
    """
    url = "https://api.kraken.com/0/public/AssetPairs"
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        res = r.json().get("result", {}) or {}
    except Exception as e:
        print_ascii(f"[WARN] AssetPairs fetch failed ({e}); using fallback PAIRS.", force_ascii=True)
        return {}

    altmap = _assets_alt_map_cached()  # maps base/quote codes to altnames like XBT/USD (already in file)

    out: dict[str, str] = {}
    desired_alts = {sym: _desired_alt_for(sym) for sym in desired_syms}

    for k, v in res.items():
        if not isinstance(v, dict):
            continue
        base_code = v.get("base")
        quote_code = v.get("quote")
        altname   = v.get("altname")  # e.g., 'XBTUSD','SOLUSD'

        if not base_code or not quote_code or not altname:
            continue

        base_alt  = altmap.get(base_code, base_code)
        quote_alt = altmap.get(quote_code, quote_code)

        if quote_alt != "USD":
            continue  # only USD pairs

        for sym, want_alt in desired_alts.items():
            if sym in out:
                continue
            if base_alt == want_alt and altname.endswith("USD"):
                out[sym] = altname

    missing = [s for s in desired_syms if s not in out]
    if missing:
        print_ascii(f"[WARN] No USD pairs found on Kraken for: {', '.join(missing)}", force_ascii=True)

    return out

def build_monthly_closes_from_kraken(pairs: Dict[str, str], include_eth: bool, days: int = DAYS_HISTORY_DEFAULT) -> pd.DataFrame:
    """
    For symbols in pairs, fetch daily closes and resample to month-end.
    """
    series = {}
    for sym, pair in pairs.items():
        if (not include_eth) and sym == "ETH":
            continue
        try:
            s = fetch_pair_daily_ohlc_kraken(pair, days=days)
            series[sym] = s
        except Exception as e:
            print_ascii(f"[WARN] Could not fetch {pair}: {e}", force_ascii=True)
        time.sleep(KRAKEN_SLEEP_SEC)
    if not series:
        raise RuntimeError("No OHLC data fetched; check symbols or connectivity.")
    daily = pd.DataFrame(series).sort_index().ffill().bfill()
    monthly = daily.resample("ME").last().rename_axis("DATE")
    for c in monthly.columns:
        monthly[c] = monthly[c].clip(lower=1e-8)
    return monthly

def _ticker_for_pair(alt_pair: str) -> Optional[dict]:
    url = "https://api.kraken.com/0/public/Ticker"
    try:
        r = requests.get(url, params={"pair": alt_pair}, timeout=30)
        r.raise_for_status()
        res = r.json().get("result", {})
        if not res:
            return None
        # Take the single key in the response (Kraken returns one per query).
        # If multiple, pick the one that contains the base/quote hints.
        keys = [k for k in res.keys() if k != "last"]
        if not keys:
            return None
        if len(keys) == 1:
            return res[keys[0]]
        # Heuristic: prefer key that contains base and USD-ish
        for k in keys:
            if "USD" in k or "ZUSD" in k:
                return res[k]
        return res[keys[0]]
    except Exception:
        return None

def fetch_ticker_book(pairs: Dict[str, str]) -> Dict[str, Dict[str, float]]:
    """
    Query each pair individually to avoid altname->internal key mapping issues.
    Returns {'SYM': {'bid':..., 'ask':..., 'last':...}, ...}
    """
    out: Dict[str, Dict[str, float]] = {}
    for sym, alt in pairs.items():
        entry = _ticker_for_pair(alt)
        if not entry:
            continue
        try:
            ask = float(entry['a'][0]); bid = float(entry['b'][0]); last = float(entry['c'][0])
            out[sym] = {'bid': bid, 'ask': ask, 'last': last}
        except Exception:
            continue
        time.sleep(0.2)
    return out

def fetch_tickers_usd(pairs: Dict[str, str]) -> Dict[str, float]:
    """Unified ticker getter: reuse fetch_ticker_book and take 'last' for USD prices."""
    book = fetch_ticker_book(pairs)
    return {sym: v.get('last', 0.0) for sym, v in book.items()}




# ---------------- Kraken private (trading) ----------------
def load_api() -> krakenex.API:
    api = krakenex.API()
    api.load_key(KRAKEN_KEY_PATH)
    return api

def get_balances(api: krakenex.API) -> Dict[str, float]:
    resp = api.query_private("Balance")
    if resp.get("error"):
        raise RuntimeError(resp["error"])
    # Merge staked/earn suffixed balances (e.g., 'XXBT.S')
    merged: Dict[str, float] = {}
    for k, v in resp["result"].items():
        base = k.split('.')[0]
        merged[base] = merged.get(base, 0.0) + float(v)
    return merged

def usd_balance_from_balances(bal: Dict[str, float]) -> float:
    # Treat ZUSD/USDT/USDC conversions only for ZUSD cash. Others ignored.
    return float(bal.get("ZUSD", 0.0))

def place_market_sell_base(api: krakenex.API, pair: str, base_units: float):
    order = {
        "pair": pair,
        "type": "sell",
        "ordertype": "market",
        "volume": f"{base_units:.{ROUND_UNITS}f}",
    }
    res = api.query_private("AddOrder", order)
    if res.get("error"):
        raise RuntimeError(res["error"])
    return res["result"]

def place_market_buy_usd(api: krakenex.API, pair: str, usd_amount: float):
    order = {
        "pair": pair,
        "type": "buy",
        "ordertype": "market",
        "volume": f"{usd_amount:.{ROUND_USD}f}",
        "oflags": "viqc",   # volume is quote currency (USD)
    }
    res = api.query_private("AddOrder", order)
    if res.get("error"):
        raise RuntimeError(res["error"])
    return res["result"]

def place_limit_post_only_buy(api: krakenex.API, pair: str, base_units: float, price: float):
    order = {
        "pair": pair,
        "type": "buy",
        "ordertype": "limit",
        "price": f"{price:.10f}",
        "volume": f"{base_units:.{ROUND_UNITS}f}",
        "oflags": "post"
    }
    res = api.query_private("AddOrder", order)
    if res.get("error"):
        raise RuntimeError(res["error"])
    return res["result"]

def place_limit_post_only_sell(api: krakenex.API, pair: str, base_units: float, price: float):
    order = {
        "pair": pair,
        "type": "sell",
        "ordertype": "limit",
        "price": f"{price:.10f}",
        "volume": f"{base_units:.{ROUND_UNITS}f}",
        "oflags": "post"
    }
    res = api.query_private("AddOrder", order)
    if res.get("error"):
        raise RuntimeError(res["error"])
    return res["result"]

def query_orders_info(api: krakenex.API, txids: List[str]):
    return api.query_private("QueryOrders", {"txid": ",".join(txids)})

def cancel_order(api: krakenex.API, txid: str):
    return api.query_private("CancelOrder", {"txid": txid})

# ---------------- S4 weights & diagnostics ----------------
def _softmax(d: Dict[str, float], alpha: float) -> Dict[str, float]:
    if not d: return {}
    keys = list(d.keys())
    x = np.array([d[k] for k in keys], dtype=float)
    x = x - x.max()
    ex = np.exp(alpha * x)
    p = ex / ex.sum() if ex.sum() > 0 else np.ones_like(x) / len(x)
    return {k: float(p[i]) for i, k in enumerate(keys)}

def _momentum_components(px: pd.DataFrame, t: int) -> Dict[str, Dict[str, float]]:
    rets = px.pct_change()
    out = {}
    for col in px.columns:
        dd = {}
        vols_win = max(1, min(t, VOL_WIN))
        dd["vol_recent"] = float(rets[col].iloc[max(0, t - vols_win):t].std())
        for L, w in zip(LOOKBACKS, LOOKBACK_WEIGHTS):
            if t - 1 - L >= 0:
                r = float(px[col].iloc[t-1] / px[col].iloc[t-1-L] - 1.0)
                dd[f"raw{L}"] = r
            else:
                dd[f"raw{L}"] = float('nan')
        comps = [(dd[f"raw{L}"], w) for L, w in zip(LOOKBACKS, LOOKBACK_WEIGHTS) if np.isfinite(dd[f"raw{L}"])]
        if comps and np.isfinite(dd["vol_recent"]) and dd["vol_recent"] > 1e-12:
            score = sum(r*w for r, w in comps) / dd["vol_recent"]
        else:
            score = float('nan')
        dd["score"] = score
        out[col] = dd
    return out

def _invvol_blend(w_soft: Dict[str, float], rets: pd.DataFrame, t: int, prior: Dict[str, float]) -> Dict[str, float]:
    vols = {}
    for n in w_soft:
        win = max(1, min(t, VOL_WIN))
        v = rets[n].iloc[max(0, t - win):t].std()
        vols[n] = 0.1 if (pd.isna(v) or v <= 1e-12) else float(v)
    inv = {k: w_soft[k] / max(1e-8, vols[k]) for k in w_soft}
    s = sum(inv.values())
    inv_norm = {k: inv[k]/s for k in inv} if s>0 else {k: 1/len(inv) for k in inv}
    pr = {k: prior.get(k, 0.0) for k in inv_norm}
    s_pr = sum(pr.values())
    pr = {k: pr[k]/s_pr for k in pr} if s_pr>0 else {k: 1/len(inv_norm) for k in inv_norm}
    return {k: (1-PRIOR_STRENGTH)*inv_norm[k] + PRIOR_STRENGTH*pr[k] for k in inv_norm}

def _ann_port_vol(w_vec: np.ndarray, cov_m: np.ndarray) -> float:
    return float(np.sqrt(max(0.0, w_vec @ (cov_m*12.0) @ w_vec)))

def _waterfill_caps(pre: Dict[str, float], gross: float) -> Dict[str, float]:
    names = list(pre.keys())
    caps = {n: (CAP_BTC if n == "BTC" else CAP_OTHER) for n in names}
    w = {n: min(pre[n]*gross, caps[n]) for n in names}
    rem = gross - sum(w.values())
    while rem > 1e-12 and any(caps[n]-w[n] > 1e-12 for n in names):
        pool = {n: (pre[n] if caps[n]-w[n] > 1e-12 else 0.0) for n in names}
        s = sum(pool.values())
        if s <= 1e-12: break
        for n in names:
            if caps[n]-w[n] <= 1e-12: continue
            add = min(rem*(pool[n]/s), caps[n]-w[n])
            w[n] += add
            rem -= add
    return w

def _prior_from_default(columns: List[str], include_eth: bool) -> Dict[str, float]:
    # Tier-aware prior
    tier_prior = {
        "BTC": 200, "SOL": 120, "LINK": 80,   # Tier 1
        "ETH":  50, "XRP": 60, "INJ":  40, "TIA":  40,   # Tier 2
        "PYTH": 20, "WIF":  20, "DOGE": 20    # Tier 3 (add SPEC at runtime if desired)
    }
    pr = {k: v for k, v in tier_prior.items() if k in columns and (include_eth or k != "ETH")}
    s = sum(pr.values()) or 1.0
    return {k: pr[k]/s for k in pr}


def compute_s4_weights_for_latest_month(px_monthly: pd.DataFrame, include_eth: bool):
    px = px_monthly.copy()
    cols = [c for c in px.columns if (include_eth or c != "ETH")]
    px = px[cols]
    t = len(px.index) - 1
    if t < 0:
        raise RuntimeError("No price rows available.")
    prior = _prior_from_default(cols, include_eth)
    comp_now = _momentum_components(px, t)
    sc = {k:v["score"] for k,v in comp_now.items() if np.isfinite(v["score"])}
    diagnostics = {"t_index": t, "month": str(px.index[t].to_period('M')), "components_now": comp_now}

    if not sc:
        if "BTC" in cols:
            invest = max(0.0, 1.0 - CASH_CAP)
            w = {"BTC": min(invest, CAP_BTC)}
            diagnostics["gross_scale"] = 1.0
            diagnostics["cap_binding"] = {"BTC": (w["BTC"] >= CAP_BTC)}
            return w, diagnostics
        w = {cols[0]: min(1.0 - CASH_CAP, CAP_OTHER)}
        diagnostics["gross_scale"] = 1.0
        diagnostics["cap_binding"] = {cols[0]: w[cols[0]] >= CAP_OTHER}
        return w, diagnostics

    w_soft = _softmax(sc, ALPHA)
    # ===== Tier multipliers to reflect thesis while keeping S4 adaptive =====
    tier1_set = {"BTC","SOL","LINK"}
    tier2_set = {"ETH","INJ","TIA","XRP"}
    tier3_set = {"PYTH"}

    # pull runtime picks if present
    try:
        if RUNTIME_MEME: tier3_set.add(RUNTIME_MEME)
        if RUNTIME_SPEC: tier3_set.add(RUNTIME_SPEC)
    except NameError:
        pass  # safe if globals not set (e.g., in tests)

    def _tier_mul(c: str) -> float:
        if c in tier1_set: return 1.5
        if c in tier2_set: return 1.0
        if c in tier3_set: return 0.6
        return 1.0

    w_soft = {c: w_soft[c] * _tier_mul(c) for c in w_soft}
    _s = sum(w_soft.values())
    if _s > 0:
        w_soft = {c: w_soft[c]/_s for c in w_soft}

    rets = px.pct_change()
    pre = _invvol_blend(w_soft, rets, t, prior=prior)
    names = list(pre.keys())
    cov_win = rets[names].iloc[max(0, t - VOL_WIN):t].cov()
    gross = 1.0
    if cov_win.shape[0] >= 2:
        wv = np.array([pre[n] for n in names], float)
        pred = _ann_port_vol(wv, cov_win.to_numpy())
        if pred > 0:
            gross = min(1.0, TARGET_ANN_VOL / pred)
    gross = max(gross, 1.0 - CASH_CAP)
    # ===== Absolute Momentum Gate (binary) =====
    try:
        btc_raw12 = diagnostics["components_now"].get("BTC", {}).get("raw12", float("nan"))
        if np.isfinite(btc_raw12) and btc_raw12 <= 0.0:
            gross = min(gross, ABS_MOM_GROSS_CAP)  # forces >=30% cash if cap=0.70
            diagnostics["abs_mom_gate"] = {
                "triggered": True,
                "btc_raw12": float(btc_raw12),
                "gross_cap": ABS_MOM_GROSS_CAP
            }
        else:
            diagnostics["abs_mom_gate"] = {
                "triggered": False,
                "btc_raw12": None if not np.isfinite(btc_raw12) else float(btc_raw12),
                "gross_cap": ABS_MOM_GROSS_CAP
            }
    except Exception:
        diagnostics["abs_mom_gate"] = {"triggered": False, "error": "gate_eval_failed"}
    w = _waterfill_caps(pre, gross)
    diagnostics["pre_weights"] = pre
    diagnostics["gross_scale"] = gross
    diagnostics["cap_binding"] = {n: (w[n] >= (CAP_BTC if n=='BTC' else CAP_OTHER) - 1e-9) for n in names}
    if t-1 >= 0:
        diagnostics["components_prev"] = _momentum_components(px.iloc[:t], t-1)
    else:
        diagnostics["components_prev"] = {}
    return w, diagnostics

# ---------------- Patch notes & table ----------------
def _fmt_pct(x):
    return f"{x*100:,.2f}%"

def _fmt_signed_pp(x):
    return f"{x*100:+.2f} pp"

def print_weight_delta_table(curr_w: Dict[str, float], target_w: Dict[str, float], ascii_only: bool=False):
    names = sorted(set(list(curr_w.keys()) + list(target_w.keys())))
    lines = []
    lines.append(f"{'Coin':<6} {'Current':>10} {'Target':>10} {'Delta':>10}")
    lines.append("-"*40)
    for n in names:
        cw = curr_w.get(n, 0.0); tw = target_w.get(n, 0.0); dw = tw - cw
        lines.append(f"{n:<6} {_fmt_pct(cw):>10} {_fmt_pct(tw):>10} {_fmt_signed_pp(dw):>10}")
    lines.append("-"*40)
    lines.append(f"{'Cash':<6} {_fmt_pct(1-sum(curr_w.values())):>10} {_fmt_pct(1-sum(target_w.values())):>10} {_fmt_signed_pp((1-sum(target_w.values()))-(1-sum(curr_w.values()))):>10}")
    text = "\n".join(lines)
    print_ascii(text, force_ascii=ascii_only)

def weight_delta_dict(curr_w: Dict[str, float], target_w: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    out = {}
    names = sorted(set(list(curr_w.keys()) + list(target_w.keys())))
    for n in names:
        cw = curr_w.get(n, 0.0); tw = target_w.get(n, 0.0); dw = tw - cw
        out[n] = {"current": cw, "target": tw, "delta": dw}
    out["Cash"] = {
        "current": 1-sum(curr_w.values()),
        "target": 1-sum(target_w.values()),
        "delta": (1-sum(target_w.values()))-(1-sum(curr_w.values()))
    }
    return out

def build_patch_notes(month_text: str, curr_w: Dict[str, float], target_w: Dict[str, float], diags: dict, band_pct: float):
    into, outof, same = [], [], []
    for c in sorted(target_w.keys()):
        cw = curr_w.get(c, 0.0); tw = target_w.get(c, 0.0)
        if tw > cw * (1 + band_pct) or (tw - cw) > 0.01:
            into.append(c)
        elif cw > tw * (1 + band_pct) or (cw - tw) > 0.01:
            outof.append(c)
        else:
            same.append(c)

    comp_now = diags.get("components_now", {})
    comp_prev = diags.get("components_prev", {})
    pre_weights = diags.get("pre_weights", {})
    gross = diags.get("gross_scale", 1.0)
    cap_bind = diags.get("cap_binding", {})

    lines = []
    lines.append(f"================ PATCH NOTES — {month_text} ================\n")
    lines.append("Buffs (Rotating Into): " + (", ".join(into) if into else "—"))
    lines.append("Nerfs (Rotating Out): " + (", ".join(outof) if outof else "—"))
    lines.append("Unchanged: " + (", ".join(same) if same else "—"))
    lines.append("")

    def reason_for(c: str) -> List[str]:
        now = comp_now.get(c, {}); prev = comp_prev.get(c, {}); r = []
        if "score" in now and np.isfinite(now["score"]):
            sc_now = now["score"]; sc_prev = prev.get("score")
            if sc_prev is not None and np.isfinite(sc_prev):
                delta = sc_now - sc_prev
                arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "→")
                r.append(f"Signal score {arrow} {sc_now:+.2f} (prev {sc_prev:+.2f})")
            else:
                r.append(f"Signal score {sc_now:+.2f}")
        if "raw3" in now and "raw6" in now and "raw12" in now:
            r.append(f"Momentum: 3m {now['raw3']:+.1%}, 6m {now['raw6']:+.1%}, 12m {now['raw12']:+.1%}")
        if "vol_recent" in now and np.isfinite(now["vol_recent"]):
            r.append(f"Recent volatility (6m) ≈ {now['vol_recent']:.3f}")
        if c in pre_weights:
            r.append(f"Inverse-vol + prior sizing (pre caps/risk) ≈ {pre_weights[c]:.3f}")
        if cap_bind.get(c, False):
            cap = CAP_BTC if c == "BTC" else CAP_OTHER
            r.append(f"Hit cap: {int(cap*100)}%")
        if gross < 1.0:
            r.append(f"Portfolio gross scaled to {gross:.2f}x to target 45% ann vol")
        return r

    for group_name, bucket in [("Buffs", into), ("Nerfs", outof), ("Unchanged", same)]:
        if not bucket: continue
        lines.append(f"{group_name}:")
        for c in bucket:
            cw = curr_w.get(c, 0.0); tw = target_w.get(c, 0.0)
            lines.append(f"  • {c}: {_fmt_pct(cw)} → {_fmt_pct(tw)} ({_fmt_signed_pp(tw - cw)})")
            for why in reason_for(c):
                lines.append(f"     - {why}")
    return "\n".join(lines), {"into": into, "outof": outof, "same": same}

# ---------------- Portfolio helpers ----------------
def fetch_assetpair_bases(pairs: Dict[str, str]) -> Dict[str, str]:
    """
    For each symbol, discover the Kraken 'base' code to look up balances (e.g., 'XXBT' for BTC).
    """
    url = "https://api.kraken.com/0/public/AssetPairs"
    pair_list = ",".join(pairs.values())
    r = requests.get(url, params={"pair": pair_list}, timeout=30)
    r.raise_for_status()
    res = r.json().get("result", {})
    out = {}
    for sym, pair in pairs.items():
        base_code = None
        for k, v in res.items():
            if isinstance(v, dict) and v.get("altname") == pair:
                base_code = v.get("base")
                break
        if not base_code:
            v = res.get(pair) or {}
            base_code = v.get("base")
        if not base_code:
            base_code = "X"+sym if sym not in ("BTC","XRP","XLM") else ("XXBT" if sym=="BTC" else ("XXRP" if sym=="XRP" else "XXLM"))
        out[sym] = base_code
    return out

def _kraken_assets_altname_map() -> Dict[str, str]:
    """
    Map Kraken asset system codes (e.g., 'XXBT','XETH','ZUSD','USDT','EUR') -> altname (e.g., 'XBT','ETH','USD','USDT','EUR').
    Includes a few hardcoded fallbacks if the public call fails.
    """
    url = "https://api.kraken.com/0/public/Assets"
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        res = r.json().get("result", {})
        return {k: (v.get("altname") or k) for k, v in res.items()}
    except Exception:
        # Conservative fallback map; covers the usual suspects
        fallback = {
            "XXBT": "XBT", "XBT": "XBT", "XETH": "ETH", "ETH": "ETH",
            "ZEUR": "EUR", "ZUSD": "USD", "ZUSDT": "USDT", "USDT": "USDT",
            "ZUSDC": "USDC", "USDC": "USDC", "XXRP": "XRP", "XXLM": "XLM",
            "XXDG": "XDG", "XDG": "XDG",
        }
        return fallback

@functools.lru_cache(maxsize=1)
def _assets_alt_map_cached() -> Dict[str, str]:
    return _kraken_assets_altname_map()

def get_balances_altmerged(api: krakenex.API) -> Dict[str, float]:
    """
    Returns balances merged by *altname* (e.g., 'XBT','ETH','SOL','USD'), collapsing any suffixes like '.S' (staking).
    Example keys: 'XBT','ETH','SOL','USD','USDT','USDC'
    """
    resp = api.query_private("Balance")
    if resp.get("error"):
        raise RuntimeError(resp["error"])
    altmap = _assets_alt_map_cached()
    merged: Dict[str, float] = {}
    for k, v in resp["result"].items():
        base = k.split('.')[0]  # strip staking/earn suffix
        alt = altmap.get(base, base)
        merged[alt] = merged.get(alt, 0.0) + float(v)
    return merged

def _basecode_to_altname_map_from_pairs(pairs: Dict[str, str]) -> Dict[str, str]:
    """
    For each altname pair (e.g., XBTUSD), return mapping base_code (e.g., 'XXBT') -> altname ('XBT').
    """
    url = "https://api.kraken.com/0/public/AssetPairs"
    pair_list = ",".join(pairs.values())
    try:
        r = requests.get(url, params={"pair": pair_list}, timeout=30)
        r.raise_for_status()
        res = r.json().get("result", {})
    except Exception:
        res = {}
    altmap = _assets_alt_map_cached()
    out = {}
    for v in res.values():
        if not isinstance(v, dict):
            continue
        base_code = v.get("base")        # e.g., 'XXBT' or 'SOL'
        alt = altmap.get(base_code, base_code)
        out[base_code] = alt
    return out

def _get_balances_raw(api: krakenex.API) -> Dict[str, float]:
    resp = api.query_private("Balance")
    if resp.get("error"):
        raise RuntimeError(resp["error"])
    return {k: float(v) for k, v in resp["result"].items()}

def _candidate_balance_keys(sym: str) -> List[str]:
    # Kraken often uses 'X'/'Z' or double-letter prefixes. We try a generous set.
    alt = {"BTC":"XBT","ETH":"ETH","SOL":"SOL","AVAX":"AVAX","DOT":"DOT","ATOM":"ATOM",
           "AAVE":"AAVE","UNI":"UNI","CRO":"CRO","LINK":"LINK","XRP":"XRP","XLM":"XLM"}[sym]
    cands = set()
    base_codes = [alt, f"X{alt}", f"XX{alt}"]
    for b in base_codes:
        cands.add(b)
        cands.add(b + ".S")   # staking/earn suffix
    return sorted(cands)

import re as _re



def _match_keys_for_alt(alt: str, balance_keys: List[str]) -> List[str]:
    # Accept ALT, XALT, XXALT with optional ".<suffix>" (staking/earn variants)
    # e.g., XBT, XXBT, XXBT.S, XRP, XXRP.S, SOL, XSOL, etc.
    pattern = _re.compile(rf'^(?:X{{0,2}})?{_re.escape(alt)}(?:\..+)?$')
    return [k for k in balance_keys if pattern.match(k)]

def compute_live_portfolio(api: krakenex.API,
                           pairs: Dict[str, str],
                           include_eth: bool) -> Tuple[float, Dict[str, float], float]:
    """Return (total_usd, per_coin_usd, usd_cash) using alt-merged balances and one ticker sweep."""
    # Balances (altname keys e.g. 'XBT','ETH','SOL','USD')
    bal_alt = get_balances_altmerged(api)
    # Prices (single network sweep)
    book = fetch_ticker_book(pairs)

    coin_usd: Dict[str, float] = {}
    debug_lines: List[str] = []

    for sym in pairs.keys():
        if (not include_eth) and sym == "ETH":
            continue
        alt = _alt_for(sym)
        units = float(bal_alt.get(alt, 0.0))
        px = float(book.get(sym, {}).get('last', 0.0))
        usd_val = units * px
        coin_usd[sym] = usd_val
        debug_lines.append(f"[BAL] {sym} (alt {alt}) units={units}; px={px}; usd={usd_val}")

    # Cash: after alt-merge USD is under 'USD'
    usd_cash = float(bal_alt.get("USD", 0.0))
    total_val = usd_cash + sum(coin_usd.values())

    try:
        for ln in debug_lines:
            print_ascii(ln, force_ascii=True)
    except Exception:
        pass

    return total_val, coin_usd, usd_cash

def maker_prices(book: Dict[str, Dict[str, float]], passive_bps: float, side: str, sym: str) -> float:
    b = book[sym]['bid']; a = book[sym]['ask']
    if side == "buy":
        return b * (1.0 - passive_bps/10000.0)
    else:
        return a * (1.0 + passive_bps/10000.0)

# ---------------- Rebalance Engine ----------------
def print_weight_delta_report(month_text: str, curr_w: Dict[str, float], target_w: Dict[str, float], ascii_only: bool):
    print_ascii("\n================ REBALANCE REVIEW — " + month_text + " ================", force_ascii=ascii_only)
    print_ascii("Target vs. Current Weights (by portfolio market value)\n", force_ascii=ascii_only)
    print_weight_delta_table(curr_w, target_w, ascii_only=ascii_only)

def run_monthly_rebalance(api: krakenex.API,
                          auto_yes: bool,
                          pairs: Dict[str, str],
                          weights: Dict[str, float],
                          include_eth: bool,
                          min_usd: float,
                          band_pct: float,
                          rebalance_abs_floor: float | None = None,
                          maker_mode: bool = False,
                          passive_bps: float = MAKER_PASSIVE_BPS_DEFAULT,
                          maker_timeout_sec: int = MAKER_TIMEOUT_SEC_DEFAULT,
                          maker_fallback: str = MAKER_FALLBACK_DEFAULT,
                          dry_run: bool = False,
                          paper_cash: float | None = None):
    # Default absolute USD floor for rebalance trades if not provided
    if rebalance_abs_floor is None:
        rebalance_abs_floor = 2.0 * min_usd

    # market data & live portfolio

    book = fetch_ticker_book(pairs)
    prices = {k: v['last'] for k, v in book.items()}
    if paper_cash is None:
        total, coin_usd, _ = compute_live_portfolio(api, pairs, include_eth)
    elif dry_run:
        total, coin_usd = paper_cash, {}
    else:
        raise ValueError("Paper balances require dry-run mode")
    curr_w = {c: (coin_usd.get(c,0.0) / total if total>0 else 0.0) for c in weights.keys()}

    # Deltas
    print_weight_delta_report(month_readable(), curr_w, weights, ascii_only=False)

    # Kill switch
    if (not auto_yes) and (not dry_run):
        while True:
            ans = input("\nProceed with monthly rebalance? (y/n): ").strip().lower()
            if ans in ("y","yes"):
                break
            if ans in ("n","no"):
                print("[KILL] Rebalance canceled by user.")
                return
            print("Please answer 'y' or 'n'.")

    # Compute sells and buys
    planned_sells = {}
    planned_buys = {}
    for c in weights.keys():
        cw = curr_w.get(c,0.0); tw = weights.get(c,0.0)
        dev = abs(cw - tw)
        if dev < band_pct * max(1e-12, tw):
            continue
        diff_usd = (tw - cw) * total
        if diff_usd >= rebalance_abs_floor:
            planned_buys[c] = diff_usd
        elif -diff_usd >= rebalance_abs_floor:
            planned_sells[c] = -diff_usd

    # Execute sells
    tx_sells = []
    if planned_sells:
        print_ascii("[REB] Sells:", force_ascii=True)
    for c, usd in sorted(planned_sells.items(), key=lambda kv: kv[1], reverse=True):
        pair = pairs[c]
        px_exec = maker_prices(book, passive_bps, "sell", c) if maker_mode else prices[c]
        units = round(usd / px_exec, ROUND_UNITS)
        if units <= 0: continue
        if dry_run:
            print_ascii(f"  SELL {c} ({pair}) ${usd:.2f} @ ~{px_exec:.2f} ≈ {units}", force_ascii=True)
        else:
            if maker_mode:
                print_ascii(f"[TRADE] SELL (maker) {c} {units} @ {px_exec:.8f}", force_ascii=True)
                res = place_limit_post_only_sell(api, pair, units, px_exec)
            else:
                print_ascii(f"[TRADE] SELL (market) {c} ≈ ${usd:.2f}", force_ascii=True)
                res = place_market_sell_base(api, pair, units)
            print(res)
            txids = res.get("txid") or res.get("txid", [])
            if txids: tx_sells.extend(txids if isinstance(txids, list) else [txids])
            time.sleep(SLEEP_BETWEEN_ORDERS_SEC)

    if not dry_run and maker_mode and maker_timeout_sec > 0 and tx_sells:
        print_ascii(f"[INFO] Waiting up to {maker_timeout_sec}s for sell fills...", force_ascii=True)
        time.sleep(maker_timeout_sec)

    # Refresh after sells
    book = fetch_ticker_book(pairs)
    prices = {k: v['last'] for k, v in book.items()}

    # Execute buys
    if planned_buys:
        print_ascii("[REB] Buys:", force_ascii=True)
    for c, usd in sorted(planned_buys.items(), key=lambda kv: kv[1], reverse=True):
        pair = pairs[c]
        if dry_run:
            mode = "maker" if maker_mode else "market"
            print_ascii(f"  BUY {c} ({pair}) ${usd:.2f} [{mode}]", force_ascii=True)
        else:
            if maker_mode:
                px_exec = maker_prices(book, passive_bps, "buy", c)
                units = round(usd / px_exec, ROUND_UNITS)
                print_ascii(f"[TRADE] BUY (maker) {c} {units} @ {px_exec:.8f}", force_ascii=True)
                res = place_limit_post_only_buy(api, pair, units, px_exec)
            else:
                print_ascii(f"[TRADE] BUY (market) {c} ≈ ${usd:.2f}", force_ascii=True)
                res = place_market_buy_usd(api, pair, usd)
            print(res)
            time.sleep(SLEEP_BETWEEN_ORDERS_SEC)

# ---------------- Main ----------------
def main():
    parser = argparse.ArgumentParser(description="Kraken DCA — Weekly Buys + Monthly S4 Rebalance")
    # Scheduling & flags
    parser.add_argument("--dry-run", action="store_true", help="Do not place real orders")
    parser.add_argument("--paper-cash", type=float, metavar="USD",
                        help="Preview a fresh USD-only portfolio without credentials (requires --dry-run)")
    parser.add_argument("--auto-yes", action="store_true", help="Skip confirmation prompts where applicable")
    parser.add_argument("--force-week", action="store_true", help="Force weekly DCA even if already run this week")
    parser.add_argument("--force-reweight", action="store_true", help="Force recompute target weights now")
    parser.add_argument("--reweight-only", action="store_true", help="Only recompute/print weights; skip trades")
    # Budgets & mins
    parser.add_argument("--annual-budget", type=float, default=ANNUAL_BUDGET_USD_DEFAULT)
    parser.add_argument("--weeks-per-year", type=int, default=WEEKS_PER_YEAR_DEFAULT)
    parser.add_argument("--min-usd", type=float, default=MIN_USD_PER_ORDER_DEFAULT, help="Minimum USD per order")
    parser.add_argument("--include-eth", action="store_true", default=INCLUDE_ETH_DEFAULT, help="Include ETH in universe")
    parser.add_argument("--rebalance-band", type=float, default=REB_BAND_PCT_DEFAULT)
    parser.add_argument("--days", type=int, default=DAYS_HISTORY_DEFAULT, help="History (days) to pull from OHLC")
    parser.add_argument("--log-dir", type=str, default=LOG_DIR_DEFAULT)
    parser.add_argument("--ascii", action="store_true", help="Print ASCII-only (no fancy Unicode) for Windows logs")
    # Maker options
    parser.add_argument("--maker-mode", action="store_true", help="Use LIMIT post-only (maker) for rebalance sells and weekly buys")
    parser.add_argument("--passive-bps", type=float, default=MAKER_PASSIVE_BPS_DEFAULT, help="Passive distance from bid/ask in basis points")
    parser.add_argument("--maker-timeout", type=int, default=MAKER_TIMEOUT_SEC_DEFAULT, help="Seconds to wait for maker fills before moving on (0 = don't wait)")
    parser.add_argument("--maker-fallback", type=str, default=MAKER_FALLBACK_DEFAULT, choices=["none","market"], help="Legacy compatibility option. Automatic fallback is unimplemented.")
    # Buckets
    parser.add_argument("--bucket-threshold", type=float, default=None, help="Override bucket release threshold (defaults to 1.5× min)")
    parser.add_argument("--bucket-max-weeks", type=int, default=4, help="Max weeks to keep accruing before decision")
    parser.add_argument("--bucket-fire-on-max", action="store_true", help="If true, fire bucket at max-weeks if >= min")
    # Universe choices
    parser.add_argument("--meme-coin", type=str, default="WIF",
                    choices=["WIF", "DOGE"], help="Choose the MEME allocation coin")
    parser.add_argument("--spec-coin", type=str, default=None,
                    help="Optional speculative infra coin, e.g., 'ARB','TAO','OP','TIA2'")

    args = parser.parse_args()
    if args.paper_cash is not None and (
        not args.dry_run or not math.isfinite(args.paper_cash) or args.paper_cash < 0
    ):
        parser.error("--paper-cash requires --dry-run and a finite, nonnegative USD amount")

    global RUNTIME_MEME, RUNTIME_SPEC
    RUNTIME_MEME = args.meme_coin
    RUNTIME_SPEC = args.spec_coin

    if not args.dry_run:
        os.makedirs(args.log_dir, exist_ok=True)
    st = {} if args.paper_cash is not None else load_state()

    def persist_state():
        if not args.dry_run:
            save_state(st)
    wk_key = iso_week_key()
    mo_key = month_key()
    month_text = month_readable()

    # ===== Desired universe from tiers + flags =====
    tier1 = ["BTC", "SOL", "LINK"]                 # ~55–65%
    tier2 = ["ETH", "INJ", "TIA", "XRP"]                  # ~20–25%
    tier3_base = ["PYTH"]                          # high convexity core
    meme_coin = args.meme_coin                     # "WIF" or "DOGE"
    spec_coin = [args.spec_coin] if args.spec_coin else []

    desired = tier1 + tier2 + tier3_base + [meme_coin] + spec_coin

    # Respect --include-eth
    if not args.include_eth and "ETH" in desired:
        desired = [d for d in desired if d != "ETH"]

    # Build USD pairs dynamically; fall back to minimal PAIRS if necessary
    pairs_dynamic = build_pairs_dynamic_from_assetpairs(desired)
    pairs = pairs_dynamic if pairs_dynamic else {t: PAIRS[t] for t in desired if t in PAIRS}
    if not pairs:
        raise RuntimeError("No USD pairs resolved for requested universe (dynamic + fallback both empty).")

    # ========== MONTHLY STEP (ALWAYS CHECK FIRST) ==========

    # Use the dynamic 'pairs' we just built above
    # (already filtered for --include-eth when we created 'desired')

    # Force flag must always recompute (no skip path)
    if args.force_reweight:
        print_ascii("[INFO] Force reweight requested — recomputing S4 weights now...", force_ascii=args.ascii)
        px_m = build_monthly_closes_from_kraken(pairs, include_eth=args.include_eth, days=args.days)
        w, diags = compute_s4_weights_for_latest_month(px_m, include_eth=args.include_eth)
        st["current_weights"] = w
        st["last_reweight_month"] = mo_key
        st["last_diags"] = diags
        print_ascii(f"[INFO] New S4 weights for {month_text}: invest {sum(w.values()):.2%}, cash {1-sum(w.values()):.2%}", force_ascii=args.ascii)
        persist_state()
        did_reweight = True
    elif st.get("last_reweight_month") != mo_key:
        print_ascii("[INFO] Building monthly prices from Kraken OHLC & computing S4 weights...", force_ascii=args.ascii)
        px_m = build_monthly_closes_from_kraken(pairs, include_eth=args.include_eth, days=args.days)
        if len(px_m.index) < max(LOOKBACKS) + 2:
            print_ascii(f"[WARN] Only {len(px_m.index)} monthly points available; S4 may fallback due to limited history.", force_ascii=True)
        w, diags = compute_s4_weights_for_latest_month(px_m, include_eth=args.include_eth)
        st["current_weights"] = w
        st["last_reweight_month"] = mo_key
        st["last_diags"] = diags
        print_ascii(f"[INFO] New S4 weights for {month_text}: invest {sum(w.values()):.2%}, cash {1-sum(w.values()):.2%}", force_ascii=args.ascii)
        persist_state()
        did_reweight = True
    else:
        print_ascii(f"[INFO] Monthly rebalance skipped — already computed for {mo_key}. Use --force-reweight to run again.", force_ascii=args.ascii)
        w = st.get("current_weights", {})
        diags = st.get("last_diags", {})
        if not w:
            print_ascii("[WARN] No cached weights; computing now.", force_ascii=True)
            px_m = build_monthly_closes_from_kraken(pairs, include_eth=args.include_eth, days=args.days)
            w, diags = compute_s4_weights_for_latest_month(px_m, include_eth=args.include_eth)
            st["current_weights"] = w
            st["last_reweight_month"] = mo_key
            st["last_diags"] = diags
            persist_state()
        did_reweight = False
    # Snapshot live weights & patch notes (best effort)
    api = None
    curr_w = dict.fromkeys(w, 0.0)
    if args.paper_cash is None:
        try:
            api = load_api()
            total, coin_usd, _ = compute_live_portfolio(api, pairs, args.include_eth)
            curr_w = {c: coin_usd.get(c, 0.0) / total if total > 0 else 0.0 for c in w}
        except Exception as e:
            print_ascii(f"[WARN] Live balances unavailable ({e}); assuming current weights = 0 for delta preview.", force_ascii=True)

    print_weight_delta_report(month_text, curr_w, w, ascii_only=args.ascii)
    notes_text, groups = build_patch_notes(month_text, curr_w, w, st.get("last_diags", {}), band_pct=args.rebalance_band)
    print_ascii("\n" + notes_text + "\n", force_ascii=args.ascii)

    # Logs
    now = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(args.log_dir, f"{mo_key}_{now}")
    if not args.dry_run:
        try:
            with open(base + "_weights.json", "w") as f:
                json.dump(w, f, indent=2)
            with open(base + "_deltas.json", "w") as f:
                json.dump(weight_delta_dict(curr_w, w), f, indent=2)
            with open(base + "_patch_notes.txt", "w", encoding="utf-8") as f:
                f.write(notes_text)
        except Exception as e:
            print_ascii(f"[WARN] Could not write logs: {e}", force_ascii=True)

    # Monthly rebalance before weekly buys (reweight-only short-circuit)
    if args.reweight_only:
        st["last_run_week"] = wk_key  # mark for idempotence if desired
        persist_state()
        print_ascii("[DONE] Reweight-only run finished.", force_ascii=True)
        return

    if api is None and args.paper_cash is None:
        api = load_api()

    # Rebalance once per month unless forced
    if did_reweight:
        try:
            run_monthly_rebalance(api=api,
                                  auto_yes=args.auto_yes,
                                  pairs=pairs,
                                  weights=w,
                                  include_eth=args.include_eth,
                                  min_usd=args.min_usd,
                                  band_pct=args.rebalance_band,
                                  maker_mode=args.maker_mode,
                                  passive_bps=args.passive_bps,
                                  maker_timeout_sec=args.maker_timeout,
                                  maker_fallback=args.maker_fallback,
                                  dry_run=args.dry_run,
                                  paper_cash=args.paper_cash)
        except Exception as e:
            print_ascii(f"[WARN] Monthly rebalance failed/skipped: {e}", force_ascii=True)

    # ========== MONTH-START BUCKET FLUSH (optional convenience) ==========
    try:
        # If this is the first weekly run of a new month, flush any bucket >= min (even if < threshold)
        if st.get("last_run_month") != mo_key:
            st_buckets = st.get('weekly_buckets', {})
            flushed = []
            if st_buckets:
                if args.maker_mode:
                    book = fetch_ticker_book(pairs)
                else:
                    prices = fetch_tickers_usd(pairs)
                    if not prices:
                        raise RuntimeError("Ticker fetch returned empty; check Kraken public API")

                for coin, info in list(st_buckets.items()):
                    amt = float(info.get('usd', 0.0) or 0.0)
                    if amt >= args.min_usd:
                        pair = pairs.get(coin)
                        if not pair:
                            continue

                        # Log the month-start flush with scoped variables
                        print_ascii(f"[BUCKET] Flush month-start {coin}: ${amt:.2f}", force_ascii=True)

                        if args.dry_run:
                            mode = 'maker' if args.maker_mode else 'market'
                            print_ascii(f"[DRY RUN] FLUSH (month-start) {coin} ({pair}) ${amt:.2f} [{mode}]", force_ascii=True)
                        else:
                            if args.maker_mode:
                                px = maker_prices(book, args.passive_bps, 'buy', coin)
                                units = round(amt / px, ROUND_UNITS)
                                print_ascii(f"[INFO] FLUSH (month-start, maker) {coin} {units} @ {px:.8f}", force_ascii=True)
                                res = place_limit_post_only_buy(api, pair, units, px)
                            else:
                                print_ascii(f"[INFO] FLUSH (month-start, market) {coin} ${amt:.2f}", force_ascii=True)
                                res = place_market_buy_usd(api, pair, amt)
                            print(res)
                            time.sleep(SLEEP_BETWEEN_ORDERS_SEC)

                        # reset the bucket after a successful flush
                        st_buckets[coin] = {'usd': 0.0, 'weeks': 0}
                        flushed.append((coin, amt))

            st['weekly_buckets'] = st_buckets
            st['last_run_month'] = mo_key
            persist_state()
            if flushed:
                print_ascii('[INFO] Month-start bucket flush executed for: ' +
                            ', '.join([f"{c} ${a:.2f}" for c, a in flushed]),
                            force_ascii=True)
    except Exception as e:
        print_ascii(f"[WARN] Month-start flush skipped: {e}", force_ascii=True)

    # ========== WEEKLY GATE (AFTER monthly step) ==========
    if (not args.force_week) and st.get("last_run_week") == wk_key:
        print_ascii(f"[INFO] Already executed weekly DCA for {wk_key} — exiting.", force_ascii=args.ascii)
        return

    # Weekly DCA buys
    weekly_budget = max(0.0, args.annual_budget / float(args.weeks_per_year))
    to_spend_map = {coin: weekly_budget * wt for coin, wt in w.items() if wt > 0}
    print_ascii(f"\n[INFO] Weekly budget: ${weekly_budget:.2f}", force_ascii=True)
    for c, usd in sorted(to_spend_map.items(), key=lambda kv: kv[1], reverse=True):
        print_ascii(f"  - {c}: ${usd:.2f}", force_ascii=True)

    try:
        if args.maker_mode:
            book = fetch_ticker_book(pairs)
        else:
            prices = fetch_tickers_usd(pairs)
            if not prices:
                raise RuntimeError("Ticker fetch returned empty; check Kraken public API")

        # Bucket state & thresholds
        buckets = st.get("weekly_buckets", {})
        threshold = float(args.bucket_threshold) if args.bucket_threshold is not None else (1.5 * args.min_usd)
        quarter_min = 0.25 * args.min_usd

        spent = 0.0
        for coin, usd in sorted(to_spend_map.items(), key=lambda kv: kv[1], reverse=True):
            usd_amt = round(usd, ROUND_USD)

            # If weekly allotment itself is >= threshold, buy now (no bucket)
            if usd_amt >= threshold:
                if usd_amt < args.min_usd:
                    print_ascii(f"[SKIP] {coin}: weekly ${usd_amt:.2f} < min ${args.min_usd:.2f}", force_ascii=True)
                    continue
                pair = pairs[coin]
                if args.dry_run:
                    mode = "maker" if args.maker_mode else "market"
                    print_ascii(f"[DRY RUN] BUY {coin} ({pair}) ${usd_amt:.2f} [{mode}]", force_ascii=True)
                else:
                    try:
                        if args.maker_mode:
                            px = maker_prices(book, args.passive_bps, "buy", coin)
                            units = round(usd_amt / px, ROUND_UNITS)
                            print_ascii(f"[INFO] BUY (maker) {coin} {units} @ {px:.8f}", force_ascii=True)
                            res = place_limit_post_only_buy(api, pair, units, px)
                        else:
                            print_ascii(f"[INFO] BUY (market) {coin} ${usd_amt:.2f}", force_ascii=True)
                            res = place_market_buy_usd(api, pair, usd_amt)
                        print_ascii(str(res), force_ascii=True)
                        spent += usd_amt
                        time.sleep(SLEEP_BETWEEN_ORDERS_SEC)
                    except Exception as e:
                        print_ascii(f"[WARN] Weekly buy for {coin} skipped: {e}", force_ascii=True)
                continue  # no bucket touch

            # If weekly < 0.25 * min, do not bucketize; print notice
            if usd_amt < quarter_min:
                print_ascii(f"[NOTICE] {coin}: weekly ${usd_amt:.2f} < 0.25×min (${quarter_min:.2f}); skipping (would not reach min by {args.bucket_max_weeks} weeks).", force_ascii=True)
                continue

            # Otherwise bucketize
            b = buckets.get(coin, {"usd": 0.0, "weeks": 0})
            prev_usd = float(b.get("usd", 0.0))
            prev_weeks = int(b.get("weeks", 0))
            b["usd"] = round(prev_usd + usd_amt, ROUND_USD)
            b["weeks"] = prev_weeks + 1
            try:
                print_ascii(f"[BUCKET] Accrue {coin}: +${usd_amt:.2f} -> bucket=${b['usd']:.2f} (week_count {b['weeks']})", force_ascii=True)
            except Exception:
                pass

            if b["usd"] >= threshold and b["usd"] >= args.min_usd:
                # Fire bucket buy
                try:
                    print_ascii(f"[BUCKET] Fire {coin}: bucket=${b['usd']:.2f} after {b['weeks']} week(s) (threshold=${threshold:.2f}, min=${args.min_usd:.2f})", force_ascii=True)
                except Exception:
                    pass

                pair = pairs[coin]
                buy_usd = b["usd"]
                if args.dry_run:
                    mode = "maker" if args.maker_mode else "market"
                    print_ascii(f"[DRY RUN] BUY (bucket) {coin} ({pair}) ${buy_usd:.2f} [{mode}] after {b['weeks']} week(s)", force_ascii=True)
                else:
                    if args.maker_mode:
                        px = maker_prices(book, args.passive_bps, "buy", coin)
                        units = round(buy_usd / px, ROUND_UNITS)
                        print_ascii(f"[INFO] BUY (bucket, maker) {coin} {units} @ {px:.8f}", force_ascii=True)
                        res = place_limit_post_only_buy(api, pair, units, px)
                    else:
                        print_ascii(f"[INFO] BUY (bucket, market) {coin} ${buy_usd:.2f}", force_ascii=True)
                        res = place_market_buy_usd(api, pair, buy_usd)
                    print_ascii(str(res), force_ascii=True)
                    spent += buy_usd
                    time.sleep(SLEEP_BETWEEN_ORDERS_SEC)
                b = {"usd": 0.0, "weeks": 0}

            elif b['weeks'] >= args.bucket_max_weeks:
                # Max-weeks reached
                try:
                    print_ascii(f"[BUCKET] Max-weeks reached for {coin}: bucket=${b['usd']:.2f}, weeks={b['weeks']} (threshold=${threshold:.2f}, min=${args.min_usd:.2f})", force_ascii=True)
                except Exception:
                    pass

                if args.bucket_fire_on_max and b["usd"] >= args.min_usd:
                    pair = pairs[coin]
                    buy_usd = b["usd"]
                    if args.dry_run:
                        mode = "maker" if args.maker_mode else "market"
                        print_ascii(f"[DRY RUN] BUY (bucket MAX-WEEKS) {coin} ({pair}) ${buy_usd:.2f} [{mode}] at week {b['weeks']}", force_ascii=True)
                    else:
                        if args.maker_mode:
                            px = maker_prices(book, args.passive_bps, "buy", coin)
                            units = round(buy_usd / px, ROUND_UNITS)
                            print_ascii(f"[INFO] BUY (bucket MAX-WEEKS, maker) {coin} {units} @ {px:.8f}", force_ascii=True)
                            res = place_limit_post_only_buy(api, pair, units, px)
                        else:
                            print_ascii(f"[INFO] BUY (bucket MAX-WEEKS, market) {coin} ${buy_usd:.2f}", force_ascii=True)
                            res = place_market_buy_usd(api, pair, buy_usd)
                        print_ascii(str(res), force_ascii=True)
                        spent += buy_usd
                        time.sleep(SLEEP_BETWEEN_ORDERS_SEC)
                    b = {"usd": 0.0, "weeks": 0}
                else:
                    msg = f"[NOTICE] {coin}: bucket ${b['usd']:.2f} after {b['weeks']} weeks is "
                    if b["usd"] < args.min_usd:
                        msg += f"< min ${args.min_usd:.2f}; keeping bucket."
                    else:
                        msg += "below fire threshold; keeping bucket."
                    print_ascii(msg, force_ascii=True)

            buckets[coin] = b

        # Save buckets
        st["weekly_buckets"] = buckets
    except Exception as e:
        print_ascii(f"[WARN] Weekly DCA step failed/skipped: {e}", force_ascii=True)
    finally:
        st["last_run_week"] = wk_key
        persist_state()

        # Defensive: if 'buckets' was never set due to an early exception, fall back
        _b = buckets if 'buckets' in locals() else st.get("weekly_buckets", {})
        print_ascii("\n=== Bucket status (post-weekly) ===", force_ascii=True)
        for c in sorted(_b.keys()):
            info = _b[c]
            print_ascii(f"  - {c}: bucket=${info.get('usd',0.0):.2f}, weeks_waited={int(info.get('weeks',0))}", force_ascii=True)


    print_ascii("\n[DONE] Weekly + Monthly flow complete.\n", force_ascii=True)



if __name__ == "__main__":
    main()
