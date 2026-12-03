#!/usr/bin/env python3
"""
dca_btc_daily.py — Simple Daily BTC DCA on Kraken

- Buys BTC with a fixed USD amount once per day (idempotent via state file)
- Uses Kraken private AddOrder with oflags=viqc so "volume" is USD spent
- Supports --dry-run and --force
"""

import os
import json
import argparse
import datetime as dt
import time

import krakenex

# ---- Defaults (edit if you want) ----
PAIR_DEFAULT = "XBTUSD"          # Kraken BTC/USD altname
USD_PER_DAY_DEFAULT = 20.00      # how much USD to spend daily
ROUND_USD = 2

# Paths (same folder as this script)
HERE = os.path.dirname(os.path.abspath(__file__))
STATE_PATH = os.path.join(HERE, "state_btc_daily.json")
KRAKEN_KEY_PATH = os.path.join(HERE, "kraken.key")

SLEEP_BETWEEN_ORDERS_SEC = 1.2


def load_state() -> dict:
    if not os.path.exists(STATE_PATH):
        return {}
    try:
        with open(STATE_PATH, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(st: dict) -> None:
    with open(STATE_PATH, "w") as f:
        json.dump(st, f, indent=2)


def today_key(local_tz: dt.tzinfo | None = None) -> str:
    # Use local time (OS) by default
    now = dt.datetime.now(local_tz)
    return now.strftime("%Y-%m-%d")


def load_api() -> krakenex.API:
    api = krakenex.API()
    api.load_key(KRAKEN_KEY_PATH)
    return api


def place_market_buy_usd(api: krakenex.API, pair: str, usd_amount: float):
    """
    Market buy where volume is QUOTE currency (USD) using oflags=viqc.
    """
    order = {
        "pair": pair,
        "type": "buy",
        "ordertype": "market",
        "volume": f"{usd_amount:.{ROUND_USD}f}",
        "oflags": "viqc",
    }
    res = api.query_private("AddOrder", order)
    if res.get("error"):
        raise RuntimeError(res["error"])
    return res["result"]


def main():
    p = argparse.ArgumentParser(description="Daily BTC DCA (Kraken) — simplest possible")
    p.add_argument("--usd", type=float, default=USD_PER_DAY_DEFAULT, help="USD to spend per day")
    p.add_argument("--pair", type=str, default=PAIR_DEFAULT, help="Kraken pair altname (e.g., XBTUSD)")
    p.add_argument("--dry-run", action="store_true", help="Print what would happen, do not place an order")
    p.add_argument("--force", action="store_true", help="Ignore daily idempotence (run even if already ran today)")
    args = p.parse_args()

    usd_amt = round(max(0.0, args.usd), ROUND_USD)
    if usd_amt <= 0:
        raise SystemExit("USD amount must be > 0.")

    st = load_state()
    k = today_key()

    if (not args.force) and st.get("last_run_day") == k:
        print(f"[INFO] Already executed BTC DCA for {k}. Exiting.")
        return

    print(f"[INFO] Daily BTC DCA for {k}: BUY BTC for ${usd_amt:.2f} on {args.pair}")

    if args.dry_run:
        print("[DRY RUN] No order placed.")
        # Still mark as done? Usually no — keep it unmarked.
        return

    api = load_api()
    res = place_market_buy_usd(api, args.pair, usd_amt)
    print("[OK] Order submitted:", res)

    time.sleep(SLEEP_BETWEEN_ORDERS_SEC)

    st["last_run_day"] = k
    st["last_usd"] = usd_amt
    st["last_pair"] = args.pair
    save_state(st)

    print("[DONE]")


if __name__ == "__main__":
    main()