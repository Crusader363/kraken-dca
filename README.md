# Kraken DCA

Kraken DCA is a Python command-line project for recurring purchases on Kraken's USD spot markets. Its multi-asset strategy recalculates portfolio weights monthly and divides a weekly contribution among those targets. A separate, smaller runner buys a fixed USD amount of BTC once per local calendar day.

## Run a preview

From a fresh checkout, create an environment with Python 3.13. The following commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe DCA_BTC_DAILY.py --dry-run --usd 25
.\.venv\Scripts\python.exe dca_final.py --dry-run --paper-cash 1000 --annual-budget 5200 --ascii
```

On macOS or Linux, use `python3.13 -m venv .venv` and `.venv/bin/python` for the remaining commands. The four direct dependencies are NumPy, pandas, Requests, and krakenex. The tests use Python's built-in `unittest`.

The tests and daily dry run work offline after installation. The final command requests public market data and starts in memory with a hypothetical $1,000 in USD and zero crypto holdings. It prints target weights, proposed rebalance trades, and a sample weekly contribution of $100 before the cash allocation. It skips credentials, private endpoints, saved state, and diagnostic files. For an offline demonstration of the same pipeline, the test suite supplies synthetic candles, tickers, and pair metadata.

## Architecture

| Component | Responsibility |
| --- | --- |
| `dca_final.py` | Discovers pairs, builds the monthly price matrix, computes targets, values eligible balances, reviews a monthly rebalance, then processes weekly buys. |
| `DCA_BTC_DAILY.py` | Runs an independent fixed-amount purchase. Defaults to XBT/USD and records the local date after Kraken accepts the order. |
| `Organize_logs.py` | Optional Windows deployment helper. Moves timestamped `dca_YYYYMMDD_HHMMSS` files beside the script into monthly folders. |
| `tests/test_dca.py` | Exercises both entry points and order construction using temporary directories, synthetic balances, and mocked API responses. |

Each trading script runs once per invocation. An external scheduler can call it. There is no background service or database. The multi-asset runner stores monthly targets, diagnostics, weekly markers, and accrued order amounts in `state_s4_auto_reb.json`. The daily runner uses `state_btc_daily.json`. Multi-asset runs can also write target weights, allocation differences, and explanatory notes under `logs/`.

Market data comes from Kraken's public Assets, AssetPairs, OHLC, and Ticker endpoints. BTC and DOGE use Kraken aliases XBT and XDG. If pair discovery yields nothing, the runner tries its BTC, SOL, and LINK fallback map. For account valuation it combines balance suffixes such as `.S`, prices the selected assets at their last trade, and adds USD cash. Other assets and stablecoins are outside that valuation.

## Quantitative allocation

1. **Build the signal window.** The runner drops the current UTC day's unfinished candle, aligns the remaining daily closes, fills gaps forward and backward, and takes the last observation in each calendar month. It treats the newest monthly row as the decision month and ends the signal one row earlier. If the newest available row is already a completed month, the signal still lags it by one row.
2. **Score momentum.** For each asset, the score is `(0.30 × R3 + 0.30 × R6 + 0.40 × R12) / σ6`. Each return compares the signal close with the close 3, 6, or 12 months earlier. The denominator is the sample standard deviation of up to six monthly returns. Missing horizons drop out with their original weights. Assets need at least one usable return horizon and positive, finite volatility.
3. **Size the positions.** A softmax with coefficient 1.2 converts scores to positive relative weights. The runner applies the tier multipliers below, normalizes, divides by recent asset volatility, and normalizes again. The resulting mix contributes 75% of the preliminary allocation. A normalized static prior contributes 25%.
4. **Choose exposure.** With at least two scored assets, the runner estimates annualized portfolio volatility as `sqrt(12 × wᵀΣw)` using up to six monthly returns. It divides a 45% target by that estimate and limits invested exposure to 60–100% before the momentum gate and position caps. A single scored asset skips covariance scaling.
5. **Apply caps and retain cash.** A nonpositive 12-month BTC return limits gross exposure to 70% when that return is available. BTC has a 60% position cap and each other asset has a 40% cap. The algorithm redistributes excess among eligible positions with room and leaves any residual in USD. With no usable score, it assigns up to 60% to BTC if present, otherwise up to 40% to the first available asset.

| Eligible assets | Tier multiplier | Relative prior units |
| --- | ---: | --- |
| BTC, SOL, LINK | 1.5 | 200, 120, 80 |
| ETH (opt-in), INJ, TIA, XRP | 1.0 | 50, 40, 40, 60 |
| PYTH, one of WIF or DOGE, optional speculative symbol | 0.6 | 20 each for PYTH, WIF, and DOGE. An unlisted symbol starts at zero prior. |

WIF is the default choice. Multipliers and priors express a strategy preference. Realized weights depend on available pairs, data, and caps.

## Execution and risk controls

- **Monthly rebalance.** Only assets in the target map are considered. The default tolerance is 20% *of each target*. For a 10% target, a move to 8% or 12% reaches the band boundary. A trade must also reach twice the configured minimum order value. Qualifying sells go first, followed by buys. The monthly confirmation prompt covers this rebalance only. Declining it still allows weekly or bucket purchases.
- **Weekly purchases.** The annual budget divided by the configured number of weeks (default 52) sets the contribution. Each order receives its target fraction of that amount. With default thresholds, allocations at least 1.5 times the order minimum buy immediately. Amounts below one quarter of the minimum are skipped. Intermediate amounts accrue in a per-asset bucket until it reaches the release threshold. At month change, eligible buckets at or above the minimum can flush before the weekly gate. `--bucket-fire-on-max` also allows release at the week limit if the minimum is met.
- **Order types.** Market buys send USD volume using Kraken's `viqc` flag. Market sells use base units. In maker mode, post-only limits price buys below the bid and sells above the ask by a configurable offset. A maker timeout sleeps after submitted rebalance sells. The code does not verify fills, cancel outstanding orders, or implement the market fallback.
- **Repeat runs.** Local calendar-month, ISO-week, and daily markers suppress ordinary repeats. Monthly weights are saved before the rebalance. The weekly marker is saved even after some failures. State files have no locking or transactional order reconciliation. A crash, concurrent run, lost state, or force flag can lead to repeated or missed trades.

## Configuration

Use `python dca_final.py --help` and `python DCA_BTC_DAILY.py --help` inside the environment for the full interface. Common choices include `--annual-budget`, `--min-usd`, `--include-eth`, `--meme-coin`, `--spec-coin`, and `--maker-mode`. The daily runner accepts `--usd` and `--pair`. The two runners have independent budgets and state.

For authenticated use, copy `kraken.key.example` to a **new private file** named `kraken.key` beside the scripts. Replace the first line with the key and the second with its secret. To keep this file outside the checkout, set the environment variable `KRAKEN_KEY_FILE` to its absolute path. Limit file access to the account that runs the scripts. Account previews read balances. Live execution also requires order submission permission. Neither workflow uses withdrawals. Both scripts can submit real orders when invoked without `--dry-run`. Weekly buys, bucket flushes, and daily orders have no interactive confirmation.

Using `--dry-run` alone on the multi-asset runner previews the configured account using its existing state. Adding `--paper-cash` selects the credential-free preview. Dry runs do not advance scheduling markers. An ordinary `--reweight-only` invocation updates state and marks the current week processed.

The public repository uses an explicit file allowlist in `.gitignore`. Local keys, launchers, account state, market data exports, logs, and development environments stay outside version control. Console output from authenticated runs may contain holdings or order identifiers.

## Limitations and financial risk

Short price histories and gap filling can distort momentum and covariance estimates. The volatility target and allocation caps apply to model weights. Actual holdings can diverge through price moves, missing quotes, illiquid assets, exchange minimums, fees, slippage, or unfilled orders. The runner uses fixed rounding and does not validate every pair's tick size, available spending balance, or sellable quantity. Merging earn or staking balances can include units unavailable for immediate sale. The annual budget sizes contributions. Rebalances can generate additional turnover.

This is a personal software project for educational use. Crypto trading can result in loss of the entire amount invested. The repository contains no verified backtest or live performance record and provides no investment advice.
