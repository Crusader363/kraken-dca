"""Offline checks with synthetic prices, balances and exchange responses."""

import contextlib
import datetime as dt
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import DCA_BTC_DAILY as daily
import Organize_logs as organizer
import dca_final as dca


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.stack = self.enterContext(contextlib.ExitStack())
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.output = self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.stack.enter_context(patch.object(socket.socket, "connect", side_effect=AssertionError("offline")))
        self.stack.enter_context(patch("socket.getaddrinfo", side_effect=AssertionError("offline")))
        self.stack.enter_context(patch.object(dca.time, "sleep"))
        for module, state in [(dca, "portfolio.json"), (daily, "daily.json")]:
            self.stack.enter_context(patch.object(module, "STATE_PATH", self.root / state))
            self.stack.enter_context(patch.object(module, "KRAKEN_KEY_PATH", self.root / "missing.key"))
        self.stack.enter_context(patch.object(dca, "LOG_DIR_DEFAULT", str(self.root / "logs")))
        self.stack.enter_context(patch.object(dca, "RUNTIME_MEME", None))
        self.stack.enter_context(patch.object(dca, "RUNTIME_SPEC", None))
        dca._assets_alt_map_cached.cache_clear()
        self.addCleanup(dca._assets_alt_map_cached.cache_clear)

    def run_cli(self, module, *args):
        with patch.object(sys, "argv", ["dca", *args]):
            module.main()

    def test_private_key_file_selection(self):
        for module in (dca, daily):
            with patch.object(module.krakenex, "API") as api:
                for value, expected in [("", module.KRAKEN_KEY_PATH), ("external.key", "external.key")]:
                    with patch.dict(os.environ, {"KRAKEN_KEY_FILE": value}):
                        module.load_api()
                        api.return_value.load_key.assert_called_with(expected)

    def test_paper_preview_from_public_responses(self):
        # Synthetic daily candles ending yesterday, including a full signal history.
        end = dt.datetime.now(dt.timezone.utc).date()
        rows = []
        for i in range(551):
            day = end - dt.timedelta(days=550 - i)
            stamp = int(dt.datetime.combine(day, dt.time(), dt.timezone.utc).timestamp())
            close = str(100 + 0.1 * i + 2 * np.sin(i / 19))
            rows.append([stamp, close, close, close, close, close, "1", 1])

        def public_response(url, **kwargs):
            endpoint = url.rsplit("/", 1)[-1]
            payloads = {
                "Assets": {"XXBT": {"altname": "XBT"}, "ZUSD": {"altname": "USD"}},
                "AssetPairs": {"XXBTZUSD": {"base": "XXBT", "quote": "ZUSD", "altname": "XBTUSD"}},
                "OHLC": {"XXBTZUSD": rows, "last": rows[-1][0]},
                "Ticker": {"XXBTZUSD": {"b": ["100"], "a": ["102"], "c": ["101"]}},
            }
            response = Mock()
            response.json.return_value = {"error": [], "result": payloads[endpoint]}
            return response

        with patch.object(dca.requests, "get", side_effect=public_response), \
             patch.object(dca, "load_api") as auth, patch.object(dca, "load_state") as state:
            closes = dca.fetch_pair_daily_ohlc_kraken("XBTUSD")
            self.assertEqual(closes.index[-1].date(), end - dt.timedelta(days=1))
            self.run_cli(dca, "--dry-run", "--paper-cash", "1000", "--annual-budget", "5200", "--ascii")
        auth.assert_not_called()
        state.assert_not_called()
        self.assertIn("BUY BTC (XBTUSD) $600.00", self.output.getvalue())
        self.assertIn("[DRY RUN] BUY BTC (XBTUSD) $60.00", self.output.getvalue())
        self.assertNotIn("[WARN] Monthly rebalance failed", self.output.getvalue())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_paper_cash_requires_dry_run(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit), \
             patch.object(dca, "load_api") as auth:
            self.run_cli(dca, "--paper-cash", "1000")
        auth.assert_not_called()

    def test_momentum_and_absolute_gate_ignore_latest_row(self):
        t = np.arange(19)
        prices = pd.DataFrame({
            "BTC": 100 * np.exp(-0.03 * t + 0.01 * np.sin(t)),
            "SOL": 100 * np.exp(0.05 * t + 0.03 * np.cos(t)),
            "LINK": 100 * np.exp(0.02 * t + 0.01 * np.sin(t / 2)),
        }, index=pd.date_range("2020-01-31", periods=len(t), freq="ME"))
        weights, diag = dca.compute_s4_weights_for_latest_month(prices, False)
        returns = [prices.BTC.iloc[-2] / prices.BTC.iloc[-2 - n] - 1 for n in (3, 6, 12)]
        volatility = prices.BTC.pct_change().iloc[-7:-1].std()
        expected = np.dot(returns, [0.3, 0.3, 0.4]) / volatility
        self.assertAlmostEqual(diag["components_now"]["BTC"]["score"], expected)
        self.assertTrue(diag["abs_mom_gate"]["triggered"])
        self.assertAlmostEqual(sum(weights.values()), 0.70)
        for symbol, w in weights.items():
            self.assertGreaterEqual(w, 0)
            self.assertLessEqual(w, 0.60 if symbol == "BTC" else 0.40)
        prices.iloc[-1] *= 1000
        self.assertEqual(weights, dca.compute_s4_weights_for_latest_month(prices, False)[0])

    def test_fallback_and_extreme_momentum_respect_constraints(self):
        dates = pd.date_range("2020-01-31", periods=2, freq="ME")
        for coin, cap in [("BTC", 0.60), ("SOL", 0.40)]:
            prices = pd.DataFrame({coin: [1, 1]}, index=dates)
            self.assertEqual(dca.compute_s4_weights_for_latest_month(prices, False)[0], {coin: cap})
        self.assertEqual(dca._softmax({"a": 10000, "b": -10000}, 1.2), {"a": 1.0, "b": 0.0})

    def test_covariance_scaling_and_exposure_floor(self):
        t = np.arange(20)
        for amplitude in (0.14, 0.40):
            prices = 100 * np.exp(np.cumsum(0.025 + amplitude * (-1) ** t))
            frame = pd.DataFrame({"BTC": prices, "SOL": 2 * prices},
                                 index=pd.date_range("2020-01-31", periods=len(t), freq="ME"))
            weights, diag = dca.compute_s4_weights_for_latest_month(frame, False)
            annual_vol = frame.BTC.pct_change().iloc[-7:-1].std() * np.sqrt(12)
            self.assertGreater(annual_vol, 0.45)
            self.assertFalse(diag["abs_mom_gate"]["triggered"])
            expected = max(0.60, 0.45 / annual_vol)
            self.assertAlmostEqual(diag["gross_scale"], expected)
            self.assertAlmostEqual(sum(weights.values()), expected)

    def test_month_change_flush_precedes_week_gate(self):
        dca.save_state({"last_reweight_month": dca.month_key(), "last_run_week": dca.iso_week_key(),
                        "current_weights": {"BTC": 0.6}, "weekly_buckets": {"BTC": {"usd": 18, "weeks": 2}}})
        api = Mock()
        api.query_private.return_value = {"error": [], "result": {}}
        with patch.object(dca, "load_api", return_value=api), \
             patch.object(dca, "build_pairs_dynamic_from_assetpairs", return_value={"BTC": "XBTUSD"}), \
             patch.object(dca, "compute_live_portfolio", return_value=(100, {}, 100)), \
             patch.object(dca, "fetch_tickers_usd", return_value={"BTC": 100}):
            self.run_cli(dca, "--ascii")
            self.run_cli(dca, "--ascii")
        api.query_private.assert_called_once()
        self.assertEqual(api.query_private.call_args.args[1]["volume"], "18.00")
        self.assertEqual(dca.load_state()["weekly_buckets"]["BTC"]["usd"], 0)

    def test_log_organizer_only_moves_timestamped_files(self):
        matching = self.root / "dca_20200101_120000.log"
        other = self.root / "other.log"
        matching.touch()
        other.touch()
        with patch.object(organizer, "ROOT_FOLDER", self.root):
            organizer.organize_logs()
        self.assertTrue(other.is_file())
        self.assertFalse(matching.exists())
        self.assertTrue((self.root / "DCA Logs January-2020" / matching.name).is_file())

    def test_rebalance_orders_sells_first_and_filters_small_deviations(self):
        api = Mock()
        api.query_private.return_value = {"error": [], "result": {}}
        weights = {"BTC": 0.4, "SOL": 0.3, "LINK": 0.1, "ETH": 0.01}
        pairs = {s: s + "USD" for s in weights}
        book = {s: {"bid": 99, "ask": 101, "last": 100} for s in pairs}
        holdings = {"BTC": 600, "LINK": 95}
        with patch.object(dca, "fetch_ticker_book", return_value=book), \
             patch.object(dca, "compute_live_portfolio", return_value=(1000, holdings, 305)):
            dca.run_monthly_rebalance(api, True, pairs, weights, True, 10, 0.2)
        orders = [call.args[1] for call in api.query_private.call_args_list]
        self.assertEqual([(o["type"], o["pair"], o["volume"]) for o in orders],
                         [("sell", "BTCUSD", "2.00000000"), ("buy", "SOLUSD", "300.00")])
        self.assertEqual(orders[1]["oflags"], "viqc")

    def test_post_only_payload_and_exchange_error(self):
        api = Mock()
        api.query_private.return_value = {"error": [], "result": {}}
        price = dca.maker_prices({"SOL": {"bid": 100, "ask": 101}}, 2, "buy", "SOL")
        dca.place_limit_post_only_buy(api, "SOLUSD", 1.5, price)
        api.query_private.assert_called_once_with("AddOrder", {
            "pair": "SOLUSD", "type": "buy", "ordertype": "limit", "price": "99.9800000000",
            "volume": "1.50000000", "oflags": "post",
        })
        api.query_private.return_value = {"error": ["synthetic rejection"]}
        with self.assertRaises(RuntimeError):
            dca.place_market_buy_usd(api, "SOLUSD", 100)

    def test_account_preview_preserves_buckets_and_live_week_gate(self):
        state = {"last_reweight_month": dca.month_key(), "last_run_month": dca.month_key(),
                 "current_weights": {"BTC": 0.4}, "weekly_buckets": {"BTC": {"usd": 12, "weeks": 1}}}
        dca.save_state(state)
        before = dca.STATE_PATH.read_bytes()
        api = Mock()
        api.query_private.return_value = {"error": [], "result": {}}
        with patch.object(dca, "load_api", return_value=api), \
             patch.object(dca, "build_pairs_dynamic_from_assetpairs", return_value={"BTC": "XBTUSD"}), \
             patch.object(dca, "compute_live_portfolio", return_value=(100, {}, 100)), \
             patch.object(dca, "fetch_tickers_usd", return_value={"BTC": 100}):
            args = ["--annual-budget", "1560", "--min-usd", "15", "--ascii"]
            self.run_cli(dca, "--dry-run", *args)
            self.assertIn("[DRY RUN] BUY (bucket) BTC (XBTUSD) $24.00", self.output.getvalue())
            self.assertEqual(dca.STATE_PATH.read_bytes(), before)
            self.assertFalse((self.root / "logs").exists())
            api.query_private.assert_not_called()
            self.run_cli(dca, *args)
            self.run_cli(dca, *args)
        self.assertEqual(api.query_private.call_count, 1)
        self.assertEqual(api.query_private.call_args.args[1]["volume"], "24.00")
        self.assertEqual(dca.load_state()["weekly_buckets"]["BTC"], {"usd": 0.0, "weeks": 0})

    def test_balance_aliases_and_daily_gate(self):
        api = Mock()
        api.query_private.return_value = {"error": [], "result": {"XXBT": "1", "XXBT.S": "2", "ZUSD": "4"}}
        with patch.object(dca, "_assets_alt_map_cached", return_value={"XXBT": "XBT", "ZUSD": "USD"}):
            self.assertEqual(dca.get_balances_altmerged(api), {"XBT": 3, "USD": 4})
        api.reset_mock()
        api.query_private.return_value = {"error": [], "result": {}}
        with patch.object(daily, "load_api", return_value=api) as auth:
            self.run_cli(daily, "--dry-run", "--usd", "25")
            auth.assert_not_called()
            self.assertFalse(daily.STATE_PATH.exists())
            self.run_cli(daily, "--usd", "25")
            self.run_cli(daily, "--usd", "25")
        api.query_private.assert_called_once_with("AddOrder", {
            "pair": "XBTUSD", "type": "buy", "ordertype": "market", "volume": "25.00", "oflags": "viqc",
        })
        self.assertEqual(json.loads(daily.STATE_PATH.read_text())["last_run_day"], daily.today_key())
