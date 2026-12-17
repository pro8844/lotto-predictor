import contextlib
from io import StringIO
from itertools import combinations
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import lotto_backtest as bt
from lotto_design import design_rates, exact_rates
from lotto_market import parse_market, read_market, sync_market
from lotto_portfolio import BehaviorFit, BuyerHistory, portfolio
from lotto_scoring import actual_prizes, check_history, read_history
from lotto_validation import run_portfolio_backtest, summarize, write_report
import weekly_notify as weekly


def item_and_row():
    item = {
        "ltEpsd": 1205, "ltRflYmd": "20260103", "bnsWnNo": 2,
        "wholEpsdSumNtslAmt": "132,670,747,000", "rlvtEpsdSumNtslAmt": 66335375027,
        "winType1": 9, "winType2": 1, "winType3": 0,
    }
    nums = [1, 4, 16, 23, 31, 41]
    item.update({f"tm{i}WnNo": x for i, x in enumerate(nums, 1)})
    item.update({f"rnk{i}WnNope": x for i, x in enumerate([10, 97, 3486, 174740, 2915978], 1)})
    item.update({f"rnk{i}WnAmt": x for i, x in enumerate([3226386263, 55436191, 1542545, 50000, 5000], 1)})
    return item, {"drwNo": 1205, "date": "2026-01-03", "nums": nums, "bnusNo": 2}


class MarketTest(unittest.TestCase):
    def test_sales_and_count_validation(self):
        item, row = item_and_row()
        parsed = parse_market(item, row)
        self.assertEqual(parsed["sales_krw"], 132670747000)
        self.assertEqual(parsed["manual1"], 1)
        self.assertIsNone(parse_market(dict(item, winType1=0), row)["manual1"])
        for field, value in (("ltEpsd", 1204), ("bnsWnNo", 4), ("wholEpsdSumNtslAmt", 0),
                             ("rnk1WnNope", -1), ("tm2WnNo", 45)):
            self.assertIsNone(parse_market(dict(item, **{field: value}), row))

    def test_invalid_responses_do_not_pollute_cache(self):
        item, _ = item_and_row()
        with patch.dict(bt._LT645_CACHE, clear=True), patch.object(bt._LT645_SESSION, "get") as get:
            for field, value in (("ltEpsd", 100), ("ltEpsd", None), ("bnsWnNo", 4),
                                 ("tm1WnNo", 0), ("ltRflYmd", "20260230")):
                get.return_value.json.return_value = {"data": {"list": [dict(item, **{field: value})]}}
                self.assertIsNone(bt._fetch_lt645_record(1205))
            self.assertFalse(bt._LT645_CACHE)

    def test_sync_uses_one_response_and_skips_existing(self):
        item, row = item_and_row()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(bt._LT645_CACHE, clear=True), \
                patch.object(bt._LT645_SESSION, "get") as get:
            path, prizes = Path(tmp) / "m.csv", Path(tmp) / "p.csv"
            get.return_value.json.return_value = {"data": {"list": [item]}}
            for _ in range(2):
                sync_market(pd.DataFrame([row]), path, prize_path=prizes)
            self.assertEqual(get.call_count, 1)
            self.assertEqual(len(read_market(path)), 1)
            self.assertEqual(actual_prizes(prizes)[1205]["1등"], 3226386263)
            df = pd.read_csv(prizes)
            df["is_actual"] = False
            df.to_csv(prizes, index=False)
            self.assertFalse(actual_prizes(prizes))
            sync_market(pd.DataFrame([row]), path, prize_path=prizes)
            self.assertTrue(actual_prizes(prizes))
            self.assertEqual(len(read_market(path)), 1)
            self.assertEqual(get.call_count, 1)


class PolicyTest(unittest.TestCase):
    def test_time_order_and_future_information(self):
        h, m = read_history(), read_market()
        target = int(m.drwNo.iloc[-15])
        past = BuyerHistory(h[h.drwNo < target], m[m.drwNo < target]).before(target)
        altered = m.copy()
        altered.loc[altered.drwNo >= target, "manual1"] = 10000
        combined = BuyerHistory(h.iloc[::-1], altered).before(target)
        np.testing.assert_allclose(past.beta, combined.beta)
        self.assertEqual(past.interval, combined.interval)
        self.assertEqual(portfolio(target, 30, past), portfolio(target, 30, combined))
        with self.assertRaises(ValueError):
            check_history(pd.concat([h, h.tail(1)]))
        with self.assertRaises(ValueError):
            check_history(h.drop(5))

    def test_uncertain_model_falls_back_and_active_model_preserves_structure(self):
        disabled = BehaviorFit(300, 220, 0.1, 0.2, (-0.2, 0.01), np.ones(7))
        active = BehaviorFit(300, 220, 0.1, 0.2, (-0.2, -0.01), np.ones(7))
        for n in (10, 30):
            self.assertEqual(portfolio(1245, n, disabled), portfolio(1245, n))
            games = portfolio(1245, n, active)
            self.assertNotEqual(games, portfolio(1245, n))
            self.assertEqual(games, portfolio(1245, n, active))
            self.assertEqual(exact_rates(games), design_rates(n))
            self.assertTrue(all(len(set(a) & set(b)) <= 1 for a, b in combinations(games, 2)))
        with self.assertRaises(ValueError):
            portfolio(1, 20)

    def test_paired_draws_and_missing_prizes(self):
        h, m, p = read_history(), read_market(), actual_prizes()
        del p[int(h.drwNo.iloc[-4])]
        records, panel = run_portfolio_backtest(h, m, p, draws=24, seeds=3, sizes=(10,))
        summary, paired = summarize(records)
        self.assertEqual(len(paired), 24 * 3)
        self.assertTrue((summary.loc[summary.metric == "hit", "draws"] == 24).all())
        self.assertTrue((summary.loc[summary.metric == "roi", "draws"] == 23).all())
        self.assertTrue(summary.loc[summary.metric == "profit", "low_pp"].isna().all())
        self.assertTrue(summary.loc[summary.metric == "hit", "low_pp"].notna().all())
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(StringIO()):
            write_report(records, panel, tmp)
            self.assertTrue((Path(tmp) / "validation.md").exists())

    def test_no_market_or_prizes(self):
        h = read_history().tail(25)
        data, panel = run_portfolio_backtest(h, read_market().iloc[:0], {}, 20, 1, (10,))
        self.assertFalse(panel.before(100000).enabled)
        self.assertFalse(data.enabled.any())
        self.assertTrue(data.roi.isna().all())
        self.assertTrue(summarize(data)[0].query("metric == 'recover'").observed_pct.isna().all())

    def test_weighted_stat_uses_without_replacement_and_decay(self):
        from lotto_algorithms import fit_dirichlet_ising_params
        # 단 한 회에는 어떤 조합이어도 보정 전 39, 보정 후 44다.
        game = [1, 2, 3, 4, 5, 6]
        self.assertAlmostEqual(fit_dirichlet_ising_params([game])[-1], 44)
        self.assertAlmostEqual(fit_dirichlet_ising_params([game, game], decay=0.5)[-1],
                               44 * 1.5 ** 2 / 1.25)

    def test_legacy_non_ml_does_not_fit_trees(self):
        with patch.object(bt, "precompute_rolling_probabilities", side_effect=AssertionError("ML")), \
                patch.object(bt, "load_or_update_prizes_csv", return_value=actual_prizes()):
            summary, *_ = bt.run_multi_seed_backtest(
                read_history().iloc[::-1], seeds=[1, 2], test_draws=3,
                strategies=[(bt.BASELINE_NAME, "random", 0)]
            )
            self.assertEqual(summary.iloc[0]["시드수"], 2)


class WeeklyTest(unittest.TestCase):
    def test_portfolio_only_sends_one_message_without_writes(self):
        draw = int(read_history().drwNo.max()) + 1
        with patch.dict("os.environ", TELEGRAM_BOT_TOKEN="mock", TELEGRAM_CHAT_ID="mock"), \
                patch.object(weekly, "load_recommendation_history", return_value=weekly.load_recommendation_history().iloc[:0]), \
                patch.object(pd.DataFrame, "to_csv", side_effect=AssertionError("write")), \
                patch.object(weekly.requests, "post") as post:
            post.return_value.json.return_value = {"ok": True, "result": {"message_id": 1}}
            with self.assertRaises(ValueError):
                weekly.send_portfolio_only(draw + 1, 30)
            post.assert_not_called()
            weekly.send_portfolio_only(draw, 30)
            post.assert_called_once()
            message = post.call_args.kwargs["json"]["text"]
            self.assertIn(f"{draw}회 추천", message)
            self.assertIn("30게임", message)
            self.assertNotIn("채점", message)
            self.assertLess(len(message), 4096)

    def test_offline_preview_and_old_recommendations(self):
        with patch("requests.Session.request", side_effect=AssertionError("network")), \
                patch.object(pd.DataFrame, "to_csv", side_effect=AssertionError("write")):
            info, grade, cumulative = weekly.run_weekly_pipeline(n_games=30, dry_run=True)
        self.assertEqual(info["strategy_recs"][0]["key"], "portfolio")
        self.assertTrue(all(len(msg) < 4096 for msg in weekly.format_messages(info, grade, cumulative)))

    def test_rerun_migration_and_grading(self):
        history = read_history()
        latest = int(history.drwNo.iloc[-1])
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(weekly, "load_or_update_lotto_csv", return_value=history.iloc[:-1]) as load, \
                patch.object(weekly, "sync_market", return_value=read_market()), \
                patch.object(weekly, "load_or_update_prizes_csv"), \
                patch("requests.Session.request", side_effect=AssertionError("network")):
            path = Path(tmp) / "recs.csv"
            def run():
                return weekly.run_weekly_pipeline(rec_csv=str(path), n_games=30)
            first, _, _ = run()
            other, _, _ = run()
            self.assertEqual(first["strategy_recs"][0]["games"], other["strategy_recs"][0]["games"])
            self.assertFalse(other["strategy_recs"][0]["is_new"])
            self.assertEqual(len(pd.read_csv(path)), 30)
            load.return_value = history
            _, grade, stats = run()
            self.assertEqual(grade["total_cost"], 30000)
            self.assertEqual(stats["total_games"], 30)
            self.assertEqual(len(pd.read_csv(path)), 60)
            # 구버전으로 이미 기록된 회차에는 새 추천을 더하지 않는다.
            old = pd.read_csv(path).tail(10)
            old["strategy"] = "covering_uniform"
            old.to_csv(path, index=False)
            retained, _, _ = run()
            self.assertEqual(retained["next_drw"], latest + 1)
            self.assertEqual(retained["strategy_recs"][0]["key"], "covering_uniform")
            self.assertEqual(len(pd.read_csv(path)), 10)
