import unittest
from collections import Counter
from itertools import combinations
from unittest.mock import patch

import numpy as np

import lotto_audit as audit
import lotto_backtest as backtest


class DrawApiTest(unittest.TestCase):
    def test_latest_draw_and_prizes_share_the_same_response(self):
        item = {
            "ltEpsd": "101", "ltRflYmd": "20041106", "bnsWnNo": 41,
            **{f"tm{i}WnNo": 7 - i for i in range(1, 7)},
            **{f"rnk{i}WnAmt": f"{(6-i)*5000:,}" for i in range(1, 6)},
        }
        session = backtest._LT645_SESSION
        self.assertIn("Chrome/", session.headers["User-Agent"])
        self.assertEqual(session.headers["X-Requested-With"], "XMLHttpRequest")
        self.assertEqual(session.headers["Referer"], "https://www.dhlottery.co.kr/lt645/result")
        with patch.dict(backtest._LT645_CACHE, clear=True), patch.object(session, "get") as get:
            get.return_value.json.return_value = {"data": {"list": [item]}}
            self.assertEqual(backtest.get_latest_draw_no(), 101)
            rows = backtest.fetch_draws_by_list([101], sleep_sec=0)
            self.assertEqual(list(rows.columns), backtest.CSV_COLS)
            self.assertEqual(rows.iloc[0].tolist(), [101, "2004-11-06", 1, 2, 3, 4, 5, 6, 41])
            prizes, actual = backtest.fetch_draw_prizes(101)
            self.assertTrue(actual)
            self.assertEqual(list(prizes.values()), [25000, 20000, 15000, 10000, 5000])
            get.assert_called_once_with(
                "https://www.dhlottery.co.kr/lt645/selectPstLt645Info.do", params=None, timeout=10
            )

    def test_specific_draw_does_not_accept_a_different_draw(self):
        with patch.dict(backtest._LT645_CACHE, clear=True), patch.object(backtest._LT645_SESSION, "get") as get:
            get.return_value.json.return_value = {"data": {"list": [{"ltEpsd": 100}]}}
            self.assertTrue(backtest.fetch_draws_by_list([99], sleep_sec=0).empty)
            self.assertEqual(get.call_args.kwargs["params"], {"srchLtEpsd": 99})
            self.assertNotIn(99, backtest._LT645_CACHE)


class PortfolioTest(unittest.TestCase):
    def test_single_game_and_identical_games(self):
        ticket = [1, 2, 3, 4, 5, 6]
        single = audit.exact_rates([ticket])
        np.testing.assert_allclose(single, audit.random_rates(1))
        self.assertEqual(single, (194130 / audit.TOTAL,) * 3)
        self.assertEqual(audit.exact_rates([ticket] * 2), single)

    def test_disjoint_games_can_win_together(self):
        games = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]
        # 두 게임에서 각각 3개씩 택하는 20 × 20가지 추첨은 양쪽 모두 5등이다.
        self.assertEqual(audit.exact_rates(games)[0], (2 * audit.WIN - 400) / audit.TOTAL)

    def test_clique_and_cyclic_layout(self):
        small, large = audit.clique_design(), audit.cyclic_design()
        for games in (small, large[:10], large[10:20], large[20:]):
            degrees = Counter(x for g in games for x in g)
            self.assertEqual(Counter(degrees.values()), {1: 30, 2: 15})
        for games in (small, large):
            self.assertTrue(all(len(set(a) & set(b)) <= 1 for a, b in combinations(games, 2)))
        self.assertEqual(Counter(x for g in large for x in g), {n: 4 for n in range(1, 46)})
        # 이 값들은 8,145,060개 추첨 결과를 직접 열거해 별도로 검산했다.
        for games, counts in (
            (small, [1875065, 175485, 114735]),
            (large, [4803325, 340500, 340500]),
            (audit.shared_three_design(), [1237320, 392000, 268025]),
        ):
            np.testing.assert_allclose(audit.exact_rates(games), np.array(counts) / audit.TOTAL)

    def test_invalid_games(self):
        for games in ([], [[0, 1, 2, 3, 4, 5]], [[1, 1, 2, 3, 4, 5]], [[1, 2, 3]]):
            with self.assertRaises(ValueError):
                audit.exact_rates(games)


if __name__ == "__main__":
    unittest.main()
