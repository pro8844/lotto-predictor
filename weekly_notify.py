from pathlib import Path
import argparse
import html
import os
import time
import requests
import numpy as np
import pandas as pd

from lotto_algorithms import (
    WEEKLY_STRATEGIES,
    WEEKLY_STRATEGY_ORDER,
    build_anti_popularity_context,
    compute_ac_value,
    fit_dirichlet_ising_params,
    recommend_for_weekly_strategy,
    summarize_portfolio_metrics,
)
from lotto_backtest import (
    FALLBACK_PRIZE_MAP,
    NUM_COLS,
    load_or_update_lotto_csv,
    load_or_update_prizes_csv,
)

from lotto_design import design, exact_rates, random_rates
from lotto_market import read_market, sync_market
from lotto_portfolio import BuyerHistory, portfolio
from lotto_scoring import actual_prizes, check_history, read_history


PORTFOLIO = "portfolio"
PORTFOLIO_META = {
    "badge": "🎯", "name": "통합 조합 설계", "short_name": "통합 설계",
}
DHLOTTERY_MOBILE_URL = "https://m.dhlottery.co.kr"
DHLOTTERY_PC_BUY_URL = "https://ol.dhlottery.co.kr/olotto/game/game645.do"

REC_COLS = [
    "target_drw",
    "strategy",
    "game_no",
    *NUM_COLS,
    "matched",
    "bonus_matched",
    "rank",
    "payout",
]
LEGACY_STRATEGY_KEY = "legacy_ml"
TICKET_PRICE = 1_000


def get_strategy_display_name(strategy_key: str) -> str:
    if strategy_key == PORTFOLIO:
        return PORTFOLIO_META["name"]
    if strategy_key in WEEKLY_STRATEGIES:
        meta = WEEKLY_STRATEGIES[strategy_key]
        return f"{meta['badge']} {meta['name']}"
    if strategy_key == LEGACY_STRATEGY_KEY:
        return "🤖 기존 ML + 통계 필터"
    return strategy_key


def resolve_strategy_keys(strategy_arg: str | None) -> list[str]:
    raw = (strategy_arg or os.environ.get("LOTTO_STRATEGY") or PORTFOLIO).strip().lower()
    if raw == PORTFOLIO:
        return [PORTFOLIO]
    if raw == "all":
        return list(WEEKLY_STRATEGY_ORDER)
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    invalid = [k for k in keys if k not in WEEKLY_STRATEGIES]
    if invalid or not keys:
        valid_str = ", ".join([PORTFOLIO, "all", *WEEKLY_STRATEGY_ORDER])
        raise ValueError(f"지원하지 않는 전략 옵션입니다: {strategy_arg!r} (가능: {valid_str})")
    return list(dict.fromkeys(keys))


def is_draw_prize_actual(drw_no: int, prize_csv: str = "lotto_prizes.csv") -> bool:
    """lotto_prizes.csv에서 해당 회차의 당첨금이 실제 파싱 값인지 확인합니다."""
    path = Path(prize_csv)
    if not path.exists() or path.stat().st_size == 0:
        return False

    df = pd.read_csv(path)
    if "drwNo" not in df.columns or "is_actual" not in df.columns:
        return False

    matched = df[df["drwNo"].astype(int) == int(drw_no)]
    if matched.empty:
        return False

    val = matched.iloc[-1]["is_actual"]
    if isinstance(val, str):
        return val.strip().lower() == "true"
    return bool(val)


def load_recommendation_history(csv_path: str = "recommended_history.csv") -> pd.DataFrame:
    """추천 이력 CSV를 로드합니다. 기존 strategy 컬럼이 없는 구버전 CSV도 자동 호환합니다."""
    path = Path(csv_path)
    if path.exists() and path.stat().st_size > 0:
        df = pd.read_csv(path, dtype={"rank": str})
        df["target_drw"] = df["target_drw"].astype(int)
        if "strategy" not in df.columns:
            df["strategy"] = LEGACY_STRATEGY_KEY
        df["strategy"] = df["strategy"].fillna(LEGACY_STRATEGY_KEY).astype(str)
        df["game_no"] = df["game_no"].astype(int)
        for col in NUM_COLS:
            df[col] = df[col].astype(int)
        df["matched"] = pd.to_numeric(df["matched"], errors="coerce").astype("Int64")

        if "bonus_matched" not in df.columns:
            df["bonus_matched"] = pd.NA
        df["bonus_matched"] = df["bonus_matched"].astype("boolean")

        df["rank"] = df["rank"].fillna("미추첨")

        if "payout" not in df.columns:
            df["payout"] = pd.NA
        df["payout"] = pd.to_numeric(df["payout"], errors="coerce").astype("Int64")
        return df[REC_COLS]

    empty_df = pd.DataFrame(columns=REC_COLS)
    empty_df["matched"] = empty_df["matched"].astype("Int64")
    empty_df["bonus_matched"] = empty_df["bonus_matched"].astype("boolean")
    empty_df["payout"] = empty_df["payout"].astype("Int64")
    return empty_df


def classify_rank(hits: int, bonus_hit: bool) -> str:
    if hits == 6:
        return "1등"
    if hits == 5 and bonus_hit:
        return "2등"
    if hits == 5:
        return "3등"
    if hits == 4:
        return "4등"
    if hits == 3:
        return "5등"
    return "미당첨"


def grade_draw_recommendations(
    rec_df: pd.DataFrame,
    target_drw: int,
    actual_nums: list[int],
    bonus_num: int | None,
    prize_by_drw: dict[int, dict[str, int]],
) -> tuple[pd.DataFrame, dict | None]:
    """공유 당첨금 캐시(prize_by_drw)를 이용해 특정 회차의 전략별 추천 게임을 채점합니다."""
    mask = rec_df["target_drw"] == target_drw
    if not mask.any():
        return rec_df, None

    prize_map = prize_by_drw.get(target_drw, dict(FALLBACK_PRIZE_MAP))
    actual_set = set(actual_nums)
    updated_df = rec_df.copy()

    strategy_order = [*WEEKLY_STRATEGY_ORDER, LEGACY_STRATEGY_KEY]
    present_strats = updated_df.loc[mask, "strategy"].unique().tolist()
    ordered_strats = [s for s in strategy_order if s in present_strats] + [
        s for s in present_strats if s not in strategy_order
    ]

    by_strategy: list[dict] = []
    overall_counts = {"1등": 0, "2등": 0, "3등": 0, "4등": 0, "5등": 0}
    overall_cost = 0
    overall_payout = 0

    for strat_key in ordered_strats:
        s_mask = mask & (updated_df["strategy"] == strat_key)
        game_results = []
        counts = {"1등": 0, "2등": 0, "3등": 0, "4등": 0, "5등": 0}
        strat_payout = 0

        for idx in updated_df[s_mask].sort_values("game_no").index:
            nums = [int(updated_df.loc[idx, col]) for col in NUM_COLS]
            hits = len(set(nums) & actual_set)
            bonus_hit = (bonus_num is not None) and (bonus_num in nums)
            rank = classify_rank(hits, bonus_hit)
            game_payout = int(prize_map.get(rank, 0))

            updated_df.loc[idx, "matched"] = hits
            updated_df.loc[idx, "bonus_matched"] = bonus_hit
            updated_df.loc[idx, "rank"] = rank
            updated_df.loc[idx, "payout"] = game_payout

            if rank in counts:
                counts[rank] += 1
                overall_counts[rank] += 1
            strat_payout += game_payout

            game_results.append(
                {
                    "game_no": int(updated_df.loc[idx, "game_no"]),
                    "nums": nums,
                    "hits": hits,
                    "bonus_hit": bonus_hit,
                    "rank": rank,
                    "payout": game_payout,
                }
            )

        strat_cost = len(game_results) * TICKET_PRICE
        overall_cost += strat_cost
        overall_payout += strat_payout
        by_strategy.append(
            {
                "strategy": strat_key,
                "display_name": get_strategy_display_name(strat_key),
                "games": game_results,
                "counts": counts,
                "total_cost": strat_cost,
                "total_payout": strat_payout,
            }
        )

    grade_info = {
        "drw_no": target_drw,
        "by_strategy": by_strategy,
        "counts": overall_counts,
        "total_cost": overall_cost,
        "total_payout": overall_payout,
        "prize_map": prize_map,
    }
    return updated_df, grade_info


def backfill_ungraded_draws(
    rec_df: pd.DataFrame,
    df_draws: pd.DataFrame,
    prize_by_drw: dict[int, dict[str, int]],
) -> pd.DataFrame:
    """미추첨 상태이거나 payout이 비어 있는 과거 회차를 일괄 채점·보정합니다."""
    if rec_df.empty:
        return rec_df

    draw_lookup = {
        int(row["drwNo"]): (
            row["nums"],
            int(row["bnusNo"]) if pd.notna(row["bnusNo"]) else None,
        )
        for _, row in df_draws.iterrows()
    }

    needs_update_mask = (rec_df["rank"] == "미추첨") | rec_df["payout"].isna()
    target_drws = sorted(rec_df.loc[needs_update_mask, "target_drw"].unique().tolist())

    updated_df = rec_df
    for drw in target_drws:
        if drw in draw_lookup:
            actual_nums, bonus_num = draw_lookup[drw]
            updated_df, _ = grade_draw_recommendations(
                updated_df, drw, actual_nums, bonus_num, prize_by_drw
            )

    return updated_df


def _summarize_graded_slice(graded: pd.DataFrame) -> dict:
    evaluated_draws = int(graded["target_drw"].nunique())
    total_games = int(len(graded))
    total_cost = total_games * TICKET_PRICE
    total_payout = int(graded["payout"].fillna(0).sum())
    total_profit = total_payout - total_cost
    roi_pct = (total_profit / total_cost) * 100.0 if total_cost > 0 else 0.0
    counts = {
        rank: int((graded["rank"] == rank).sum())
        for rank in ("1등", "2등", "3등", "4등", "5등")
    }
    return {
        "evaluated_draws": evaluated_draws,
        "total_games": total_games,
        "total_cost": total_cost,
        "total_payout": total_payout,
        "total_profit": total_profit,
        "roi_pct": roi_pct,
        "counts": counts,
    }


def compute_cumulative_stats(rec_df: pd.DataFrame) -> dict | None:
    """채점 완료 회차의 전체 및 전략별 누적 구매액·당첨금·수익률(%)을 계산합니다."""
    if rec_df.empty:
        return None

    incomplete = rec_df.loc[rec_df["payout"].isna(), "target_drw"]
    graded = rec_df[rec_df["matched"].notna() & (rec_df["rank"] != "미추첨")
                    & ~rec_df.target_drw.isin(incomplete)]
    if graded.empty:
        return None

    overall = _summarize_graded_slice(graded)
    strategy_order = [*WEEKLY_STRATEGY_ORDER, LEGACY_STRATEGY_KEY]
    present = graded["strategy"].unique().tolist()
    ordered = [s for s in strategy_order if s in present] + [
        s for s in present if s not in strategy_order
    ]

    by_strategy = []
    for strat_key in ordered:
        sub = graded[graded["strategy"] == strat_key]
        stat = _summarize_graded_slice(sub)
        stat["strategy"] = strat_key
        stat["display_name"] = get_strategy_display_name(strat_key)
        by_strategy.append(stat)

    overall["by_strategy"] = by_strategy
    return overall


def append_next_recommendations(
    rec_df: pd.DataFrame,
    next_drw: int,
    strategy_key: str,
    games: list[list[int]],
) -> tuple[pd.DataFrame, list[list[int]], bool]:
    """
    (next_drw, strategy_key) 추천이 이미 기록되어 있으면 기존 조합을 유지·반환하고,
    없으면 새 조합을 추가합니다.
    반환값: (갱신된 DataFrame, 최종 확정 조합 목록, 신규 추가 여부)
    """
    if not rec_df.empty:
        existing_mask = (rec_df["target_drw"] == next_drw) & (rec_df["strategy"] == strategy_key)
        if existing_mask.any():
            existing_rows = rec_df.loc[existing_mask].sort_values("game_no")
            existing_games = [
                [int(row[col]) for col in NUM_COLS] for _, row in existing_rows.iterrows()
            ]
            return rec_df, existing_games, False

    new_rows = []
    for game_no, nums in enumerate(games, start=1):
        row = {
            "target_drw": int(next_drw),
            "strategy": strategy_key,
            "game_no": game_no,
        }
        for i, val in enumerate(nums, start=1):
            row[f"num{i}"] = int(val)
        row["matched"] = pd.NA
        row["bonus_matched"] = pd.NA
        row["rank"] = "미추첨"
        row["payout"] = pd.NA
        new_rows.append(row)

    new_df = pd.DataFrame(new_rows, columns=REC_COLS)
    new_df["matched"] = new_df["matched"].astype("Int64")
    new_df["bonus_matched"] = new_df["bonus_matched"].astype("boolean")
    new_df["payout"] = new_df["payout"].astype("Int64")

    if rec_df.empty:
        return new_df, games, True
    return pd.concat([rec_df, new_df], ignore_index=True), games, True


def save_recommendation_history(
    rec_df: pd.DataFrame,
    csv_path: str = "recommended_history.csv",
) -> None:
    order_map = {k: i for i, k in enumerate([*WEEKLY_STRATEGY_ORDER, LEGACY_STRATEGY_KEY])}
    out = rec_df.copy()
    out["_s_ord"] = out["strategy"].map(lambda k: order_map.get(k, 99))
    out = out.sort_values(["target_drw", "_s_ord", "strategy", "game_no"]).drop(columns=["_s_ord"])
    out = out.reset_index(drop=True)
    out.to_csv(csv_path, index=False, encoding="utf-8-sig")


def run_weekly_pipeline(
    history_csv: str = "lotto_history.csv",
    rec_csv: str = "recommended_history.csv",
    prize_csv: str = "lotto_prizes.csv",
    n_games: int = 10,
    strategies: list[str] | None = None,
    dry_run: bool = False,
) -> tuple[dict, dict | None, dict | None]:
    target_strategies = strategies if strategies is not None else [PORTFOLIO]
    use_portfolio = target_strategies == [PORTFOLIO]
    if use_portfolio:
        design(n_games)
    elif PORTFOLIO in target_strategies or not target_strategies or n_games < 1:
        raise ValueError("통합 설계는 단독으로 선택하세요. 게임 수는 양수여야 합니다.")

    # 미리보기에서는 원격 호출과 캐시 갱신을 모두 생략한다.
    if dry_run:
        df_draws = read_history(history_csv)
    else:
        df_draws = check_history(load_or_update_lotto_csv(
            csv_path=history_csv, start_drw=None, initial_window=400,
        ))
    market_path = Path(history_csv).with_name("lotto_market.csv")
    if dry_run or not use_portfolio:
        market = read_market(market_path)
    else:
        market = sync_market(df_draws, market_path, prize_path=prize_csv)
    latest_row = df_draws.iloc[-1]
    latest_drw = int(latest_row["drwNo"])
    latest_date = str(latest_row["date"])
    latest_nums = latest_row["nums"]
    latest_bonus = int(latest_row["bnusNo"]) if pd.notna(latest_row["bnusNo"]) else None
    next_drw = latest_drw + 1

    # 2. 추천 이력 로드 및 당첨금 조회가 필요한 회차 목록 수집
    rec_df = load_recommendation_history(rec_csv)
    available_drws = set(df_draws["drwNo"].astype(int).tolist())
    needed_prize_drws = {latest_drw}
    if not rec_df.empty:
        needs_update_mask = (rec_df["rank"] == "미추첨") | rec_df["payout"].isna()
        ungraded_drws = set(rec_df.loc[needs_update_mask, "target_drw"].astype(int).tolist())
        needed_prize_drws |= (ungraded_drws & available_drws)

    if not dry_run:
        load_or_update_prizes_csv(drw_list=sorted(needed_prize_drws), csv_path=prize_csv)
    prize_by_drw = actual_prizes(prize_csv)
    latest_prizes = prize_by_drw.get(latest_drw, dict(FALLBACK_PRIZE_MAP))
    latest_prizes_actual = latest_drw in prize_by_drw

    # 미확인 금액은 확정하지 않고 다음 주에 다시 확인한다.
    rec_df = backfill_ungraded_draws(rec_df, df_draws, prize_by_drw)
    rec_df, grade_info = grade_draw_recommendations(
        rec_df, latest_drw, latest_nums, latest_bonus, prize_by_drw
    )
    missing_prices = needed_prize_drws - set(prize_by_drw)
    rec_df.loc[rec_df.target_drw.isin(missing_prices), "payout"] = pd.NA
    # 5. 전체 및 전략별 누적 통계 집계
    cumulative_stats = compute_cumulative_stats(rec_df)

    # 이미 전송한 구버전 추천은 같은 회차에 덧붙이거나 덮어쓰지 않는다.
    notice = ""
    existing = rec_df.loc[rec_df.target_drw == next_drw, "strategy"].unique().tolist()
    if use_portfolio and existing and PORTFOLIO not in existing:
        if dry_run:
            notice = "기존 추천을 보존한 통합 설계 미리보기입니다."
        else:
            target_strategies = [k for k in WEEKLY_STRATEGY_ORDER if k in existing]
            if not target_strategies:
                target_strategies = existing
            notice = "이미 저장된 이전 추천을 유지합니다. 통합 설계는 다음 새 회차부터 적용됩니다."
            use_portfolio = False
    if not use_portfolio and PORTFOLIO in existing and not dry_run:
        target_strategies = [PORTFOLIO]
        use_portfolio = True
        notice = "이미 저장된 통합 추천을 유지합니다."

    all_history_draws = df_draws["nums"].tolist()
    all_history_drw_nos = df_draws["drwNo"].astype(int).tolist()
    anti_ctx, chi2_stat = None, None
    if not use_portfolio:
        _, _, _, chi2_stat = fit_dirichlet_ising_params(all_history_draws)
        anti_ctx = build_anti_popularity_context(all_history_draws, all_history_drw_nos, prize_by_drw)

    strategy_recs: list[dict] = []
    for strat_key in target_strategies:
        if strat_key == PORTFOLIO:
            meta = PORTFOLIO_META
            fit = BuyerHistory(df_draws, market).before(next_drw)
            cand_games = [] if strat_key in existing else portfolio(next_drw, n_games, fit)
        elif strat_key in existing:
            meta = WEEKLY_STRATEGIES.get(strat_key, {
                "badge": "📁", "name": strat_key, "short_name": strat_key,
                "headline": "기존 추천 유지", "description": "저장된 추천을 재사용합니다.",
                "best_for": "과거 추천 확인",
            })
            cand_games = []
        else:
            meta = WEEKLY_STRATEGIES[strat_key]
            rng = np.random.default_rng(next_drw * 10_000 + int(meta["seed_offset"]))
            cand_games, _ = recommend_for_weekly_strategy(
                strat_key, n_games, rng, all_history_draws, all_history_drw_nos, prize_by_drw
            )
        rec_df, final_games, is_new = append_next_recommendations(
            rec_df=rec_df,
            next_drw=next_drw,
            strategy_key=strat_key,
            games=cand_games,
        )
        metrics = summarize_portfolio_metrics(
            final_games,
            anti_ctx=anti_ctx,
            chi2_stat=chi2_stat,
        )
        if strat_key == PORTFOLIO:
            if not is_new:
                notice = f"저장된 통합 추천 {len(final_games)}게임을 그대로 유지합니다."
            metrics.update(rates=exact_rates(final_games), random_rates=random_rates(len(final_games)),
                           model_status=fit.status, samples=fit.samples, validation=fit.validation)
        strategy_recs.append(
            {
                "key": strat_key,
                "meta": meta,
                "games": final_games,
                "metrics": metrics,
                "is_new": is_new,
            }
        )

    # 7. 추천 이력 CSV 저장 (dry_run이면 저장 생략)
    if not dry_run:
        save_recommendation_history(rec_df, rec_csv)

    prediction_info = {
        "latest_drw": latest_drw,
        "latest_date": latest_date,
        "latest_nums": latest_nums,
        "latest_bonus": latest_bonus,
        "latest_prizes": latest_prizes,
        "latest_prizes_actual": latest_prizes_actual,
        "next_drw": next_drw,
        "strategy_recs": strategy_recs,
        "notice": notice,
    }
    return prediction_info, grade_info, cumulative_stats


def format_summary_message(
    prediction: dict,
    grade_info: dict | None,
    cumulative_stats: dict | None,
) -> str:
    """1번 메시지: 최신 당첨 번호 + 지난주 전략별 채점 요약 + 누적 통계."""
    latest_str = " ".join(f"{n:02d}" for n in prediction["latest_nums"])
    bonus_str = f"{prediction['latest_bonus']:02d}" if prediction["latest_bonus"] is not None else "없음"
    latest_date = html.escape(str(prediction["latest_date"]))
    p = prediction["latest_prizes"]
    prize_tag = "실제" if prediction["latest_prizes_actual"] else "추정치 포함"

    lines = [
        f"🎱 <b>[로또 6/45] {prediction['latest_drw']}회 채점 &amp; {prediction['next_drw']}회 추천</b>",
        "",
        f"📌 <b>{prediction['latest_drw']}회 당첨 번호</b> ({latest_date})",
        f"👉 <code>{latest_str}</code> + 보너스 <code>{bonus_str}</code>",
        f"💰 1게임당 ({prize_tag}): 1등 {p['1등']:,}원 | 2등 {p['2등']:,}원 | 3등 {p['3등']:,}원",
        "",
        f"📊 <b>지난주 추천 ({prediction['latest_drw']}회) 채점 결과</b>",
    ]

    if not prediction["latest_prizes_actual"]:
        lines.append("실제 당첨금 확인 전입니다. 아래 예상 금액은 확정 누계에서 제외합니다.")
    if prediction.get("notice"):
        lines.insert(1, html.escape(prediction["notice"]))
    if grade_info is None:
        lines.append(f"• 저장된 {prediction['latest_drw']}회차 추천 기록이 없습니다. (이번 회차부터 전략별 자동 기록)")
    else:
        for s_info in grade_info["by_strategy"]:
            c = s_info["counts"]
            rank_summary = f"1등 {c['1등']} | 2등 {c['2등']} | 3등 {c['3등']} | 4등 {c['4등']} | 5등 {c['5등']}"
            lines.append(f"• <b>{html.escape(s_info['display_name'])}</b> ({len(s_info['games'])}게임)")
            lines.append(f"  집계: {rank_summary}")
            lines.append(
                f"  당첨금: <b>{s_info['total_payout']:,}원</b> (구매액 {s_info['total_cost']:,}원)"
            )
            winners = [g for g in s_info["games"] if g["rank"] != "미당첨"]
            for g in winners:
                nums_str = " ".join(f"{n:02d}" for n in g["nums"])
                bonus_note = "+보너스" if g["bonus_hit"] else ""
                lines.append(
                    f"  🎉 {g['game_no']}게임 <code>{nums_str}</code> → "
                    f"{g['hits']}개{bonus_note} / <b>{g['rank']}</b> ({g['payout']:,}원)"
                )

        if len(grade_info["by_strategy"]) > 1:
            lines.append(
                f"• 전체 합계: <b>{grade_info['total_payout']:,}원</b> "
                f"(구매액 {grade_info['total_cost']:,}원)"
            )

    lines.append("")
    if cumulative_stats is None:
        lines.append("📈 <b>누적 채점 통계</b>")
        lines.append("• 아직 채점이 완료된 누적 회차가 없습니다.")
    else:
        cc = cumulative_stats["counts"]
        cum_ranks = f"1등 {cc['1등']} | 2등 {cc['2등']} | 3등 {cc['3등']} | 4등 {cc['4등']} | 5등 {cc['5등']}"
        lines.extend(
            [
                f"📈 <b>누적 채점 통계</b> ({cumulative_stats['evaluated_draws']}회차 / 총 {cumulative_stats['total_games']}게임)",
                f"• 전체 누적: {cum_ranks}",
                f"• 전체 구매액: {cumulative_stats['total_cost']:,}원 | 누적 당첨금: <b>{cumulative_stats['total_payout']:,}원</b>",
                f"• 전체 순손익: <b>{cumulative_stats['total_profit']:+,}원</b> (수익률 <b>{cumulative_stats['roi_pct']:+.2f}%</b>)",
            ]
        )
        if len(cumulative_stats.get("by_strategy", [])) > 1:
            lines.append("• <i>전략별 누적 수익률:</i>")
            for st in cumulative_stats["by_strategy"]:
                lines.append(
                    f"  - {html.escape(st['display_name'])}: "
                    f"<b>{st['roi_pct']:+.2f}%</b> "
                    f"({st['total_payout']:,}원 / {st['total_games']}게임)"
                )

    return "\n".join(lines)


def format_strategy_message(
    next_drw: int,
    strat_rec: dict,
    include_footer: bool = False,
) -> str:
    """개별 전략 추천 메시지: 전략 상세 설명 + 수학 구조 지표 + 10게임 복사 블록."""
    meta = strat_rec["meta"]
    games = strat_rec["games"]
    m = strat_rec["metrics"]
    n_games = len(games)

    title = html.escape(f"{meta['badge']} [{next_drw}회 추천] {meta['name']}")
    if strat_rec["key"] == PORTFOLIO:
        hit, recover, profit = m["rates"]
        layout = "완전그래프" if n_games == 10 else "순환"
        lines = [
            f"<b>{title} · {layout} {n_games}게임</b>",
            f"번호 {m['unique_nums']}/45 · 두 게임 최대 중복 {m['max_overlap']}개",
            f"한 번 이상 당첨 <b>{hit:.3%}</b> · 무작위 평균 {m['random_rates'][0]:.3%}",
            f"원금 이상 {recover:.3%} · 순이익 {profit:.3%}",
            "공정 추첨과 고정 소액 배당 기준의 이론값입니다. 동일 게임 수에서 1등 확률은 같습니다.",
            f"수동 1등 집계 {m['samples']}회 · 순차 검증 {m['validation']}회",
            ("현재 평가 · " if not strat_rec["is_new"] else "") + html.escape(m["model_status"]),
        ]
        for start in range(0, n_games, 5):
            group = games[start:start + 5]
            lines.append(f"\n<b>{start + 1}~{start + len(group)}게임</b>")
            lines.append("<pre>" + "\n".join(" ".join(f"{x:02d}" for x in g) for g in group) + "</pre>")
        return "\n".join(lines)
    headline = html.escape(meta["headline"])
    desc = html.escape(meta["description"])
    best_for = html.escape(meta["best_for"])

    metric_line = (
        f"커버리지 <b>{m['unique_nums']}/45</b> | "
        f"최대중복 <b>{m['max_overlap']}개</b> | "
        f"평균 AC <b>{m['mean_ac']:.1f}</b> | "
        f"32~45 평균 <b>{m['mean_hi32']:.1f}개</b> | "
        f"비인기도 <b>{m['mean_ap_score']:+.2f}</b>"
    )

    lines = [
        f"<b>{title}</b>",
        f"💡 <b>핵심 강점</b>: {headline}",
        f"🧠 <b>전략 설명</b>: {desc}",
        f"👤 <b>추천 대상</b>: {best_for}",
        f"📐 <b>포트폴리오 지표</b>: {metric_line}",
        "",
        f"🎯 <b>{next_drw}회 추천 조합 {n_games}게임 (번호 터치 시 복사)</b>",
    ]

    copy_block_lines = []
    for idx, game in enumerate(games, start=1):
        if n_games > 5 and idx in (1, 6):
            slip_no = 1 if idx == 1 else 2
            slip_end = min(idx + 4, n_games)
            if idx > 1:
                lines.append("")
            lines.append(f"<i>— {slip_no}슬립 ({idx}~{slip_end}게임) —</i>")
        nums_str = " ".join(f"{n:02d}" for n in game)
        ac_val = compute_ac_value(game)
        lines.append(
            f"{idx:2d}게임  <code>{nums_str}</code>  <i>(합 {sum(game)}, AC {ac_val})</i>"
        )
        copy_block_lines.append(f"{idx:2d}) {nums_str}")

    lines.extend(
        [
            "",
            f"📋 <b>{html.escape(meta['short_name'])} {n_games}게임 한 번에 복사</b>",
            "<pre>" + "\n".join(copy_block_lines) + "</pre>",
        ]
    )

    if include_footer:
        lines.extend(
            [
                "",
                "⏰ <i>구매 가능: PC 일 06:00~토 20:00 / 모바일 평일 06:00~24:00 (회차당 최대 5,000원)</i>",
            ]
        )

    return "\n".join(lines)


def format_messages(
    prediction: dict,
    grade_info: dict | None,
    cumulative_stats: dict | None,
) -> list[str]:
    """
    텔레그램 4,096자 제한을 안전하게 준수하면서 가독성을 극대화하도록
    [요약/채점 메시지 1건] + [전략별 추천·설명 메시지 N건] 리스트로 생성합니다.
    """
    messages = [format_summary_message(prediction, grade_info, cumulative_stats)]
    recs = prediction["strategy_recs"]
    for idx, strat_rec in enumerate(recs):
        is_last = idx == (len(recs) - 1)
        messages.append(
            format_strategy_message(
                next_drw=prediction["next_drw"],
                strat_rec=strat_rec,
                include_footer=is_last,
            )
        )
    return messages


def format_message(
    prediction: dict,
    grade_info: dict | None,
    cumulative_stats: dict | None,
) -> str:
    """단일 문자열 포맷 호환용 래퍼."""
    return "\n\n" + ("\n\n" + ("─" * 40) + "\n\n").join(
        format_messages(prediction, grade_info, cumulative_stats)
    )


def send_telegram_messages(messages: list[str], dry_run: bool = False) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if dry_run or not token or not chat_id:
        note = "[드라이런]" if dry_run else "[안내] 텔레그램 환경변수가 없어 콘솔 출력만 수행합니다."
        print(f"{note} (총 {len(messages)}건 메시지)\n")
        for idx, msg in enumerate(messages, start=1):
            print(f"========== 메시지 {idx}/{len(messages)} ({len(msg)}자) ==========")
            print(msg)
            print()
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    buy_keyboard = {
        "inline_keyboard": [
            [
                {"text": "📱 모바일 동행복권 바로가기", "url": DHLOTTERY_MOBILE_URL},
                {"text": "💻 PC 로또 바로구매", "url": DHLOTTERY_PC_BUY_URL},
            ]
        ]
    }

    for idx, text in enumerate(messages):
        payload = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        if idx == len(messages) - 1:
            payload["reply_markup"] = buy_keyboard

        try:
            res = requests.post(url, json=payload, timeout=15)
            res.raise_for_status()
            reply = res.json()
        except (requests.RequestException, ValueError):
            raise RuntimeError("텔레그램 전송 결과를 확인하지 못했습니다.") from None
        if not reply.get("ok") or not reply.get("result", {}).get("message_id"):
            raise RuntimeError("텔레그램에서 메시지 전송을 확인하지 못했습니다.")
        print(f"[완료] 텔레그램 메시지 {idx + 1}/{len(messages)} 전송 성공 ({len(text)}자)")
        if idx < len(messages) - 1:
            time.sleep(0.4)


def send_telegram_message(text: str) -> None:
    """단일 메시지 전송 호환용 래퍼."""
    send_telegram_messages([text])


def send_portfolio_only(draw: int, games: int, dry_run: bool = False) -> None:
    """기존 추천 이력과 주간 채점에 영향을 주지 않고 통합 설계 한 건만 보낸다."""
    info, _, _ = run_weekly_pipeline(n_games=games, strategies=[PORTFOLIO], dry_run=True)
    rec = info["strategy_recs"][0]
    if info["next_drw"] != draw or rec["key"] != PORTFOLIO or len(rec["games"]) != games:
        raise ValueError("요청한 회차 또는 게임 수와 통합 추천이 일치하지 않습니다.")
    if not dry_run and not all(os.environ.get(k) for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")):
        raise RuntimeError("텔레그램 전송 설정이 없습니다.")
    message = format_strategy_message(draw, rec)
    send_telegram_messages([message], dry_run=dry_run)
    if not dry_run:
        print(f"[확인] {draw}회 통합 설계 {games}게임을 텔레그램 한 건으로 전송했습니다.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="로또 6/45 통합 설계 및 기존 전략 자동 채점"
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        help=(
            "portfolio (기본, 단독) | all (이전 3종) | covering_uniform | covering_dirichlet | covering_anti_pop"
        ),
    )
    parser.add_argument(
        "--n-games",
        type=int,
        default=None,
        help="통합은 10 또는 30게임(기본 30), 이전 전략은 각 10게임 기본",
    )
    parser.add_argument(
        "--portfolio-only",
        type=int,
        metavar="DRAW",
        help="로컬 CSV 변경 없이 지정 회차의 통합 추천만 전송",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="CSV 저장 및 텔레그램 전송 없이 콘솔 미리보기만 실행",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.portfolio_only is not None:
        send_portfolio_only(args.portfolio_only, args.n_games if args.n_games is not None else 30, args.dry_run)
        raise SystemExit(0)
    selected_strategies = resolve_strategy_keys(args.strategy)

    prediction, grade_info, cumulative_stats = run_weekly_pipeline(
        history_csv="lotto_history.csv",
        rec_csv="recommended_history.csv",
        prize_csv="lotto_prizes.csv",
        n_games=args.n_games if args.n_games is not None else (30 if selected_strategies == [PORTFOLIO] else 10),
        strategies=selected_strategies,
        dry_run=args.dry_run,
    )
    messages = format_messages(prediction, grade_info, cumulative_stats)
    send_telegram_messages(messages, dry_run=args.dry_run)
