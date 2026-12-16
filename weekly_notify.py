from pathlib import Path
import html
import os
import requests
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from lotto_backtest import (
    FALLBACK_PRIZE_MAP,
    NUM_COLS,
    load_or_update_lotto_csv,
    load_or_update_prizes_csv,
    build_training_table,
    extract_features_for_target,
    recommend_ml_games,
)

DHLOTTERY_MOBILE_URL = "https://m.dhlottery.co.kr"
DHLOTTERY_PC_BUY_URL = "https://ol.dhlottery.co.kr/olotto/game/game645.do"

FEATURE_COLS = [
    "num", "is_odd", "is_low", "cum_rate",
    "freq_5", "freq_10", "freq_20", "gap",
    "in_prev_draw", "prev_sum", "prev_odd", "prev_low",
]

REC_COLS = ["target_drw", "game_no", *NUM_COLS, "matched", "bonus_matched", "rank", "payout"]
TICKET_PRICE = 1_000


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
    path = Path(csv_path)
    if path.exists() and path.stat().st_size > 0:
        df = pd.read_csv(path, dtype={"rank": str})
        df["target_drw"] = df["target_drw"].astype(int)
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
    """공유 당첨금 캐시(prize_by_drw)를 이용해 특정 회차 추천 게임을 채점합니다."""
    mask = rec_df["target_drw"] == target_drw
    if not mask.any():
        return rec_df, None

    prize_map = prize_by_drw.get(target_drw, dict(FALLBACK_PRIZE_MAP))
    actual_set = set(actual_nums)
    updated_df = rec_df.copy()

    game_results = []
    counts = {"1등": 0, "2등": 0, "3등": 0, "4등": 0, "5등": 0}
    total_payout = 0

    for idx in updated_df[mask].sort_values("game_no").index:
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
        total_payout += game_payout

        game_results.append({
            "game_no": int(updated_df.loc[idx, "game_no"]),
            "nums": nums,
            "hits": hits,
            "bonus_hit": bonus_hit,
            "rank": rank,
            "payout": game_payout,
        })

    grade_info = {
        "drw_no": target_drw,
        "games": game_results,
        "counts": counts,
        "total_cost": len(game_results) * TICKET_PRICE,
        "total_payout": total_payout,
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


def compute_cumulative_stats(rec_df: pd.DataFrame) -> dict | None:
    """채점 완료 회차의 실제 payout 합계로 누적 구매액·당첨금·수익률(%)을 계산합니다."""
    if rec_df.empty:
        return None

    graded = rec_df[rec_df["matched"].notna() & (rec_df["rank"] != "미추첨")]
    if graded.empty:
        return None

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


def append_next_recommendations(
    rec_df: pd.DataFrame,
    next_drw: int,
    games: list[list[int]],
) -> pd.DataFrame:
    if not rec_df.empty and (rec_df["target_drw"] == next_drw).any():
        return rec_df

    new_rows = []
    for game_no, nums in enumerate(games, start=1):
        row = {"target_drw": int(next_drw), "game_no": game_no}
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
        return new_df
    return pd.concat([rec_df, new_df], ignore_index=True)


def save_recommendation_history(rec_df: pd.DataFrame, csv_path: str = "recommended_history.csv") -> None:
    rec_df = rec_df.sort_values(["target_drw", "game_no"]).reset_index(drop=True)
    rec_df.to_csv(csv_path, index=False, encoding="utf-8-sig")


def run_weekly_pipeline(
    history_csv: str = "lotto_history.csv",
    rec_csv: str = "recommended_history.csv",
    prize_csv: str = "lotto_prizes.csv",
    n_games: int = 10,
    lookback: int = 20,
) -> tuple[dict, dict | None, dict | None]:
    # 1. 최신 동행복권 데이터(보너스 번호 포함) 증분 수집
    df_draws = load_or_update_lotto_csv(
        csv_path=history_csv,
        start_drw=None,
        initial_window=240,
    )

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

    # 3. lotto_prizes.csv 공유 캐시에서 실제 1~5등 당첨금 일괄 로드/갱신
    prize_by_drw = load_or_update_prizes_csv(
        drw_list=sorted(needed_prize_drws),
        csv_path=prize_csv,
    )
    latest_prizes = prize_by_drw.get(latest_drw, dict(FALLBACK_PRIZE_MAP))
    latest_prizes_actual = is_draw_prize_actual(latest_drw, prize_csv=prize_csv)

    # 4. 과거 누락 회차 보정 채점 및 최신 회차 채점
    rec_df = backfill_ungraded_draws(rec_df, df_draws, prize_by_drw)
    rec_df, grade_info = grade_draw_recommendations(
        rec_df, latest_drw, latest_nums, latest_bonus, prize_by_drw
    )

    # 5. 전체 채점 완료 회차 누적 통계 집계
    cumulative_stats = compute_cumulative_stats(rec_df)

    # 6. 모델 학습 및 다음 회차 번호 예측
    train_df = build_training_table(df_draws, lookback=lookback)
    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
    )
    model.fit(train_df[FEATURE_COLS], train_df["target"])

    next_feat = extract_features_for_target(
        history_draws=df_draws["nums"].tolist(),
        target_drw_no=next_drw,
        lookback=lookback,
    )
    next_feat["pred_prob"] = model.predict_proba(next_feat[FEATURE_COLS])[:, 1]
    prob_map = dict(zip(next_feat["num"], next_feat["pred_prob"]))

    rng = np.random.default_rng(next_drw)
    games = recommend_ml_games(prob_map, n_games=n_games, rng=rng)
    top6 = next_feat.sort_values("pred_prob", ascending=False)["num"].head(6).astype(int).tolist()

    # 7. 다음 회차 추천 조합 기록 및 CSV 저장
    rec_df = append_next_recommendations(rec_df, next_drw, games)
    save_recommendation_history(rec_df, rec_csv)

    prediction_info = {
        "latest_drw": latest_drw,
        "latest_date": latest_date,
        "latest_nums": latest_nums,
        "latest_bonus": latest_bonus,
        "latest_prizes": latest_prizes,
        "latest_prizes_actual": latest_prizes_actual,
        "next_drw": next_drw,
        "top6": top6,
        "games": games,
    }
    return prediction_info, grade_info, cumulative_stats


def format_message(
    prediction: dict,
    grade_info: dict | None,
    cumulative_stats: dict | None,
) -> str:
    latest_str = " ".join(f"{n:02d}" for n in prediction["latest_nums"])
    bonus_str = f"{prediction['latest_bonus']:02d}" if prediction["latest_bonus"] is not None else "없음"
    top6_str = " ".join(f"{n:02d}" for n in prediction["top6"])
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

    if grade_info is None:
        lines.append(f"• 저장된 {prediction['latest_drw']}회차 추천 기록이 없습니다. (이번 추천부터 자동 기록)")
    else:
        for g in grade_info["games"]:
            nums_str = " ".join(f"{n:02d}" for n in g["nums"])
            bonus_note = "+보너스" if g["bonus_hit"] else ""
            if g["rank"] != "미당첨":
                badge = f"🎉 <b>{g['rank']}</b> ({g['payout']:,}원)"
            else:
                badge = "미당첨"
            lines.append(f"{g['game_no']}게임 <code>{nums_str}</code> → {g['hits']}개{bonus_note} / {badge}")

        c = grade_info["counts"]
        rank_summary = f"1등 {c['1등']} | 2등 {c['2등']} | 3등 {c['3등']} | 4등 {c['4등']} | 5등 {c['5등']}"
        lines.append(f"• 집계: {rank_summary}")
        lines.append(
            f"• 회차 당첨금: <b>{grade_info['total_payout']:,}원</b> (구매액 {grade_info['total_cost']:,}원)"
        )

    n_games = len(prediction["games"])
    lines.extend([
        "",
        f"🔥 <b>{prediction['next_drw']}회차 모델 확률 상위 6개</b>",
        f"<code>{top6_str}</code>",
        "",
        f"🎯 <b>{prediction['next_drw']}회차 추천 조합 {n_games}게임 (번호 터치 시 복사)</b>",
    ])

    copy_block_lines = []
    for idx, game in enumerate(prediction["games"], start=1):
        if n_games > 5 and idx in (1, 6):
            slip_no = 1 if idx == 1 else 2
            slip_end = min(idx + 4, n_games)
            if idx > 1:
                lines.append("")
            lines.append(f"<i>— {slip_no}슬립 ({idx}~{slip_end}게임) —</i>")
        nums_str = " ".join(f"{n:02d}" for n in game)
        lines.append(f"{idx:2d}게임  <code>{nums_str}</code>  <i>(합 {sum(game)})</i>")
        copy_block_lines.append(f"{idx:2d}) {nums_str}")

    lines.extend([
        "",
        f"📋 <b>{n_games}게임 전체 한 번에 복사</b>",
        "<pre>" + "\n".join(copy_block_lines) + "</pre>",
    ])

    lines.append("")
    if cumulative_stats is None:
        lines.append("📈 <b>누적 채점 통계</b>")
        lines.append("• 아직 채점이 완료된 누적 회차가 없습니다.")
    else:
        cc = cumulative_stats["counts"]
        cum_ranks = f"1등 {cc['1등']} | 2등 {cc['2등']} | 3등 {cc['3등']} | 4등 {cc['4등']} | 5등 {cc['5등']}"
        lines.extend([
            f"📈 <b>누적 채점 통계</b> ({cumulative_stats['evaluated_draws']}회차 / {cumulative_stats['total_games']}게임)",
            f"• 누적 당첨: {cum_ranks}",
            f"• 누적 구매액: {cumulative_stats['total_cost']:,}원 | 누적 당첨금: <b>{cumulative_stats['total_payout']:,}원</b>",
            f"• 누적 순손익: <b>{cumulative_stats['total_profit']:+,}원</b> (수익률 <b>{cumulative_stats['roi_pct']:+.2f}%</b>)",
        ])

    lines.extend([
        "",
        "⏰ <i>구매 가능: PC 일 06:00~토 20:00 / 모바일 평일 06:00~24:00 (회차당 최대 5,000원)</i>",
    ])

    return "\n".join(lines)


def send_telegram_message(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        print("[안내] 텔레그램 환경변수가 없어 콘솔 출력만 수행합니다.\n")
        print(text)
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
        "reply_markup": {
            "inline_keyboard": [
                [
                    {"text": "📱 모바일 동행복권 바로가기", "url": DHLOTTERY_MOBILE_URL},
                    {"text": "💻 PC 로또 바로구매", "url": DHLOTTERY_PC_BUY_URL},
                ]
            ]
        },
    }

    res = requests.post(url, json=payload, timeout=10)
    res.raise_for_status()
    print("[완료] 텔레그램 메시지 전송 성공 (HTML + 바로구매 버튼)")


if __name__ == "__main__":
    prediction, grade_info, cumulative_stats = run_weekly_pipeline(
        history_csv="lotto_history.csv",
        rec_csv="recommended_history.csv",
        prize_csv="lotto_prizes.csv",
        n_games=10,
    )
    message = format_message(prediction, grade_info, cumulative_stats)
    send_telegram_message(message)
