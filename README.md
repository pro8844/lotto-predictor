# Lotto Predictor v2 · 로또 6/45 조합 설계와 검증

10게임 또는 30게임을 한 묶음으로 설계하고, 동행복권의 판매액과 당첨 게임 유형을 이용해 수동 선택이 몰리는 패턴을 평가한다. 주간 추천은 저장한 뒤 다시 실행해도 유지된다. 새 회차가 발표되면 보너스 번호와 실제 1~5등 당첨금으로 채점한다.

**공정한 독립 추첨에서 서로 다른 m게임의 1등 확률은 m / 8,145,060이다.** 여기서 최적화하는 것은 같은 예산에서 5등 이상을 한 번이라도 받을 확률이다. 이 지표가 좋아져도 원금 회수나 기대수익이 함께 좋아진다는 보장은 없다. [동행복권 당첨 구조](https://www.dhlottery.co.kr/lt645/intro) · [이전 버전 분석](BACKTEST_REVIEW.md)

## 실행

Python 3.11 기준이다. Windows에서는 `python` 대신 `py -3.11`을 쓸 수 있다. 프로젝트 루트에서 실행한다.

```bash
python -m pip install -r requirements.txt

# 로컬 CSV로만 미리보기. 파일 갱신과 텔레그램 전송 없음
python weekly_notify.py --dry-run
python weekly_notify.py --dry-run --n-games 10

# 기본 200회, 시드 30개. 기존 CSV를 읽고 charts에 보고서를 작성
python lotto_backtest.py
python lotto_backtest.py --draws 100 --seeds 10 --games 30 --output charts/check

# 저장된 조합의 정확한 확률. --scores all은 과거 ML과 Dirichlet의 번호별 Brier 점수도 계산
python lotto_audit.py --draw 1255
python lotto_audit.py --scores all

# 오프라인 테스트
python -m unittest discover -s tests -v
```

온라인 실행은 다음과 같이 구분한다.

```bash
# 기존 이력에서 최근 400회의 누락된 공식 집계와 당첨금만 보강
python lotto_market.py --draws 400

# 당첨번호와 집계 갱신 후 검증. 차트 전송은 --telegram 지정 시에만 실행
python lotto_backtest.py --refresh

# 최신 데이터 갱신, 이전 추천 채점, 다음 회차 기록. 텔레그램 설정이 있으면 전송
python weekly_notify.py

# CSV와 주간 채점을 건드리지 않고 지정 회차의 통합 추천만 확인. --dry-run을 빼면 한 건 전송
python weekly_notify.py --portfolio-only 1255 --n-games 30 --dry-run
```

GitHub Actions에서 [Send portfolio to Telegram](.github/workflows/send_portfolio.yml)을 수동 실행하면 저장소에 설정된 대화방으로 통합 추천만 전송한다. 요청한 회차가 로컬 이력의 다음 회차와 다르거나 저장된 통합 추천의 게임 수가 다르면 전송을 중단한다.

## 주간 조합 설계

CLI 기본값은 `--strategy portfolio --n-games 30`이다. 기존 주간 총 30게임을 한 번에 설계한다. 10게임만 비교하려면 `--n-games 10`을 사용한다. 파이썬 함수 `run_weekly_pipeline`의 기존 인자와 기본 게임 수 10은 유지했다.

| 구성 | 번호 배치 | 5등 이상 한 건 이상 | 원금 이상 | 순이익 |
|---|---|---:|---:|---:|
| 무작위 10게임 평균 | 서로 다른 조합 | 21.434% | 3.372% | 1.504% |
| 10게임 완전그래프 | 15개 번호 각 2회, 30개 번호 각 1회 | 23.021% | 2.154% | 1.409% |
| 무작위 30게임 평균 | 서로 다른 조합 | 51.504% | 4.102% | 4.097% |
| 30게임 순환 설계 | 45개 번호 각 4회 | 58.972% | 4.180% | 4.180% |

`lotto_design.py`는 한 묶음 안에서 두 게임의 공통 번호가 최대 1개가 되도록 구성한다. 순환 배치는 10게임 단위로도 매번 45개 번호를 모두 포함한다. 추첨 본번호 8,145,060가지에 고유 인덱스를 부여해 당첨되는 결과의 합집합과 중복 당첨 건수를 센다. 1게임 1천 원, 5등 5천 원, 4등 이상 5만 원 이상을 가정한 세전 이론값이다. 10게임에서 5등 2건은 원금을 회수한 경우에만 포함한다.

기존 `recommended_history.csv`의 회차별 기록은 보존한다. 이전 전략이 이미 저장된 회차는 통합 모드로 실행해도 덧붙이지 않는다. 이때 `--dry-run`은 새 설계만 비교하며, 정식 저장은 다음 새 회차에 시작한다. 통합 조합이 이미 저장된 회차는 게임 수를 바꿔도 저장분이 우선한다. `--strategy all`은 이전 세 전략을 각 10게임씩 실행한다. 개별 키 `covering_uniform`, `covering_dirichlet`, `covering_anti_pop`과 이전 10개 전략 백테스트 `python lotto_backtest.py --legacy`도 지원한다. 이전 백테스트는 인터넷으로 자료를 갱신하며 대체 배당이 섞일 수 있다.

## 구매자 행동을 반영하는 기준

[동행복권 회차별 결과](https://www.dhlottery.co.kr/lt645/result)의 [공개 JSON 응답 예시](https://www.dhlottery.co.kr/lt645/selectPstLt645Info.do?srchLtEpsd=1205)에서 총판매액 `wholEpsdSumNtslAmt`, 등수별 당첨 게임 수 `rnk1WnNope`~`rnk5WnNope`, 1등 자동·수동·반자동 게임 수 `winType1`~`winType3`을 저장한다. 1등 유형의 합이 맞지 않으면 그 회차의 유형을 결측 처리한다. 한 사람이 여러 게임에 당첨될 수 있다. 전체 구매 내역이나 구매자별 정보는 수집하지 않는다.

`lotto_portfolio.py`는 수동 1등 게임 수를 총판매 1억 게임당 건수로 바꾼 뒤 `log1p`를 적용한다. 분모는 모든 구매 방식의 합이다. 이 값은 당첨 조합에 수동 선택이 몰린 정도의 대용 지표이며 전체 수동 구매 비율을 뜻하지 않는다.

1. 1~31 개수, 연번, 번호 폭, 홀짝 불균형, 끝수 쌍, 용지 인접 쌍, AC를 표준화하고 Ridge 회귀를 학습한다. 규제 강도는 30이다.
2. 처음 80회 이후 매 시점에 과거 값만 학습한다. 같은 기간의 과거 평균 예측과 제곱 오차를 비교한다.
3. 검증 60회 이상이고 오차 차이의 95% 블록 부트스트랩 구간 상한이 0보다 작을 때만 모델을 사용한다. 이 기준은 반복 평가를 감안한 운영상 선택이며 수익성에 대한 통계적 보증은 아니다.
4. 적용 시 16개 공통 번호 치환 중 예측 점수의 평균과 최댓값의 25%를 더한 값이 가장 작은 배치를 고른다. 나머지 경우에는 첫 번째 균등 치환을 사용한다. 모든 게임에 같은 치환을 적용하므로 표의 이론 확률은 그대로다. 주간 추천은 회차와 시드 0으로 재현할 수 있다.

## 검증 결과 읽기

`lotto_validation.py`는 동일 회차·동일 예산의 무작위, 균등 설계, 통합 정책을 비교한다. 각 회차에서 시드를 먼저 평균하고 무작위와의 차이를 짝지어 연속 10회 단위로 2,000번 재표집한다. 여러 지표를 확인하는 탐색적 95% 구간이다. 표본 20회 미만이거나 평가 구간 중간이 비면 구간 계산을 생략한다. 금액 지표는 실제 당첨금이 있는 회차만 사용하고, 세금과 가상 당첨 추가에 따른 배당 변화는 반영하지 않는다.

| 결과 파일 | 용도 |
|---|---|
| `charts/validation.md` | 이론값, 회차별 검증 요약, 구매 방식별 관측치 |
| `charts/validation.png` | 무작위 대비 차이와 95% 구간. 한글 글꼴이 있을 때 생성 |
| `charts/summary.csv` | 지표별 관측치, 차이와 구간. 백분율과 %p 단위 |
| `charts/draw_metrics.csv` | 시드를 평균한 회차별 비율. 1.0은 100% |
| `charts/behavior_gate.csv` | 시점별 학습 표본 수와 행동 모형 적용 여부 |
| `charts/roi_boxplot.png`, `charts/avg_hits_bar.png` | 실제 배당이 있는 경우의 수익률과 등수별 적중 차트 |

## 데이터와 자동화

`lotto_history.csv`, `lotto_prizes.csv`, `recommended_history.csv`의 기존 열은 유지한다. `lotto_market.csv`만 추가했다. 회차 번호와 추첨일, 본번호, 보너스가 이력과 일치하는 공식 응답만 판매 집계에 반영한다. `lotto_scoring.py`는 회차 누락·중복을 검사한다. 미확인 당첨금은 주간 누계에서 제외하고 이후 실행에서 다시 확인한다.

[GitHub Actions](.github/workflows/weekly_lotto.yml)는 매주 월요일 한국 시간 09시에 오프라인 테스트, 주간 채점·추천, 검증, 보고서 업로드 및 CSV 4종 변경분 커밋을 순서대로 실행한다. 수동 실행에서 10게임과 30게임을 선택할 수 있다. 저장소의 `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`가 설정된 경우 주간 메시지와 차트 2장을 전송한다.
