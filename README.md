# Lotto 6/45 Covering & Mathematical Predictor + Rolling Backtester

한국 동행복권(로또 6/45) 과거 당첨 번호(보너스 번호 포함)와 회차별 실제 1~5등 당첨금을 로컬 CSV로 증분 캐싱하고, 백테스팅으로 검증된 **3대 커버링 전략(전략별 매주 10게임 추천 + 전략 설명)**·자동 채점·10개 전략 멀티 시드 롤링 백테스팅·텔레그램 주간 알림을 수행하는 파이썬 프로젝트입니다.

## 프로젝트 구조

```text
lotto-predictor/
├── .github/
│   └── workflows/
│       └── weekly_lotto.yml   # 매주 월요일 09:00(KST) 자동 실행 워크플로우
├── lotto_algorithms.py        # 3대 커버링 전략 + Anti-Pop EV / k-DPP / Dirichlet-Ising 알고리즘
├── lotto_backtest.py          # CSV 증분 캐싱, 10개 전략 멀티 시드 백테스팅, 차트 생성·텔레그램 전송
├── weekly_notify.py           # 지난주 전략별 자동 채점(1~5등), 누적 수익률, 3대 전략 각 10게임 추천·알림
├── requirements.txt           # 필수 파이썬 패키지
├── .gitignore
└── README.md
```

## 주간 추천 3대 전략 (`weekly_notify.py`)

매주 기본값(`--strategy all`)으로 아래 3개 전략에 대해 **각 10게임씩(총 30게임)**과 각 전략의 상세 설명·포트폴리오 지표를 함께 추천하고 `recommended_history.csv`에 전략별로 자동 기록·채점합니다.

1. **`covering_uniform` (전략 1. 커버링 휠링 - 균등)**: 10게임(60슬롯)에 1~45 전체 균등 커버 + 모든 게임 쌍 중복 ≤ 1(트리플렛 200개 비중복)로 회차당 당첨 확률 극대화
2. **`covering_dirichlet` (전략 2. 커버링 + Dirichlet 축소)**: 커버링 구조 위에 Empirical Bayes Dirichlet-Multinomial 축소 사후확률로 2회 배정 번호(15개)를 선정해 과적합 없이 과거 빈도 반영
3. **`covering_anti_pop` (전략 3. 커버링 + Anti-Pop 하이브리드)**: 커버링 구조 위에 생일·용지 패턴·연번·행운숫자 집중을 회피하고 AC값·공간 분산을 높여 기복(분산) 최소화 및 1~3등 당첨 시 분할 리스크 방어

## 주요 기능

- **로컬 CSV 3종 증분 캐싱**:
  - `lotto_history.csv`: 당첨 번호 6개 + 보너스 번호(`bnusNo`)
  - `lotto_prizes.csv`: 회차별 실제 1~5등 1게임당 당첨금액
  - `recommended_history.csv`: 회차·전략(`strategy`)별 추천 조합, 일치 개수, 보너스 일치 여부, 등수, 실제 당첨금(`payout`)
- **10개 전략 멀티 시드 롤링 백테스팅 (`lotto_backtest.py`)**:
  - 기존 4개 전략(ML·필터·무작위 기준선) + 고도화 6개 전략(Anti-Pop EV, 커버링 3종, 2단계 k-DPP, Dirichlet-Ising MCMC) 성과 비교
  - 수익률 박스플롯(`charts/roi_boxplot.png`) 및 평균 등수 적중 막대그래프(`charts/avg_hits_bar.png`) 생성 및 텔레그램 `sendPhoto` 전송
- **주간 전략별 자동 채점 & 모바일 최적화 알림 (`weekly_notify.py`)**:
  - 지난주 전략별 추천 게임의 1~5등(보너스 포함) 자동 채점 및 전략별 누적 수익률(%) 집계
  - 텔레그램 4,096자 제한에 맞춘 요약 + 전략별 분할 발송, 원터치 번호 복사(`<code>`, `<pre>`) 및 동행복권 바로가기 버튼 제공

## 로컬 실행 방법

```bash
pip install -r requirements.txt

# 3개 전략 전체 실행 (전략별 10게임씩 추천 + 전략 설명 + CSV 기록)
python weekly_notify.py

# 특정 전략만 10게임 추천 실행
python weekly_notify.py --strategy covering_uniform
python weekly_notify.py --strategy covering_dirichlet
python weekly_notify.py --strategy covering_anti_pop

# CSV 저장/전송 없이 콘솔 미리보기만 확인
python weekly_notify.py --dry-run

# 10개 전략 멀티 시드 롤링 백테스팅 및 차트 생성
python lotto_backtest.py
```

## GitHub Actions 자동화 설정

레포지토리 **Settings → Secrets and variables → Actions**에서 아래 2개의 Repository Secrets를 등록하면 매주 월요일 한국 시간 09:00에 자동 실행됩니다.

- `TELEGRAM_BOT_TOKEN`: `@BotFather`에서 발급받은 텔레그램 봇 토큰
- `TELEGRAM_CHAT_ID`: 알림을 받을 텔레그램 채팅방 ID

> 참고: 로또 6/45 추첨은 매주 독립 시행이므로 본 프로젝트는 데이터 파이프라인 구축, 시계열 백테스팅 및 자동화 학습·실험 목적입니다.
