# OpenQuant AI 한국어 실전 퀀트 가이드

이 문서는 `openquant-ai` 라이브러리를 활용해 **데이터 전처리 → 피처/라벨링 → AI 알파 생성 → 포트폴리오 최적화 → 백테스트 및 통계 검증 → 리스크/체제 감지 및 드리프트 모니터링**까지 실전 퀀트 파이프라인을 단계별로 적용하는 방법을 안내합니다.

---

## 1. 금융 데이터 준비 및 전처리 (`openquant.data`)

CSV 파일(`date,SYM1,SYM2,...` 형식)을 불러오거나, 다중 국면(상승장/횡보장/위기장) 합성 시장 데이터로 즉시 실험할 수 있습니다.

```python
from openquant import MarketData, generate_synthetic_market, fractional_diff, adf_test_stat, garch11_volatility

# CSV 로딩: market = MarketData.from_csv("prices.csv")
market = generate_synthetic_market(n_days=756, seed=42)
returns = market.returns()

# 비정상성(Non-stationarity) 점검: ADF 검정 및 분수 차분(Fractional Differentiation)
adf = adf_test_stat(returns[:, 0])
fd_price = fractional_diff(market.close[:, 0], d=0.4)

# GARCH(1,1) 조건부 변동성 추정
cond_vol = garch11_volatility(returns, alpha=0.08, beta=0.88)
```

---

## 2. 피처 엔지니어링, 라벨링 & 감성 알파 (`openquant.features`)

미래 참조 편향(Lookahead Bias)이 없도록 시점 `t`까지의 정보만 사용해 피처 텐서 `(T, N, F)`를 구성합니다.

```python
from openquant import build_feature_matrix, triple_barrier_labels, pca_transform, FinancialSentimentAnalyzer

# 다중 기간 모멘텀, 평균회귀 Z-Score, RSI, MACD, 변동성 비율, 볼린저 %B 자동 생성
features, feat_names = build_feature_matrix(market)

# 트리플 배리어(Triple-Barrier) 라벨링: 익절/손절/만기 배리어 기반 {-1, 0, +1}
labels = triple_barrier_labels(market.close[:, 0], horizon=10, pt_mult=2.0, sl_mult=2.0)

# 한국어/영어 금융 뉴스 감성 점수 (-1 ~ +1)
analyzer = FinancialSentimentAnalyzer()
print(analyzer.score_text("반도체 업황 반등 및 사상 최대 호실적 달성"))
```

---

## 3. AI 알파 생성, 다중 알파 결합 & 데이터 누수 방지 (`openquant.alpha`)

금융 시계열에서는 일반 K-Fold 대신 **Purged & Embargoed K-Fold** 또는 **Walk-Forward 검증**을 사용해야 과적합과 데이터 누수(Data Leakage)를 방지할 수 있습니다.

```python
from openquant import (
    RidgeAlphaModel, DecisionStumpBooster, WalkForwardValidator,
    combine_alphas, information_coefficient, fixed_horizon_labels,
)

fwd_ret = fixed_horizon_labels(market.close, horizon=5, mode="return")

wf1 = WalkForwardValidator(lambda: RidgeAlphaModel(alpha=15.0), train_window=200, test_window=60, purge=5)
wf2 = WalkForwardValidator(lambda: DecisionStumpBooster(n_estimators=30), train_window=200, test_window=60, purge=5)

pred_ridge, _ = wf1.run(features, fwd_ret)
pred_gbdt, _ = wf2.run(features, fwd_ret)

# 직교화(Gram-Schmidt) 다중 알파 결합 및 IC/Rank IC 평가
combo = combine_alphas([pred_ridge, pred_gbdt], method="orthogonal")
print(information_coefficient(combo, fwd_ret))
```

---

## 4. 포트폴리오 최적화 & 거래비용 분석 (`openquant.portfolio`)

고차원 공분산 행렬의 추정 오차를 줄이기 위해 **Ledoit-Wolf Shrinkage**를 적용한 뒤, 다양한 포트폴리오 최적화 기법을 선택할 수 있습니다.

- `minimum_variance`: 글로벌 최소분산 포트폴리오 (박스 제약 지원)
- `mean_variance_optimize`: 마코위츠 평균-분산 최적화 (회전율 페널티 지원)
- `risk_parity`: 동일 위험 기여도(Equal Risk Contribution) 최적화
- `hierarchical_risk_parity`: 계층적 리스크 패리티 (HRP)
- `black_litterman`: 시장 균형 수익률 + AI 예측 뷰(View) 결합
- `estimate_market_impact`, `twap_schedule`, `vwap_schedule`: Almgren-Chriss 스타일 시장 충격 비용 및 분할 체결 스케줄

---

## 5. 백테스팅, 통계적 유의성 & 설명 가능한 AI (`openquant.backtest`)

- `Backtester`: 수수료(bps), 슬리피지(bps), 리밸런싱 주기, 최대 낙폭(MDD) 서킷브레이커 반영
- `bootstrap_sharpe_pvalue` & `deflated_sharpe_ratio`: 우연에 의한 성과(다중 검정 편향) 여부를 통계적으로 검증
- `brinson_attribution`: 초과 수익률을 자산배분(Allocation)·종목선택(Selection)·상호작용(Interaction) 효과로 분해
- `permutation_feature_importance` & `linear_shap_values`: XAI 기반 피처 기여도 해석
- `generate_markdown_report`: GitHub 공유용 마크다운 성과 리포트 자동 생성

---

## 6. 리스크 관리, 체제 변화 감지 & 드리프트 모니터링 (`openquant.risk`)

- **극단치 리스크**: Historical / Parametric / Cornish-Fisher / Monte Carlo VaR 및 Expected Shortfall(CVaR)
- **스트레스 테스트**: `run_stress_tests()`로 2008형 주식 폭락, 2022형 금리 급등, 스태그플레이션, 유동성 경색 시나리오 점검
- **체제 감지(Regime Detection)**: `GaussianHMM` (Baum-Welch EM + Viterbi)으로 안정기/횡보기/고변동성 위기 국면 탐지, `cusum_change_points`로 구조적 변화점 탐지
- **MLOps 드리프트 감지**: `DriftMonitor` (PSI & KS 검정)로 실전 데이터 분포 변화 시 자동 재학습 경고 발생
