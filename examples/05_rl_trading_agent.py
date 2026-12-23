"""Example 5: Reinforcement Learning (Q-Learning) Tactical Timing Agent + Sentiment Alpha."""

import numpy as np

from openquant import (
    FinancialSentimentAnalyzer,
    QLearningTradingAgent,
    compute_metrics,
    generate_synthetic_market,
    simple_returns,
)


def main() -> None:
    market = generate_synthetic_market(n_days=756, seed=123)
    tech_prices = market.close[:, 0]

    # Train/test split (strictly out-of-sample evaluation)
    split = 500
    train_p, test_p = tech_prices[:split], tech_prices[split - 20 :]

    agent = QLearningTradingAgent(alpha=0.1, gamma=0.95, epsilon=0.25, cost_bps=5.0, seed=42)
    agent.fit(train_p, episodes=40)

    positions = agent.predict_positions(test_p)[20:]
    test_rets = simple_returns(test_p)[19:]
    # Align position at t with return from t -> t+1
    pos_aligned = positions[:-1]
    ret_aligned = test_rets[1:]
    turnover = np.abs(np.diff(np.concatenate([[0.0], pos_aligned])))
    rl_rets = pos_aligned * ret_aligned - turnover * (5.0 / 10_000.0)

    bh_metrics = compute_metrics(ret_aligned)
    rl_metrics = compute_metrics(rl_rets)
    print("=== Out-of-Sample RL Trading vs Buy & Hold (TECH) ===")
    print(f"Buy & Hold -> CAGR: {bh_metrics['cagr']*100:+.2f}%, Sharpe: {bh_metrics['sharpe_ratio']:.3f}, MDD: {bh_metrics['max_drawdown']*100:.2f}%")
    print(f"Q-Learning -> CAGR: {rl_metrics['cagr']*100:+.2f}%, Sharpe: {rl_metrics['sharpe_ratio']:.3f}, MDD: {rl_metrics['max_drawdown']*100:.2f}%")

    # Bilingual Financial Sentiment Demo
    analyzer = FinancialSentimentAnalyzer()
    headlines = [
        "Tech giant beats revenue forecast with strong AI cloud growth",
        "Central bank warning triggers recession fear and sharp selloff",
        "반도체 기업 사상 최대 호실적 달성하며 주가 급등",
        "글로벌 경기 침체 우려와 실적 부진으로 주가 급락",
    ]
    print("\n=== Bilingual Financial Sentiment Signals ===")
    for h in headlines:
        sc = analyzer.score_text(h)
        print(f"  [{sc['compound']:+.3f}] {h}")


if __name__ == "__main__":
    main()
