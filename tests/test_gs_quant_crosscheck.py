"""GS Quant을 독립 기준으로 삼아 openquant 지표를 대조한다.

gs-quant가 없으면 건너뛴다. 설치: pip install --only-binary=:all: gs-quant==2.5.1
GS 계정과 네트워크가 필요 없는 로컬 함수만 쓰며, 네트워크 접속 시도는 테스트에서 막는다.
"""

import datetime as dt
import socket

import numpy as np
import pytest

from openquant.backtest import compute_metrics
from openquant.data import generate_synthetic_market, realized_volatility, simple_returns
from openquant.features import bollinger_bands, macd, rsi, sma

pytest.importorskip("gs_quant")
pd = pytest.importorskip("pandas")

import gs_quant.timeseries as ts
from gs_quant.timeseries import Window


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("대조 테스트는 네트워크를 쓰면 안 됩니다")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)


@pytest.fixture(scope="module")
def prices():
    values = np.asarray(generate_synthetic_market(seed=7).close)[:, 0]
    days, day = [], dt.date(2020, 1, 1)
    while len(days) < len(values):
        if day.weekday() < 5:
            days.append(day)
        day += dt.timedelta(days=1)
    return pd.Series(values, index=days)


def check(reference, ours, skip=0, rtol=1e-9, scale=None):
    """끝을 맞춰 비교한다. scale을 주면 0에 가까운 값 때문에 생기는 오탐을 막는다."""
    ref, own = np.asarray(reference, float).ravel(), np.asarray(ours, float).ravel()
    n = min(len(ref), len(own))
    ref, own = ref[-n:], own[-n:]
    both = np.isfinite(ref) & np.isfinite(own)
    ref, own = ref[both][skip:], own[both][skip:]
    assert len(ref) > 50, "비교할 값이 너무 적습니다"
    np.testing.assert_allclose(own, ref, rtol=rtol, atol=1e-9 * (scale or 1e-3))


def test_simple_returns(prices):
    check(ts.returns(prices, 1), simple_returns(prices.values))


def test_sma(prices):
    check(ts.moving_average(prices, Window(20, 0)), sma(prices.values, 20))


def test_bollinger(prices):
    ref = ts.bollinger_bands(prices, Window(20, 0), 2)
    _, upper, lower = bollinger_bands(prices.values, 20)
    # GS Quant은 창이 다 차기 전 값도 내므로 유한한 구간만 비교된다.
    check(ref.iloc[:, 0], lower)
    check(ref.iloc[:, 1], upper)


def test_macd_line(prices):
    check(ts.macd(prices, 12, 26, 1), macd(prices.values)[0], scale=float(prices.max()))


def test_rsi_after_warmup(prices):
    # 첫 평균을 잡는 방식이 달라 초반 값은 다르다. 평활 영향이 사라진 뒤를 비교한다.
    check(ts.relative_strength_index(prices, 14), rsi(prices.values, 14), skip=300, rtol=1e-6)


def test_rolling_volatility(prices):
    ref = ts.volatility(prices, Window(20, 0)) / 100
    check(ref, realized_volatility(simple_returns(prices.values), 20))


def test_max_drawdown_and_volatility(prices):
    returns = simple_returns(prices.values)
    m = compute_metrics(returns[np.isfinite(returns)])
    m = m if isinstance(m, dict) else vars(m)
    # compute_metrics는 소수점 6자리로 반올림한다. GS Quant 낙폭은 음수다.
    assert m["max_drawdown"] == pytest.approx(-ts.max_drawdown(prices).iloc[-1], abs=1e-5)
    assert m["annualized_volatility"] == pytest.approx(ts.volatility(prices).iloc[-1] / 100, abs=1e-5)
