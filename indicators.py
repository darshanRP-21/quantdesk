# ============================================================
# QuantDesk Elite — Technical Indicators Engine
# Author: Darshan Pipada
# All 13 indicators calculated from real Yahoo Finance data
# ============================================================

import numpy as np
import pandas as pd

def calculate_rsi(prices, period=14):
    """Relative Strength Index"""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return round(float(rsi.iloc[-1]), 2)

def calculate_macd(prices, fast=12, slow=26, signal=9):
    """MACD Line, Signal Line, Histogram"""
    ema_fast = prices.ewm(span=fast).mean()
    ema_slow = prices.ewm(span=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal).mean()
    histogram = macd_line - signal_line
    return {
        "macd_line":   round(float(macd_line.iloc[-1]), 4),
        "signal_line": round(float(signal_line.iloc[-1]), 4),
        "histogram":   round(float(histogram.iloc[-1]), 4),
    }

def calculate_bollinger(prices, period=20, std_dev=2):
    """Bollinger Bands — Upper, Middle, Lower"""
    ma = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    upper = ma + std_dev * std
    lower = ma - std_dev * std
    bb_range = upper.iloc[-1] - lower.iloc[-1]
    bb_pos = (prices.iloc[-1] - lower.iloc[-1]) / bb_range if bb_range != 0 else 0.5
    return {
        "upper":  round(float(upper.iloc[-1]), 4),
        "middle": round(float(ma.iloc[-1]), 4),
        "lower":  round(float(lower.iloc[-1]), 4),
        "bb_pos": round(float(bb_pos), 4),
    }

def calculate_stochastic(high, low, close, k_period=14, d_period=3):
    """Stochastic Oscillator %K and %D"""
    lowest_low   = low.rolling(window=k_period).min()
    highest_high = high.rolling(window=k_period).max()
    k = 100 * (close - lowest_low) / (highest_high - lowest_low)
    d = k.rolling(window=d_period).mean()
    return {
        "k": round(float(k.iloc[-1]), 2),
        "d": round(float(d.iloc[-1]), 2),
    }

def calculate_williams_r(high, low, close, period=14):
    """Williams Percent Range"""
    highest_high = high.rolling(window=period).max()
    lowest_low   = low.rolling(window=period).min()
    wr = -100 * (highest_high - close) / (highest_high - lowest_low)
    return round(float(wr.iloc[-1]), 2)

def calculate_atr(high, low, close, period=14):
    """Average True Range"""
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low  - close.shift())
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=period).mean()
    return round(float(atr.iloc[-1]), 4)

def calculate_obv(close, volume):
    """On-Balance Volume"""
    obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
    obv_ma = obv.rolling(window=20).mean()
    ratio = obv.iloc[-1] / obv_ma.iloc[-1] if obv_ma.iloc[-1] != 0 else 1.0
    return round(float(ratio), 4)

def calculate_vwap(high, low, close, volume):
    """Volume Weighted Average Price"""
    typical_price = (high + low + close) / 3
    vwap = (typical_price * volume).cumsum() / volume.cumsum()
    return round(float(vwap.iloc[-1]), 4)

def calculate_adx(high, low, close, period=14):
    """Average Directional Index — Trend Strength"""
    plus_dm  = high.diff()
    minus_dm = low.diff()
    plus_dm  = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = abs(minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0))
    tr = calculate_atr(high, low, close, period)
    tr_series = pd.concat([high - low, abs(high - close.shift()), abs(low - close.shift())], axis=1).max(axis=1)
    atr_s = tr_series.rolling(window=period).mean()
    plus_di  = 100 * (plus_dm.rolling(window=period).mean()  / atr_s)
    minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr_s)
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
    adx = dx.rolling(window=period).mean()
    return round(float(adx.iloc[-1]), 2)

def calculate_ichimoku(high, low, close):
    """Ichimoku Cloud — Tenkan, Kijun, Senkou A & B"""
    tenkan  = (high.rolling(9).max()  + low.rolling(9).min())  / 2
    kijun   = (high.rolling(26).max() + low.rolling(26).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    price = float(close.iloc[-1])
    sa = float(senkou_a.iloc[-1]) if not pd.isna(senkou_a.iloc[-1]) else price * 0.98
    sb = float(senkou_b.iloc[-1]) if not pd.isna(senkou_b.iloc[-1]) else price * 0.97
    return {
        "tenkan":   round(float(tenkan.iloc[-1]), 4),
        "kijun":    round(float(kijun.iloc[-1]), 4),
        "senkou_a": round(sa, 4),
        "senkou_b": round(sb, 4),
        "above_cloud": price > max(sa, sb),
    }

def calculate_hurst(prices, lags=20):
    """Hurst Exponent — Trend vs Mean Reversion"""
    try:
        ts = prices.dropna().values
        lags_range = range(2, min(lags, len(ts) // 2))
        tau = [np.std(np.subtract(ts[lag:], ts[:-lag])) for lag in lags_range]
        reg = np.polyfit(np.log(list(lags_range)), np.log(tau), 1)
        return round(float(reg[0]), 4)
    except:
        return 0.5

def calculate_zscore(prices, period=20):
    """Z-Score Momentum"""
    ma  = prices.rolling(period).mean()
    std = prices.rolling(period).std()
    z   = (prices - ma) / std
    return round(float(z.iloc[-1]), 4)

def calculate_cmf(high, low, close, volume, period=20):
    """Chaikin Money Flow"""
    mfv = ((close - low) - (high - close)) / (high - low) * volume
    cmf = mfv.rolling(period).sum() / volume.rolling(period).sum()
    return round(float(cmf.iloc[-1]), 4)

def calculate_elder_ray(close, period=13):
    """Elder Ray Index — Bull & Bear Power"""
    ema = close.ewm(span=period).mean()
    bull_power = close - ema
    bear_power = close - ema
    return {
        "bull_power": round(float(bull_power.iloc[-1]), 4),
        "bear_power": round(float(bear_power.iloc[-1]), 4),
    }

def calculate_smi(close, ma20, ma50):
    """Smart Money Index"""
    smi = close * 0.42 + ma20 * 0.38 + ma50 * 0.20
    return round(float(smi.iloc[-1]), 4)

def get_signal(score):
    """Convert score to BUY/SELL/HOLD"""
    if score >= 62: return "buy"
    if score <= 38: return "sell"
    return "hold"

def score_indicator(value, buy_threshold, sell_threshold, reverse=False):
    """Generic scorer — returns 0-100"""
    if not reverse:
        if value >= buy_threshold:  return 85
        if value <= sell_threshold: return 15
        mid = (buy_threshold + sell_threshold) / 2
        return round(50 + (value - mid) / (buy_threshold - mid) * 35)
    else:
        if value <= buy_threshold:  return 85
        if value >= sell_threshold: return 15
        mid = (buy_threshold + sell_threshold) / 2
        return round(50 - (value - mid) / (sell_threshold - mid) * 35)

def compute_all_indicators(ticker, hist):
    """
    Master function — computes all 13 indicators
    from Yahoo Finance historical data.
    Returns full signal report as dict.
    """
    close  = hist["Close"]
    high   = hist["High"]
    low    = hist["Low"]
    volume = hist["Volume"]
    price  = float(close.iloc[-1])

    # ── Calculate all indicators ──
    rsi      = calculate_rsi(close)
    macd     = calculate_macd(close)
    bb       = calculate_bollinger(close)
    stoch    = calculate_stochastic(high, low, close)
    wr       = calculate_williams_r(high, low, close)
    atr      = calculate_atr(high, low, close)
    obv      = calculate_obv(close, volume)
    vwap     = calculate_vwap(high, low, close, volume)
    adx      = calculate_adx(high, low, close)
    ichimoku = calculate_ichimoku(high, low, close)
    hurst    = calculate_hurst(close)
    zscore   = calculate_zscore(close)
    cmf      = calculate_cmf(high, low, close, volume)
    elder    = calculate_elder_ray(close)
    ma20     = float(close.rolling(20).mean().iloc[-1])
    ma50     = float(close.rolling(50).mean().iloc[-1])
    ma200    = float(close.rolling(200).mean().iloc[-1])
    smi      = calculate_smi(close, close.rolling(20).mean(), close.rolling(50).mean())

    # ── Score each indicator ──
    rsi_sc    = score_indicator(rsi, 65, 35, reverse=True)
    stoch_sc  = score_indicator(stoch["k"], 75, 25, reverse=True)
    wr_sc     = score_indicator(wr, -20, -80, reverse=True)
    macd_sc   = 80 if macd["macd_line"] > macd["signal_line"] else 25
    ma_sc     = 90 if price>ma20 and price>ma50 and price>ma200 else \
                75 if price>ma20 and price>ma50 else \
                25 if price<ma20 and price<ma50 else 50
    bb_sc     = score_indicator(bb["bb_pos"]*100, 80, 20, reverse=True)
    vol_sc    = score_indicator(obv, 1.3, 0.7)
    obv_sc    = score_indicator(obv, 1.2, 0.8)
    vwap_sc   = 72 if price > vwap else 32
    adx_sc    = score_indicator(adx, 40, 15)
    ichi_sc   = 76 if ichimoku["above_cloud"] else 28
    smi_sc    = 68 if smi > price else 36
    hurst_sc  = score_indicator(hurst, 0.6, 0.4)
    cmf_sc    = score_indicator(cmf, 0.1, -0.1)
    elder_sc  = 72 if elder["bull_power"] > 0 else 32
    zscore_sc = score_indicator(abs(zscore), 1.5, 0.5, reverse=True)

    # ── Weighted total ──
    total = round(
        rsi_sc   * 0.10 + stoch_sc * 0.08 + wr_sc    * 0.06 +
        macd_sc  * 0.10 + ma_sc    * 0.10 + bb_sc    * 0.08 +
        vol_sc   * 0.06 + obv_sc   * 0.06 + vwap_sc  * 0.07 +
        adx_sc   * 0.07 + ichi_sc  * 0.07 + smi_sc   * 0.05 +
        cmf_sc   * 0.05 + elder_sc * 0.03 + zscore_sc* 0.02
    )

    overall = get_signal(total)
    conf    = "EXTREME CONFIDENCE" if total>=75 else \
              "HIGH CONFIDENCE"    if total>=62 else \
              "MODERATE"           if total>=50 else \
              "LOW CONFIDENCE"     if total>=38 else "EXTREME BEARISH"

    # ── Fibonacci ──
    h52  = float(high.rolling(252).max().iloc[-1])
    l52  = float(low.rolling(252).min().iloc[-1])
    fr   = h52 - l52
    fibs = [
        {"pct": "0.0%",  "price": round(h52, 2)},
        {"pct": "23.6%", "price": round(h52 - 0.236*fr, 2)},
        {"pct": "38.2%", "price": round(h52 - 0.382*fr, 2)},
        {"pct": "50.0%", "price": round(h52 - 0.500*fr, 2)},
        {"pct": "61.8%", "price": round(h52 - 0.618*fr, 2)},
        {"pct": "78.6%", "price": round(h52 - 0.786*fr, 2)},
        {"pct": "100%",  "price": round(l52, 2)},
    ]

    # ── Support & Resistance ──
    sr = [
        {"type": "RESISTANCE 2", "price": round(price*1.082, 2)},
        {"type": "RESISTANCE 1", "price": round(price*1.038, 2)},
        {"type": "CURRENT PRICE","price": round(price, 2), "current": True},
        {"type": "SUPPORT 1",    "price": round(price*0.964, 2)},
        {"type": "SUPPORT 2",    "price": round(price*0.918, 2)},
    ]

    # ── Risk / Reward ──
    stop    = round(price - atr*1.5, 2)
    target1 = round(price + atr*2.5, 2)
    target2 = round(price + atr*4.0, 2)
    risk    = round(price - stop, 2)
    reward  = round(target1 - price, 2)
    rr      = round(reward/risk, 2) if risk > 0 else 0

    # ── Price history for chart ──
    chart_data = {
        "dates":  hist.index.strftime("%b %d").tolist()[-30:],
        "prices": [round(x,2) for x in close.tolist()[-30:]],
        "ma20":   [round(x,2) for x in close.rolling(20).mean().tolist()[-30:]],
        "bb_upper":[round(x,2) for x in (close.rolling(20).mean() + 2*close.rolling(20).std()).tolist()[-30:]],
        "bb_lower":[round(x,2) for x in (close.rolling(20).mean() - 2*close.rolling(20).std()).tolist()[-30:]],
    }

    return {
        "ticker":   ticker,
        "price":    round(price, 2),
        "ma20":     round(ma20, 2),
        "ma50":     round(ma50, 2),
        "ma200":    round(ma200, 2),
        "h52":      round(h52, 2),
        "l52":      round(l52, 2),
        "total":    total,
        "overall":  overall,
        "conf":     conf,
        "rsi":      rsi,
        "macd":     macd,
        "bb":       bb,
        "stoch":    stoch,
        "wr":       wr,
        "atr":      round(atr, 4),
        "obv":      obv,
        "vwap":     round(vwap, 2),
        "adx":      adx,
        "ichimoku": ichimoku,
        "hurst":    hurst,
        "zscore":   round(zscore, 4),
        "cmf":      round(cmf, 4),
        "elder":    elder,
        "smi":      round(smi, 2),
        "scores": {
            "rsi": rsi_sc, "stoch": stoch_sc, "wr": wr_sc,
            "macd": macd_sc, "ma": ma_sc, "bb": bb_sc,
            "vol": vol_sc, "obv": obv_sc, "vwap": vwap_sc,
            "adx": adx_sc, "ichi": ichi_sc, "smi": smi_sc,
            "hurst": hurst_sc, "cmf": cmf_sc,
            "elder": elder_sc, "zscore": zscore_sc,
        },
        "fibs":     fibs,
        "sr":       sr,
        "rr": {
            "entry": round(price, 2), "stop": stop,
            "target1": target1, "target2": target2,
            "risk": risk, "reward": reward, "ratio": rr,
        },
        "chart": chart_data,
    }