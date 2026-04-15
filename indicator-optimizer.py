#!/usr/bin/env python3
"""
Numpy-vectorized indicator optimizer — long/short strategies.
30+ indicators with proper parameter grids.
Run: python3 indicator-optimizer.py >> optimizer.log 2>&1
"""
import json, os, itertools, random, sys
import numpy as np
import pandas as pd
from datetime import datetime

OUT_FILE = 'optimization_results.json'

# ── Core Moving Averages ─────────────────────────────────────────────────────────
def sma(s, p):   return s.rolling(p).mean()
def ema(s, p):
    a = 2/(p+1); return s.ewm(alpha=a, adjust=False).mean()
def dema(s, p):
    e = ema(s, p); return 2*e - ema(e, p)
def tema(s, p):
    e1 = ema(s, p); e2 = ema(e1, p); return 3*e1 - 3*e2 + ema(e2, p)
def hma(s, p):
    h = int(p/2); r = int(np.sqrt(p))
    return 2*sma(s, h) - sma(s, p)
def wma(s, p):
    w = np.arange(1, p+1, dtype=float)
    return s.rolling(p).apply(lambda x: float(np.dot(x, w)/w.sum()), raw=True)
def zlema(s, p):
    lag = int((p-1)/2); return 2*s - s.shift(lag)
def smma(s, p):
    return s.ewm(alpha=1/p, adjust=False).mean()

# ── Volatility / Bands ──────────────────────────────────────────────────────────
def _tr(h, l, c):
    return pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)

def atr(h, l, c, p=14):
    return _tr(h, l, c).ewm(alpha=1/p, adjust=False).mean()

def stddev(s, p):
    return s.rolling(p).std()

def bollinger(s, p=20, dev=2.0):
    """Returns (upper_band, middle_band, lower_band, bandwidth, %B)"""
    m = sma(s, p)
    std = s.rolling(p).std()
    upper = m + dev*std
    lower = m - dev*std
    bandwidth = (upper - lower) / m
    pctb = (s - lower) / (upper - lower).clip(lower=1e-10)
    return upper, m, lower, bandwidth, pctb

def keltner_channels(h, l, c, p=20, mult=2.0):
    """Returns (upper, middle, lower) using EMA + ATR"""
    mid = ema(c, p)
    a = atr(h, l, c, p)
    upper = mid + mult * a
    lower = mid - mult * a
    return upper, mid, lower

def donchian(h, l, p=20):
    """Returns (upper, midpoint, lower) Donchian Channel"""
    upper = h.rolling(p).max()
    lower = l.rolling(p).min()
    mid = (upper + lower) / 2
    return upper, mid, lower

def parabolic_sar(h, l, c, af_start=0.02, af_max=0.2):
    """
    Parabolic SAR — trend-following indicator.
    Returns +1 for uptrend, -1 for downtrend, 0 for neutral.
    """
    n = len(h)
    sar = c.copy()
    trend = pd.Series(1, index=c.index)  # start assuming uptrend
    ep = h.copy()  # extreme point
    af = af_start  # acceleration factor

    for i in range(1, n):
        if trend.iloc[i-1] == 1:
            # Uptrend
            sar.iloc[i] = sar.iloc[i-1] + af * (ep.iloc[i-1] - sar.iloc[i-1])
            if l.iloc[i] < sar.iloc[i]:
                # Reversal to downtrend
                trend.iloc[i] = -1
                sar.iloc[i] = ep.iloc[i-1]
                ep.iloc[i] = l.iloc[i]
                af = af_start
            else:
                trend.iloc[i] = 1
                if h.iloc[i] > ep.iloc[i-1]:
                    ep.iloc[i] = h.iloc[i]
                    af = min(af + af_start, af_max)
                else:
                    ep.iloc[i] = ep.iloc[i-1]
        else:
            # Downtrend
            sar.iloc[i] = sar.iloc[i-1] + af * (ep.iloc[i-1] - sar.iloc[i-1])
            if h.iloc[i] > sar.iloc[i]:
                # Reversal to uptrend
                trend.iloc[i] = 1
                sar.iloc[i] = ep.iloc[i-1]
                ep.iloc[i] = h.iloc[i]
                af = af_start
            else:
                trend.iloc[i] = -1
                if l.iloc[i] < ep.iloc[i-1]:
                    ep.iloc[i] = l.iloc[i]
                    af = min(af + af_start, af_max)
                else:
                    ep.iloc[i] = ep.iloc[i-1]

    return sar, trend  # use trend directly as signal

# ── Momentum / Oscillators ────────────────────────────────────────────────────
def rsi(s, p=14):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=2/(p+1), adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=2/(p+1), adjust=False).mean()
    rs = (g/l).replace([np.inf, -np.inf], np.nan)
    return 100 - 100/(1 + rs)

def stochastic(h, l, c, k=14, d=3):
    """Returns (%K, %D)"""
    hh = h.rolling(k).max(); ll = l.rolling(k).min()
    kd = 100*(c-ll)/(hh-ll).clip(lower=1e-10)
    return kd, kd.rolling(d).mean()

def cci(h, l, c, p=14):
    tp = (h+l+c)/3; ma = tp.rolling(p).mean()
    mad = tp.rolling(p).apply(lambda x: np.abs(x-x.mean()).mean(), raw=True)
    mad = mad.replace(0, 1e-10)
    return (tp-ma)/(0.015*mad)

def williamsr(h, l, c, p=14):
    hh = h.rolling(p).max(); ll = l.rolling(p).min()
    return -100*(hh-c)/(hh-ll).clip(lower=1e-10)

def roc(s, p=10):
    return s.pct_change(p)*100

def momentum(s, p=10):
    return s.diff(p)

def macd(s, p1=12, p2=26, p9=9):
    m = ema(s,p1) - ema(s,p2)
    return m, ema(m,p9), m - ema(m,p9)  # macd_line, signal, histogram

def mfi(h, l, c, v, p=14):
    tp = (h+l+c)/3; mf = tp*v
    pos = mf.where(tp.diff()>0, 0).rolling(p).sum()
    neg = mf.where(tp.diff()<0, 0).rolling(p).sum()
    return 100 - 100/(1 + pos/neg.replace(0, 1e-10))

def adx(h, l, c, p=14):
    dm_plus = h.diff().clip(lower=0).ewm(alpha=1/p, adjust=False).mean()
    dm_minus = (-l.diff()).clip(upper=0).ewm(alpha=1/p, adjust=False).mean()
    tr_ = _tr(h, l, c).ewm(alpha=1/p, adjust=False).mean()
    di_plus = 100*(dm_plus/tr_)
    di_minus = 100*(dm_minus/tr_)
    dx = 100*(di_plus-di_minus).abs()/(di_plus+di_minus).clip(lower=1e-10)
    return dx.ewm(alpha=1/p, adjust=False).mean()

def aroon(h, l, p=25):
    up = h.rolling(p+1).apply(lambda x: float(p-np.argmax(x))/p*100, raw=True)
    dn = l.rolling(p+1).apply(lambda x: float(p-np.argmin(x))/p*100, raw=True)
    return up, dn, up-dn

def ao(h, l, fast=5, slow=34):
    m = (h+l)/2; return sma(m, fast) - sma(m, slow)

def ppo(s, p1=12, p2=26, ps=9):
    m = ema(s,p1) - ema(s,p2)
    return 100*m/ema(s,p2).replace(0, 1e-10), \
           100*m/ema(s,p2).replace(0, 1e-10).ewm(alpha=2/(ps+1), adjust=False).mean() - 100

# ── Trend / Cycle ───────────────────────────────────────────────────────────────
def kst(s, r1=10, r2=15, r3=20, r4=30, sig=9):
    rc = lambda p: roc(s,p).rolling(10).mean()
    k = rc(r1) + 2*rc(r2) + 3*rc(r3) + 4*rc(r4)
    return k, k.rolling(sig).mean()

def dpo(s, p=20):
    return s.shift(int(p/2)+1) - sma(s, p)

def fisher(s, p=14):
    hl = s.rolling(p).apply(lambda x: (x.max()-x.min()) if x.max()!=x.min() else 1e-10, raw=True)
    fr = (0.66*(s-s.rolling(p).min())/(hl+1e-10)).clip(-0.999, 0.999)
    return 0.5*(np.log((1+fr)/(1-fr))).rolling(5).mean()

def ichimoku_cloud(h, l, c, period1=9, period2=26, period3=52):
    """
    Ichimoku Cloud — returns (tenkan_sen, kijun_sen, senkou_span_a, senkou_span_b)
    Uses forward-shifted (leading) spans for the cloud.
    """
    hh1 = h.rolling(period1).max(); ll1 = l.rolling(period1).min()
    tenkan = (hh1 + ll1) / 2
    hh2 = h.rolling(period2).max(); ll2 = l.rolling(period2).min()
    kijun = (hh2 + ll2) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(period2)  # forward-shift
    hh3 = h.rolling(period3).max(); ll3 = l.rolling(period3).min()
    senkou_b = ((hh3 + ll3) / 2).shift(period2)        # forward-shift
    return tenkan, kijun, senkou_a, senkou_b

def fib_retracement(h, low, p=50):
    """
    Position of price within the swing high/low range [0..1].
    0 = at swing low, 1 = at swing high.
    """
    swing_high = h.rolling(p).max()
    swing_low  = low.rolling(p).min()
    swing_range = (swing_high - swing_low).clip(lower=1e-10)
    # Use the close as the reference price
    return (h - swing_low) / swing_range  # 0 = at swing low, 1 = at swing high

def supertrend(h, l, c, p=10, mult=3.0):
    a = atr(h, l, c, p); hl2 = (h+l)/2
    upper = hl2 + mult*a; lower = hl2 - mult*a
    return upper, lower  # use (c < lower) for long exit, (c > upper) for short exit

def chandelier(h, l, c, p=22, mult=3.0):
    a = atr(h, l, c, p)
    return h.rolling(p).max() - mult*a, l.rolling(p).min() + mult*a

# ── Volume ─────────────────────────────────────────────────────────────────────
def obv(c, v):
    return (np.sign(c.diff())*v).cumsum()

def vwap(h, l, c, v):
    tp = (h+l+c)/3; return (tp*v).cumsum()/v.cumsum()

def mfi_vol(h, l, c, v, p=14):
    tp = (h+l+c)/3; mf = tp*v
    pos = mf.where(tp.diff()>0, 0).rolling(p).sum()
    neg = mf.where(tp.diff()<0, 0).rolling(p).sum()
    return 100 - 100/(1 + pos/neg.replace(0, 1e-10))

# ── Pivot Points ────────────────────────────────────────────────────────────────
def pivot_points(h, l, c, p=1):
    """
    Classic pivot points based on prior period's HLC.
    p=1: daily pivots on daily data (or 5m pivots on 5m data).
    Returns DataFrame with pivot levels.
    """
    piv = (h.shift(p) + l.shift(p) + c.shift(p)) / 3
    r1 = 2*piv - l.shift(p)
    s1 = 2*piv - h.shift(p)
    r2 = piv + (h.shift(p) - l.shift(p))
    s2 = piv - (h.shift(p) - l.shift(p))
    r3 = h.shift(p) + 2*(piv - l.shift(p))
    s3 = l.shift(p) - 2*(h.shift(p) - piv)
    return r1, s1, r2, s2, r3, s3  # use r1/s1 for pivot-based strategies

# ── TTM Squeeze ─────────────────────────────────────────────────────────────────
def ttm_squeeze(h, l, c, bb_p=20, bb_dev=2.0, kc_p=20, kc_mult=1.5):
    """
    TTM Squeeze indicator.
    Returns squeeze value: (BB_width - KC_width) / KC_width * 100
    Positive = Bollinger is wider than Keltner (no squeeze)
    Negative/zero = Bollinger is inside Keltner (squeeze ON)
    Fire = histogram goes from negative to positive after squeeze.
    """
    bb_upper, bb_mid, bb_lower, bb_bw, _ = bollinger(c, bb_p, bb_dev)
    kc_upper, kc_mid, kc_lower = keltner_channels(h, l, c, kc_p, kc_mult)
    # Use bandwidth ratio as squeeze indicator
    kc_bw = (kc_upper - kc_lower) / kc_mid.clip(lower=1e-10)
    sqz = (bb_bw - kc_bw) / kc_bw.clip(lower=1e-10) * 100
    return sqz

# ── Pattern Recognition ──────────────────────────────────────────────────────────
def engulfing_bullish(c, o):
    """Returns 1 where bullish engulfing pattern occurs, 0 elsewhere."""
    d = pd.concat([o, c], axis=1)
    body_curr = c - o
    body_prev = o.shift(1) - c.shift(1)
    bull_eng = (body_curr > 0) & (body_prev < 0) & (c > o.shift(1)) & (o < c.shift(1))
    return bull_eng.astype(float)

def engulfing_bearish(c, o):
    """Returns 1 where bearish engulfing pattern occurs, 0 elsewhere."""
    body_curr = c - o
    body_prev = o.shift(1) - c.shift(1)
    bear_eng = (body_curr < 0) & (body_prev > 0) & (c < o.shift(1)) & (o > c.shift(1))
    return bear_eng.astype(float)

def inside_bar(c, o, h, l):
    """Returns 1 where inside bar (current bar fully inside prior bar's range)."""
    return ((h <= h.shift(1)) & (l >= l.shift(1))).astype(float)

# ── Indicator Registry ──────────────────────────────────────────────────────────
# Format: 'Name': (param_grid_dict, compute_fn)
# The compute_fn returns a pd.Series (or tuple). The backtester handles it.
INDICATORS = {
    # ── Trend / MAs ────────────────────────────────────────────────────────────
    'SMA':             ({'p':(5,200,10)},              lambda df,p: sma(df.close, p['p'])),
    'EMA':             ({'p':(5,200,10)},              lambda df,p: ema(df.close, p['p'])),
    'DEMA':            ({'p':(5,200,10)},              lambda df,p: dema(df.close, p['p'])),
    'HMA':             ({'p':(5,200,10)},              lambda df,p: hma(df.close, p['p'])),
    'WMA':             ({'p':(5,200,10)},              lambda df,p: wma(df.close, p['p'])),
    'ZLEMA':           ({'p':(5,200,10)},              lambda df,p: zlema(df.close, p['p'])),
    'SMMA':            ({'p':(5,200,10)},              lambda df,p: smma(df.close, p['p'])),

    # ── Momentum / Oscillators ─────────────────────────────────────────────────
    'RSI':             ({'p':(5,30,2)},                lambda df,p: rsi(df.close, p['p'])),
    'CCI':             ({'p':(5,30,2)},                lambda df,p: cci(df.high, df.low, df.close, p['p'])),
    'ROC':             ({'p':(5,30,2)},                 lambda df,p: roc(df.close, p['p'])),
    'Momentum':        ({'p':(5,30,2)},                 lambda df,p: momentum(df.close, p['p'])),
    'WilliamsR':       ({'p':(5,30,2)},                 lambda df,p: williamsr(df.high, df.low, df.close, p['p'])),

    # ── MACD Family ─────────────────────────────────────────────────────────────
    'MACD':            ({'p1':(8,24,4),'p2':(16,40,4),'ps':(5,15,2)},
                         lambda df,p: macd(df.close, p['p1'], p['p2'], p['ps'])[0]),
    'MACDSignal':      ({'p1':(8,24,4),'p2':(16,40,4),'ps':(5,15,2)},
                         lambda df,p: macd(df.close, p['p1'], p['p2'], p['ps'])[1]),
    'MACDHist':        ({'p1':(8,24,4),'p2':(16,40,4),'ps':(5,15,2)},
                         lambda df,p: macd(df.close, p['p1'], p['p2'], p['ps'])[2]),

    # ── Stochastic ──────────────────────────────────────────────────────────────
    'StochK':          ({'k':(5,30,2),'d':(3,10,2)},
                         lambda df,p: stochastic(df.high, df.low, df.close, p['k'], p['d'])[0]),
    'StochD':          ({'k':(5,30,2),'d':(3,10,2)},
                         lambda df,p: stochastic(df.high, df.low, df.close, p['k'], p['d'])[1]),

    # ── Volume ─────────────────────────────────────────────────────────────────
    'MFI':             ({'p':(10,30,5)},                lambda df,p: mfi_vol(df.high, df.low, df.close, df.volume, p['p'])),
    'OBV':             ({},                              lambda df,_: obv(df.close, df.volume)),
    'VWAP':            ({},                              lambda df,_: vwap(df.high, df.low, df.close, df.volume)),

    # ── Volatility ──────────────────────────────────────────────────────────────
    'ATR':             ({'p':(5,50,5)},                 lambda df,p: atr(df.high, df.low, df.close, p['p'])),
    'StdDev':          ({'p':(5,50,5)},                  lambda df,p: stddev(df.close, p['p'])),

    # ── Bollinger Bands ─────────────────────────────────────────────────────────
    'BB_Upper':        ({'p':(10,50,5),'d':(10,40,5)},
                         lambda df,p: bollinger(df.close, p['p'], p['d']/10)[0]),
    'BB_Middle':       ({'p':(10,50,5),'d':(10,40,5)},
                         lambda df,p: bollinger(df.close, p['p'], p['d']/10)[1]),
    'BB_Lower':        ({'p':(10,50,5),'d':(10,40,5)},
                         lambda df,p: bollinger(df.close, p['p'], p['d']/10)[2]),
    'BB_Bandwidth':    ({'p':(10,50,5),'d':(10,40,5)},
                         lambda df,p: bollinger(df.close, p['p'], p['d']/10)[3]),
    'BB_PctB':         ({'p':(10,50,5),'d':(10,40,5)},
                         lambda df,p: bollinger(df.close, p['p'], p['d']/10)[4]),

    # ── Keltner Channels ───────────────────────────────────────────────────────
    'KC_Upper':        ({'p':(10,30,5),'m':(5,30,5)},
                         lambda df,p: keltner_channels(df.high, df.low, df.close, p['p'], p['m']/10)[0]),
    'KC_Middle':       ({'p':(10,30,5),'m':(5,30,5)},
                         lambda df,p: keltner_channels(df.high, df.low, df.close, p['p'], p['m']/10)[1]),
    'KC_Lower':        ({'p':(10,30,5),'m':(5,30,5)},
                         lambda df,p: keltner_channels(df.high, df.low, df.close, p['p'], p['m']/10)[2]),

    # ── Donchian Channels ───────────────────────────────────────────────────────
    'DonchianUpper':   ({'p':(10,50,5)},
                         lambda df,p: donchian(df.high, df.low, p['p'])[0]),
    'DonchianMid':     ({'p':(10,50,5)},
                         lambda df,p: donchian(df.high, df.low, p['p'])[1]),
    'DonchianLower':   ({'p':(10,50,5)},
                         lambda df,p: donchian(df.high, df.low, p['p'])[2]),

    # ── Ichimoku Cloud ─────────────────────────────────────────────────────────
    'IchimokuTenkan':  ({'p1':(7,12,5),'p2':(20,30,5),'p3':(40,60,10)},
                         lambda df,p: ichimoku_cloud(df.high, df.low, df.close, p['p1'], p['p2'], p['p3'])[0]),
    'IchimokuKijun':   ({'p1':(7,12,5),'p2':(20,30,5),'p3':(40,60,10)},
                         lambda df,p: ichimoku_cloud(df.high, df.low, df.close, p['p1'], p['p2'], p['p3'])[1]),
    'IchimokuSpanA':   ({'p1':(7,12,5),'p2':(20,30,5),'p3':(40,60,10)},
                         lambda df,p: ichimoku_cloud(df.high, df.low, df.close, p['p1'], p['p2'], p['p3'])[2]),
    'IchimokuSpanB':   ({'p1':(7,12,5),'p2':(20,30,5),'p3':(40,60,10)},
                         lambda df,p: ichimoku_cloud(df.high, df.low, df.close, p['p1'], p['p2'], p['p3'])[3]),

    # ── Trend / ADX ─────────────────────────────────────────────────────────────
    'ADX':             ({'p':(5,30,2)},                 lambda df,p: adx(df.high, df.low, df.close, p['p'])),
    'AroonOsc':        ({'p':(10,50,10)},               lambda df,p: aroon(df.high, df.low, p['p'])[2]),

    # ── Other Trend ─────────────────────────────────────────────────────────────
    'KST':             ({'r1':(5,15,5),'r2':(5,20,5),'r3':(10,30,5),'r4':(15,40,5),'s':(3,15,3)},
                         lambda df,p: kst(df.close, p['r1'], p['r2'], p['r3'], p['r4'], p['s'])[0]),
    'DPO':             ({'p':(10,50,10)},                lambda df,p: dpo(df.close, p['p'])),
    'Fisher':          ({'p':(10,50,10)},               lambda df,p: fisher(df.close, p['p'])),

    # ── Supertrend / Chandelier ────────────────────────────────────────────────
    'Supertrend':      ({'p':(7,21,7),'m':(1.0,5.0,1.0)},
                         lambda df,p: supertrend(df.high, df.low, df.close, p['p'], p['m'])[0]),
    'ChandelierLong': ({'p':(14,28,7),'m':(1.0,5.0,1.0)},
                         lambda df,p: chandelier(df.high, df.low, df.close, p['p'], p['m'])[0]),
    'ChandelierShort':({'p':(14,28,7),'m':(1.0,5.0,1.0)},
                         lambda df,p: chandelier(df.high, df.low, df.close, p['p'], p['m'])[1]),

    # ── Fib Retracement ────────────────────────────────────────────────────────
    'FibRetracement':  ({'p':(20,100,20)},
                         lambda df,p: fib_retracement(df.high, df.low, p['p'])),

    # ── Parabolic SAR ─────────────────────────────────────────────────────────
    'ParabolicSAR':    ({'af':(1,5,1),'afmax':(10,30,5)},
                         lambda df,p: parabolic_sar(df.high, df.low, df.close, p['af']/100, p['afmax']/100)[1]),

    # ── Pivot Points ───────────────────────────────────────────────────────────
    'PivotR1':         ({'p':(1,5,1)},
                         lambda df,p: pivot_points(df.high, df.low, df.close, p['p'])[0]),
    'PivotS1':         ({'p':(1,5,1)},
                         lambda df,p: pivot_points(df.high, df.low, df.close, p['p'])[1]),
    'PivotR2':         ({'p':(1,5,1)},
                         lambda df,p: pivot_points(df.high, df.low, df.close, p['p'])[2]),
    'PivotS2':         ({'p':(1,5,1)},
                         lambda df,p: pivot_points(df.high, df.low, df.close, p['p'])[3]),

    # ── TTM Squeeze ───────────────────────────────────────────────────────────
    'TTMSqueeze':      ({'bb_p':(10,30,5),'bb_d':(15,30,5),'kc_p':(10,30,5),'kc_m':(10,25,5)},
                         lambda df,p: ttm_squeeze(df.high, df.low, df.close, p['bb_p'], p['bb_d']/10, p['kc_p'], p['kc_m']/10)),

    # ── Price Action ────────────────────────────────────────────────────────────
    'BullishEngulf':   ({},                              lambda df,_: engulfing_bullish(df.close, df.open)),
    'BearishEngulf':   ({},                              lambda df,_: engulfing_bearish(df.close, df.open)),
    'InsideBar':       ({},                              lambda df,_: inside_bar(df.close, df.open, df.high, df.low)),

    # ── Utilities ───────────────────────────────────────────────────────────────
    'PctChange':       ({'p':(1,20,2)},                  lambda df,p: df.close.pct_change(p['p'])),
    'Highest':         ({'p':(5,50,10)},                 lambda df,p: highest(df.close, p['p'])),
    'Lowest':          ({'p':(5,50,10)},                 lambda df,p: lowest(df.close, p['p'])),
    'AO':              ({'f':(3,15,3),'s':(20,40,5)},
                         lambda df,p: ao(df.high, df.low, p['f'], p['s'])),
    'PPO':             ({'p1':(8,24,4),'p2':(16,40,4),'ps':(5,15,2)},
                         lambda df,p: ppo(df.close, p['p1'], p['p2'], p['ps'])[0]),
}

def make_combos(param_defs, max_c=80):
    if not param_defs: return [{}]
    ranges = {n: list(range(int(s), int(e)+1, int(st))) for n,(s,e,st) in param_defs.items()}
    combos = [dict(zip(ranges.keys(), c)) for c in itertools.product(*ranges.values())]
    if len(combos) > max_c:
        random.seed(42)
        return random.sample(combos, max_c)
    return combos

def resample(path, tf=5):
    with open(path) as f: raw = json.load(f)
    tf_ms = tf*60_000
    buckets = {}
    for c in raw:
        ts = (c['timestamp']//tf_ms)*tf_ms
        if ts not in buckets:
            buckets[ts] = {**c, 'timestamp': ts}
        else:
            b = buckets[ts]
            b['high'] = max(b['high'], c['high'])
            b['low'] = min(b['low'], c['low'])
            b['close'] = c['close']
            b['volume'] += c['volume']
    return sorted(buckets.values(), key=lambda x: x['timestamp'])

def load_data(path):
    candles = resample(path)
    df = pd.DataFrame(candles)
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    return df[['datetime','open','high','low','close','volume']].set_index('datetime')

def backtest(df, ind_vals, upper, lower, direction='long', cash=10000, comm=0.0004):
    """
    direction='long':  BUY when ind > upper, SELL when ind < lower
    direction='short': SELL when ind < lower, COVER when ind > upper
    """
    n = len(df)
    if n < 50: return None

    opens  = df.open.values
    closes = df.close.values
    ind    = ind_vals.values if hasattr(ind_vals, 'values') else np.array(ind_vals)

    equity_curve = [cash]
    cash_bal = cash
    pos = 0.0
    entry_px = 0.0

    for i in range(1, n-1):
        if np.isnan(ind[i]): continue

        if pos == 0:
            if direction == 'long' and ind[i] > upper:
                ep = opens[i+1]
                size = cash_bal / (ep * (1 + comm))
                if size >= 1e-8:
                    pos = size; entry_px = ep
                    cash_bal -= size * ep * (1 + comm)
            elif direction == 'short' and ind[i] < lower:
                ep = opens[i+1]
                size = cash_bal / ep
                if size >= 1e-8:
                    pos = -size; entry_px = ep
        elif pos > 0:
            if direction == 'long' and ind[i] < lower:
                xp = opens[i+1]
                proceeds = pos * xp * (1 - comm)
                cash_bal = cash_bal - pos * entry_px + proceeds
                pos = 0
                equity_curve.append(cash_bal)
        else:
            if direction == 'short' and ind[i] > upper:
                xp = opens[i+1]
                cost = abs(pos) * xp * (1 + comm)
                cash_bal = cash_bal - cost + abs(pos) * entry_px * (1 - comm)
                pos = 0
                equity_curve.append(cash_bal)

    if pos > 0:
        proceeds = pos * closes[-1] * (1 - comm)
        cash_bal = cash_bal - pos * entry_px + proceeds
        equity_curve.append(cash_bal); pos = 0
    elif pos < 0:
        cost = abs(pos) * closes[-1] * (1 + comm)
        cash_bal = cash_bal - cost + abs(pos) * entry_px * (1 - comm)
        equity_curve.append(cash_bal); pos = 0

    eq = np.array(equity_curve[1:])
    if len(eq) < 5: return None

    returns = np.diff(eq) / eq[:-1]
    returns = returns[np.isfinite(returns)]
    if len(returns) < 5: return None

    total_ret = eq[-1] / cash - 1
    sharpe = returns.mean() / returns.std() * np.sqrt(252*78) if returns.std() > 1e-10 else 0.0
    peak = np.maximum.accumulate(eq)
    dd = ((peak - eq) / peak * 100).max() if peak.max() > 0 else 0

    n_trades = len(eq) - 1
    wins_list = [eq[i+1] > eq[i] for i in range(n_trades)]
    wins = sum(wins_list)
    winrate = wins / n_trades if n_trades > 0 else 0

    wins_vals = [eq[i+1]-eq[i] for i,w in enumerate(wins_list) if w]
    losses_vals = [eq[i+1]-eq[i] for i,w in enumerate(wins_list) if not w]
    avg_win = np.mean(wins_vals) if wins_vals else 0
    avg_loss = abs(np.mean(losses_vals)) if losses_vals else 1e-10
    pf = (avg_win * len(wins_vals)) / (avg_loss * len(losses_vals)) if losses_vals and wins_vals else 0

    return {
        'sharpe': round(float(sharpe), 4),
        'return': round(float(total_ret), 4),
        'drawdown': round(float(dd), 2),
        'trades': n_trades,
        'winrate': round(float(winrate), 3),
        'profit_factor': round(float(pf), 3),
    }

def optimize_coin(coin, path):
    print(f"\n{'='*60}\nCOIN: {coin.upper()}\n{'='*60}")
    df = load_data(path)
    bh_ret = df.close.iloc[-1] / df.open.iloc[0] - 1
    print(f"Data: {len(df)} 5m bars | {df.index[0].date()} → {df.index[-1].date()}")
    print(f"Buy-hold return: {bh_ret:.3f}x = {bh_ret*100:.1f}%")
    results = {}

    for idx, (ind_name, (param_defs, fn)) in enumerate(INDICATORS.items()):
        combos = make_combos(param_defs)
        best = None; best_s = -999

        for params in combos:
            try:
                ind_vals = fn(df, params)
                if ind_vals is None or ind_vals.empty: continue
                ind_arr = ind_vals.values if hasattr(ind_vals, 'values') else np.array(ind_vals)
                if np.all(np.isnan(ind_arr)): continue

                for direction, upper, lower in [
                    ('long',  55, 45),
                    ('long',  60, 40),
                    ('long',  65, 35),
                    ('long',  70, 30),
                    ('long',  80, 20),
                    ('long',  90, 10),
                    ('short', 45, 55),
                    ('short', 40, 60),
                    ('short', 35, 65),
                    ('short', 30, 70),
                    ('short', 20, 80),
                    ('short', 10, 90),
                ]:
                    r = backtest(df, ind_vals, upper, lower, direction)
                    if r and r['trades'] >= 5 and r['sharpe'] > best_s:
                        best_s = r['sharpe']
                        best = {**r, 'params': params, 'direction': direction, 'upper': upper, 'lower': lower}
            except Exception as e:
                pass

        results[ind_name] = best
        with open(OUT_FILE, 'w') as f:
            json.dump({coin: results}, f, indent=2, default=str)

        if best:
            print(f"  [{idx+1:02d}/{len(INDICATORS)}] {ind_name:<18} {best['direction']:<5} "
                  f"sharpe={best_s:>7.3f}  ret={best['return']:>7.3f}x  "
                  f"dd={best['drawdown']:>5.1f}%  trades={best['trades']:>4}  wr={best['winrate']:.1%}")
        else:
            print(f"  [{idx+1:02d}/{len(INDICATORS)}] {ind_name:<18} no valid results")

    return results

def main():
    results = {}
    if os.path.exists(OUT_FILE):
        with open(OUT_FILE) as f: results = json.load(f)
        print(f"Resuming. Existing: {list(results.keys())}")

    for coin, path in [('BTC', './data/btcusdt-90d-1m.json'),
                        ('ETH', './data/ethusdt-90d-1m.json'),
                        ('SOL', './data/solusdt-90d-1m.json')]:
        if not os.path.exists(path): print(f"Skipping {coin}: {path} not found"); continue
        if coin in results and len(results[coin]) >= len(INDICATORS)*2//3:
            print(f"Skipping {coin}: already done ({len(results[coin])}/{len(INDICATORS)})"); continue
        results[coin] = optimize_coin(coin, path)

    with open(OUT_FILE, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    all_r = []
    for coin, inds in results.items():
        for name, data in inds.items():
            if data and data.get('sharpe', 0) != 0:
                all_r.append({**data, 'coin': coin, 'indicator': name})
    all_r.sort(key=lambda x: x.get('sharpe', 0), reverse=True)

    print(f"\n{'='*95}")
    print(f"TOP 30 — by Sharpe Ratio | 90d 5m BTC/ETH/SOL")
    print(f"{'#':<3} {'Coin':<5} {'Indicator':<20} {'Dir':<5} {'Sharpe':>8} {'Return':>10} {'DD%':>7} {'Trades':>6} {'WR%':>6} {'PF':>6}")
    print("-" * 95)
    for i, r in enumerate(all_r[:30]):
        print(f"{i+1:<3} {r['coin']:<5} {r['indicator']:<20} {r.get('direction',''):<5} "
              f"{r.get('sharpe',0):>8.3f} {r.get('return',0):>10.3f} {r.get('drawdown',0):>7.1f} "
              f"{r.get('trades',0):>6} {r.get('winrate',0)*100:>5.1f}% {r.get('profit_factor',0):>6.2f}")
    print(f"\nSaved → {OUT_FILE}")

if __name__ == '__main__':
    main()
