#!/usr/bin/env python3
"""
Top 40 TradingView Editor's Choice / Most Popular Indicators
All implemented for the backtester framework.

Each entry: (name, param_defs_dict, compute_fn)
param_defs: {k: (min, max, step)} for optimization
compute_fn: fn(df, params) -> pd.Series of signal values

Status key:
  EXISTING  = already in run-all-tf.py
  NEW       = added by this file
"""
import numpy as np
import pandas as pd

# ── helpers from run-all-tf.py ──────────────────────────────────────────────
def _atr(h, l, c, p):
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=2/(p+1), adjust=False).mean()

def _rsi(s, p):
    d = s.diff().clip(lower=0)
    rs = d.ewm(alpha=2/(p+1), adjust=False).mean()
    rn = (-s.diff().clip(upper=0)).ewm(alpha=2/(p+1), adjust=False).mean()
    return (100 - 100/(1 + rs/(rn+1e-10))).replace([np.inf,-np.inf], np.nan)

def _ema(s, p):
    return s.ewm(span=p, adjust=False).mean()

# ── NEW indicators ──────────────────────────────────────────────────────────

def _wavetrend(h, l, c, ap, chlen, ob, os):
    """WaveTrend (LazyBear) — one of the most popular TV scripts."""
    ap = int(ap); chlen = int(chlen)
    src = (h + l + c) / 3.0
    esa = _ema(src, ap)
    d = _ema((src - esa).abs(), ap)
    ci = (src - esa) / (0.015 * d + 1e-10)
    tci = _ema(ci, chlen)
    wt1 = tci
    wt2 = _ema(tci, 4)
    return wt1 - wt2  # oscillator around zero

def _qqe(s, rsi_p, sf, qqe_mult):
    """QQE (Quantitative Qualitative Estimation) — popular TV community script."""
    rsi_p = int(rsi_p); sf = int(sf); qqe_mult = float(qqe_mult)
    rsi_val = _rsi(s, rsi_p)
    rsi_ma = rsi_val.ewm(span=sf, adjust=False).mean()

    # Calculate ATR-like on RSI
    rsi_diff = rsi_ma.diff().abs()
    rsi_tr = rsi_diff.ewm(span=sf, adjust=False).mean()
    dar = qqe_mult * rsi_tr.shift(1)  # fast ATR adjustment

    # Trend lines
    up_trend = pd.Series(np.nan, index=rsi_ma.index)
    dn_trend = pd.Series(np.nan, index=rsi_ma.index)

    newshortband = rsi_ma + dar
    newlongband = rsi_ma - dar

    up_trend.iloc[0] = newlongband.iloc[0] if not pd.isna(newlongband.iloc[0]) else 0
    dn_trend.iloc[0] = newshortband.iloc[0] if not pd.isna(newshortband.iloc[0]) else 0

    for i in range(1, len(rsi_ma)):
        if rsi_ma.iloc[i] > dn_trend.iloc[i-1]:
            up_trend.iloc[i] = max(up_trend.iloc[i-1], newlongband.iloc[i]) if not pd.isna(up_trend.iloc[i-1]) else newlongband.iloc[i]
        else:
            up_trend.iloc[i] = newlongband.iloc[i]

        if rsi_ma.iloc[i] < up_trend.iloc[i-1]:
            dn_trend.iloc[i] = min(dn_trend.iloc[i-1], newshortband.iloc[i]) if not pd.isna(dn_trend.iloc[i-1]) else newshortband.iloc[i]
        else:
            dn_trend.iloc[i] = newshortband.iloc[i]

    # Final QQE line
    qqe_line = up_trend.where(up_trend.shift(1) > dn_trend.shift(1), dn_trend)
    return rsi_ma - qqe_line  # signal: positive = bullish, negative = bearish

def _aroon(h, l, p):
    """Aroon Oscillator — popular TV built-in."""
    p = int(p)
    rolling_h = h.rolling(p)
    rolling_l = l.rolling(p)
    aroon_up = rolling_h.apply(lambda x: x[::-1].argmax() / (p - 1) * 100, raw=True)
    aroon_dn = rolling_l.apply(lambda x: x[::-1].argmin() / (p - 1) * 100, raw=True)
    return aroon_up - aroon_dn

def _mfi(h, l, c, v, p):
    """Money Flow Index — volume-weighted RSI."""
    p = int(p)
    tp = (h + l + c) / 3
    mf = tp * v
    mf_diff = mf.diff()
    mf_pos = mf_diff.clip(lower=0)
    mf_neg = mf_diff.clip(upper=0).abs()

    mf_pos_avg = mf_pos.rolling(p).mean()
    mf_neg_avg = mf_neg.rolling(p).mean()
    mfi = 100 - 100 / (1 + mf_pos_avg / (mf_neg_avg + 1e-10))
    return mfi

def _cmf(h, l, c, v, p):
    """Chaikin Money Flow — volume-based accumulation/distribution."""
    p = int(p)
    mf_mult = ((c - l) - (h - c)) / (h - l + 1e-10)
    mf_vol = mf_mult * v
    cmf = mf_vol.rolling(p).sum() / (v.rolling(p).sum() + 1e-10)
    return cmf

def _vortex(h, l, c, p):
    """Vortex Indicator — captures trend direction via True Range motion."""
    p = int(p)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    vm_pos = (h - l.shift()).abs()
    vm_neg = (l - h.shift()).abs()
    vi_pos = vm_pos.rolling(p).sum() / tr.rolling(p).sum()
    vi_neg = vm_neg.rolling(p).sum() / tr.rolling(p).sum()
    return vi_pos - vi_neg

def _volume_osc(v, fast, slow):
    """Volume Oscillator — difference between fast & slow EMA of volume."""
    fast = int(fast); slow = int(slow)
    ema_fast = v.ewm(span=fast, adjust=False).mean()
    ema_slow = v.ewm(span=slow, adjust=False).mean()
    return (ema_fast - ema_slow) / ema_slow * 100

def _stoch_rsi(s, p, smooth, dsmooth):
    """Stochastic RSI — RSI of RSI."""
    p = int(p); smooth = int(smooth); dsmooth = int(dsmooth)
    rsi_val = _rsi(s, p)
    rsi_min = rsi_val.rolling(p).min()
    rsi_max = rsi_val.rolling(p).max()
    stoch_rsi = 100 * (rsi_val - rsi_min) / (rsi_max - rsi_min + 1e-10)
    k = stoch_rsi.ewm(span=smooth, adjust=False).mean()
    d = k.ewm(span=dsmooth, adjust=False).mean()
    return k  # return K line; D can be derived

def _cm_ultimate_rsi(s, p, p2):
    """ChrisMoody's Ultimate RSI Multi Timeframe (simplified — single TF version).
    Uses triple-smoothed RSI for cleaner signals."""
    p = int(p); p2 = int(p2)
    rsi1 = _rsi(s, p)
    rsi2 = _rsi(rsi1, p)  # RSI of RSI
    return rsi2.ewm(span=p2, adjust=False).mean()

def _sma(s, p):
    """Simple Moving Average."""
    return s.rolling(int(p)).mean()

def _hma(s, p):
    """Hull Moving Average — very smooth with less lag."""
    p = int(p)
    half = _ema(s, int(p // 2))
    full = _ema(s, p)
    diff = 2 * half - full
    return _ema(diff, int(np.sqrt(p)))

def _tema(s, p):
    """Triple Exponential Moving Average."""
    p = int(p)
    ema1 = _ema(s, p)
    ema2 = _ema(ema1, p)
    ema3 = _ema(ema2, p)
    return 3 * ema1 - 3 * ema2 + ema3

def _dema(s, p):
    """Double Exponential Moving Average."""
    p = int(p)
    ema1 = _ema(s, p)
    ema2 = _ema(ema1, p)
    return 2 * ema1 - ema2

def _ema_ribbon(s, p_list):
    """EMA Ribbon — multiple EMAs. For backtester, return the spread between longest and shortest."""
    emas = [_ema(s, int(p)) for p in p_list]
    return emas[-1] - emas[0]

def _sma_ribbon(s, p_list):
    """SMA Ribbon. Return spread between longest and shortest."""
    smas = [s.rolling(int(p)).mean() for p in p_list]
    return smas[-1] - smas[0]

def _pivot_points(h, l, c):
    """Classic Floor Pivot Points — daily. Returns (c - PP) / (R1 - PP) as signal."""
    pp = (h.shift() + l.shift() + c.shift()) / 3
    return (c - pp) / (h.shift() - l.shift() + 1e-10)

def _accum_dist(h, l, c, v):
    """Accumulation/Distribution Line."""
    mfm = ((c - l) - (h - c)) / (h - l + 1e-10)
    mfv = mfm * v
    return mfv.cumsum()

def _vwap_session(h, l, c, v):
    """Session VWAP (simplified — rolling VWAP)."""
    tp = (h + l + c) / 3
    cum_vp = (tp * v).cumsum()
    cum_v = v.cumsum()
    return cum_vp / (cum_v + 1e-10)

def _heikin_ashi(h, l, ha_open, ha_close):
    """Heikin Ashi candle trend signal from existing ha_open/ha_close series.
    Returns +1 for green candles, -1 for red."""
    return np.where(ha_close > ha_open, 1.0, -1.0)

def _heikin_ashi_candles(h, l, c, o):
    """Generate Heikin Ashi candles and return the trend direction."""
    ha_close = (o + h + l + c) / 4
    ha_open = pd.Series(index=c.index)
    ha_open.iloc[0] = o.iloc[0]
    for i in range(1, len(c)):
        ha_open.iloc[i] = (ha_open.iloc[i-1] + ha_close.iloc[i-1]) / 2
    return _heikin_ashi(h, l, ha_open, ha_close)

def _elder_ray(h, l, c, p):
    """Elder Ray Index — Bull Power - Bear Power."""
    p = int(p)
    ema13 = _ema(c, p)
    bull_power = h - ema13
    bear_power = l - ema13
    return bull_power - bear_power  # positive = buyers stronger

def _coppock(s, roc1, roc2, ema_p):
    """Coppock Curve — long-term momentum indicator."""
    roc1 = int(roc1); roc2 = int(roc2); ema_p = int(ema_p)
    roc1_val = s.pct_change(roc1) * 100
    roc2_val = s.pct_change(roc2) * 100
    coppock = (roc1_val + roc2_val).ewm(span=ema_p, adjust=False).mean()
    return coppock

def _trix(s, p, sig_p):
    """TRIX — Triple EMA Rate of Change."""
    p = int(p); sig_p = int(sig_p)
    ema1 = _ema(s, p)
    ema2 = _ema(ema1, p)
    ema3 = _ema(ema2, p)
    trix_val = ema3.pct_change() * 100
    return trix_val - trix_val.ewm(span=sig_p, adjust=False).mean()  # signal line cross

def _ultimate_oscillator(h, l, c, p1, p2, p3):
    """Ultimate Oscillator — multi-timeframe momentum."""
    p1 = int(p1); p2 = int(p2); p3 = int(p3)

    def bp(s):
        return s.where(s > 0, 0)

    prev_c = c.shift()
    buy_press = bp(c - prev_c)  # simplified BP
    true_range = pd.concat([h-l, (h-prev_c).abs(), (l-prev_c).abs()], axis=1).max(axis=1)

    avg1 = buy_press.rolling(p1).sum() / true_range.rolling(p1).sum()
    avg2 = buy_press.rolling(p2).sum() / true_range.rolling(p2).sum()
    avg3 = buy_press.rolling(p3).sum() / true_range.rolling(p3).sum()

    uo = 100 * (4 * avg1 + 2 * avg2 + avg3) / 7
    return uo

# ── Master registry: all 40 top TradingView indicators ──────────────────────
# Format: 'Name': (param_defs, fn)
# param_defs: None = no params (empty dict)

TV_INDICATORS = {
    # 1-10: Core momentum (already in backtester)
    'RSI':         ({'p':(5,30,2)},              None),  # EXISTING
    'StochK':      ({'p':(5,30,2)},               None),  # EXISTING
    'StochD':      ({'p':(5,30,2)},               None),  # EXISTING
    'MACD':        ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)}, None),  # EXISTING
    'MACDHist':    ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)}, None),  # EXISTING
    'MACDSignal':  ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)}, None),  # EXISTING
    'AO':          ({'fast':(3,15,2),'slow':(15,40,5)}, None),  # EXISTING
    'CCI':         ({'p':(5,30,2)},               None),  # EXISTING
    'WilliamsR':   ({'p':(5,30,2)},               None),  # EXISTING
    'Momentum':    ({'p':(5,30,2)},               None),  # EXISTING

    # 11-20: Trend / volatility (already in backtester)
    'ADX':         ({'p':(7,30,2)},               None),  # EXISTING
    'Supertrend':  ({'p':(7,20,1),'m':(10,40,5)}, None),  # EXISTING
    'BB_PctB':     ({'p':(10,50,5),'n':(1,4,1)},  None),  # EXISTING
    'KC_Upper':    ({'p':(10,40,5),'n':(1,4,1)},  None),  # EXISTING
    'KC_Lower':    ({'p':(10,40,5),'n':(1,4,1)},  None),  # EXISTING
    'KC_Middle':   ({'p':(10,40,5),'n':(1,4,1)},  None),  # EXISTING
    'Donchian':    ({'p':(10,60,10)},             None),  # EXISTING
    'DonchianBO':  ({'p':(10,60,10)},             None),  # EXISTING
    'ATR':         ({'p':(5,30,2)},               None),  # EXISTING
    'Ichimoku':    ({'p1':(5,15,2),'p2':(20,40,5)}, None),  # EXISTING

    # 21-30: Volume & advanced (already in backtester)
    'OBV':         ({},                             None),  # EXISTING
    'VWAP':        ({'p':(1,30,5)},               None),  # EXISTING
    'TTMSqueeze':  ({'bb_p':(10,30,5),'bb_n':(15,30,5),'kc_p':(10,25,5),'kc_n':(10,25,5)}, None),  # EXISTING
    'FibRetracement':({'p':(20,80,10)},           None),  # EXISTING
    'ParabolicSAR':({'p':(1,5,1)},                 None),  # EXISTING
    'Chandelier':  ({'p':(15,40,5)},              None),  # EXISTING
    'DPO':         ({'p':(10,40,5)},              None),  # EXISTING
    'Fisher':      ({'p':(10,30,5)},              None),  # EXISTING
    'KST':         ({'r1':(5,20,5),'r2':(10,25,5),'r3':(15,30,5),'r4':(20,40,5),'s_':(5,15,2),'sig':(5,15,2)}, None),  # EXISTING
    'InsideBar':   ({},                             None),  # EXISTING

    # 31-40: NEW additions — TradingView community favorites
    'WaveTrend':     ({'ap':(5,20,3),'ch':(3,15,3),'ob':(50,70,5),'os':(-70,-30,5)},
                      lambda df,p: _wavetrend(df.high, df.low, df.close,
                                             int(p['ap']), int(p['ch']),
                                             float(p['ob']), float(p['os']))),

    'QQE':           ({'rsi_p':(5,20,3),'sf':(3,10,2),'qqe_mult':(1.0,6.0,1.0)},
                      lambda df,p: _qqe(df.close, int(p['rsi_p']), int(p['sf']),
                                       float(p['qqe_mult']))),

    'AroonOsc':      ({'p':(10,40,5)},
                      lambda df,p: _aroon(df.high, df.low, int(p['p']))),

    'MFI':           ({'p':(10,30,5)},
                      lambda df,p: _mfi(df.high, df.low, df.close, df.volume, int(p['p']))),

    'CMF':           ({'p':(10,40,5)},
                      lambda df,p: _cmf(df.high, df.low, df.close, df.volume, int(p['p']))),

    'Vortex':        ({'p':(10,40,5)},
                      lambda df,p: _vortex(df.high, df.low, df.close, int(p['p']))),

    'VolOsc':        ({'fast':(5,15,3),'slow':(20,50,5)},
                      lambda df,p: _volume_osc(df.volume, int(p['fast']), int(p['slow']))),

    'StochRSI':      ({'p':(7,21,2),'smooth':(3,10,2),'dsmooth':(3,10,2)},
                      lambda df,p: _stoch_rsi(df.close, int(p['p']),
                                             int(p['smooth']), int(p['dsmooth']))),

    'CMUltRSI':      ({'p':(5,20,3),'p2':(3,15,3)},
                      lambda df,p: _cm_ultimate_rsi(df.close, int(p['p']), int(p['p2']))),

    'Pivots':        ({},
                      lambda df,p: _pivot_points(df.high, df.low, df.close)),
}

TV_INDICATORS_NEW = {
    # These are the NEW indicators added to fill gaps
    'HMA':           ({'p':(8,40,4)},
                      lambda df,p: _hma(df.close, int(p['p']))),

    'TEMA':          ({'p':(8,40,4)},
                      lambda df,p: _tema(df.close, int(p['p']))),

    'DEMA':          ({'p':(8,40,4)},
                      lambda df,p: _dema(df.close, int(p['p']))),

    'ElderRay':      ({'p':(8,26,3)},
                      lambda df,p: _elder_ray(df.high, df.low, df.close, int(p['p']))),

    'Coppock':       ({'roc1':(8,16,2),'roc2':(10,20,3),'ema':(5,15,3)},
                      lambda df,p: _coppock(df.close,
                                           int(p['roc1']), int(p['roc2']),
                                           int(p['ema']))),

    'TRIX':          ({'p':(10,25,5),'sig':(5,15,2)},
                      lambda df,p: _trix(df.close, int(p['p']), int(p['sig']))),

    'UltimateOsc':   ({'p1':(5,14,3),'p2':(15,28,3),'p3':(25,50,5)},
                      lambda df,p: _ultimate_oscillator(df.high, df.low, df.close,
                                                       int(p['p1']), int(p['p2']),
                                                       int(p['p3']))),

    'HeikinAshi':    ({},
                      lambda df,p: _heikin_ashi_candles(df.high, df.low, df.close, df.open)),

    'AccDistLine':   ({},
                      lambda df,p: _accum_dist(df.high, df.low, df.close, df.volume)),

    'VWAP_Sess':     ({},
                      lambda df,p: (df.close - _vwap_session(df.high, df.low, df.close, df.volume))),
}

if __name__ == '__main__':
    print("Top 40 TradingView Editor's Choice Indicators")
    print("=" * 60)

    all_indicators = {**TV_INDICATORS, **TV_INDICATORS_NEW}

    new_set = set(TV_INDICATORS_NEW.keys())
    for i, (name, (params, fn)) in enumerate(all_indicators.items(), 1):
        status = "NEW" if name in new_set else "EXISTING"
        pstr = str(params)[:40] if params else "no params"
        print(f"  {i:>2}. {name:<20} {status:<9} {pstr}")

    print(f"\nTotal: {len(all_indicators)} ({len(new_set)} new)")

    # Test all NEW indicators on sample BTC data
    print("\n" + "=" * 60)
    print("Testing NEW indicators on BTC 90d 1m data...")
    print("=" * 60)

    import json
    DATA = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data/btcusdt-90d-1m.json'
    with open(DATA) as f:
        raw = json.load(f)
    candles = sorted(raw, key=lambda x: x['timestamp'])[:10000]
    df = pd.DataFrame(candles)
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df = df[['datetime','open','high','low','close','volume']].set_index('datetime')

    passed = 0
    failed = 0
    for name, (params, fn) in TV_INDICATORS_NEW.items():
        try:
            result = fn(df, {})
            arr = result.values if hasattr(result, 'values') else np.array(result)
            valid = int(np.sum(~np.isnan(arr)))
            print(f"  OK  {name:<20} valid={valid:,}/{len(arr):,}")
            passed += 1
        except Exception as e:
            print(f"  ERR {name:<20} {e}")
            failed += 1

    print(f"\n{passed}/{len(TV_INDICATORS_NEW)} passed")
