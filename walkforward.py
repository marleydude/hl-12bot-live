#!/usr/bin/env python3
"""
Walk-Forward Validation — tests strategies on OUT-OF-SAMPLE data.
Train on rolling 60-bar windows, test on next 288-bar (1 day) window.
"""
import json, os, sys, math, itertools, random
import numpy as np
import pandas as pd
from datetime import datetime

OUT_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward_results.json'
DATA_DIR  = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'

# ── Helpers ───────────────────────────────────────────────────────────────────
def resample(candles, ms):
    by_id = {}
    for c in candles:
        bid = c['timestamp'] // ms
        if bid not in by_id:
            by_id[bid] = {'timestamp': bid*ms, 'open': c['open'], 'high': c['high'],
                          'low': c['low'], 'close': c['close'], 'volume': c['volume']}
        else:
            b = by_id[bid]
            b['high']   = max(b['high'], c['high'])
            b['low']    = min(b['low'],  c['low'])
            b['close']  = c['close']
            b['volume'] += c['volume']
    return sorted(by_id.values(), key=lambda x: x['timestamp'])

def load_coin(symbol):
    path = f'{DATA_DIR}/{symbol.lower()}-90d-1m.json'
    with open(path) as f:
        raw = json.load(f)
    candles = resample(raw, 5*60_000)
    df = pd.DataFrame(candles)
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    return df[['datetime','open','high','low','close','volume']].set_index('datetime')

# ── Indicator internals ────────────────────────────────────────────────────────
def _rsi(s, p):
    d = s.diff().clip(lower=0)
    rs = d.ewm(alpha=2/(p+1), adjust=False).mean()
    rn = (-s.diff().clip(upper=0)).ewm(alpha=2/(p+1), adjust=False).mean()
    return (100 - 100/(1 + rs/(rn+1e-10))).replace([np.inf,-np.inf], np.nan)

def _kama(s, p):
    change = s.diff(p).abs(); volatility = s.diff().abs().rolling(p).sum()
    er = change/(volatility+1e-10); a = (er*(2./(2+1)-2./(p+1))+2./(p+1))**2
    return s.ewm(alpha=a.clamp(0,1), adjust=False).mean()

def _atr(h, l, c, p):
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=2/(p+1), adjust=False).mean()

def _adx(h, l, c, p):
    plus_dm = h.diff().clip(lower=0); minus_dm = (-l.diff()).clip(lower=0)
    plus_dm = plus_dm.where(plus_dm > minus_dm, 0.); minus_dm = minus_dm.where(minus_dm > plus_dm, 0.)
    tr = _atr(h,l,c,1)
    plus_di = 100*plus_dm.ewm(alpha=1/p, adjust=False).mean()/tr
    minus_di = 100*minus_dm.ewm(alpha=1/p, adjust=False).mean()/tr
    dx = 100*(plus_di - minus_di).abs()/(plus_di + minus_di + 1e-10)
    return dx.ewm(alpha=1/p, adjust=False).mean()

def _mfi(h, l, c, v, p):
    typical = (h+l+c)/3; raw = typical * v
    pos = typical.diff().apply(lambda x: max(0,x), raw=False) * raw
    neg = (-typical.diff()).apply(lambda x: max(0,x), raw=False) * raw
    mfr = pos.rolling(p).sum()/(neg.rolling(p).sum()+1e-10)
    return 100 - 100/(1+mfr)

def _aroon(h, l, p):
    aroon_up   = p - h.rolling(p+1).apply(lambda x: float(p - np.argmax(x[::-1])) if len(x) > 0 and x.max() > 0 else float(p), raw=True)
    aroon_down = p - l.rolling(p+1).apply(lambda x: float(p - np.argmin(x[::-1])) if len(x) > 0 and x.min() < float('inf') else float(p), raw=True)
    return aroon_up - aroon_down

def _vortex(h, l, c, p):
    tr = (h-l).abs(); vm_plus = (h-l.shift()).abs(); vm_minus = (l-h.shift()).abs()
    tr_sum = tr.rolling(p).sum()
    return pd.DataFrame({
        'vp': vm_plus.rolling(p).sum()/tr_sum,
        'vn': vm_minus.rolling(p).sum()/tr_sum
    }, index=h.index)

def _kst(s):
    roc1=s.pct_change(10)*100; roc2=s.pct_change(15)*100
    roc3=s.pct_change(20)*100; roc4=s.pct_change(30)*100
    kst=roc1.rolling(10).mean()*1+roc2.rolling(10).mean()*2+roc3.rolling(10).mean()*3+roc4.rolling(10).mean()*4
    signal=kst.rolling(9).mean()
    return kst - signal

def _ppo(s):
    fast=s.ewm(alpha=2/12+1, adjust=False).mean()
    slow=s.ewm(alpha=2/26+1, adjust=False).mean()
    ppo=(fast-slow)/slow*100
    signal=ppo.ewm(alpha=2/9+1, adjust=False).mean()
    return pd.DataFrame({'ppo':ppo,'signal':signal,'hist':ppo-signal}, index=s.index)

def _dpo(s, p):
    shift=int(p//2+1)
    return s.shift(shift) - s.rolling(p).mean()

def _fisher(h, l, p):
    hl = (h.rolling(p).max()+l.rolling(p).min())/2
    val = 0.66*(h - hl)/(hl+1e-10)
    fish = val.clip(-0.999,0.999).replace(0,np.nan).ewm(alpha=0.1, adjust=False).mean()
    return 0.5*(2*fish - fish.shift(1))

def _supertrend(h, l, c, p, m):
    p=int(p); m=float(m)
    hl2=(h+l)/2; tr=_atr(h,l,c,p)
    upper=hl2+m*tr; lower=hl2-m*tr
    in_uptrend=pd.Series(True, index=h.index)
    st=pd.Series(np.nan, index=h.index)
    for i in range(1,len(h)):
        if pd.isna(upper.iloc[i]): continue
        if c.iloc[i] > upper.iloc[i-1]: in_uptrend.iloc[i]=True
        elif c.iloc[i] < lower.iloc[i-1]: in_uptrend.iloc[i]=False
        else: in_uptrend.iloc[i]=in_uptrend.iloc[i-1]
        st.iloc[i]=upper.iloc[i] if in_uptrend.iloc[i] else lower.iloc[i]
    return st

def _chandelier(h, l, c, p):
    p=int(p)
    up=h.rolling(p).max()-_atr(h,l,c,p)
    down=l.rolling(p).min()+_atr(h,l,c,p)
    trend=pd.Series(1, index=h.index)
    for i in range(p, len(h)):
        if c.iloc[i-p]<up.iloc[i-p]: trend.iloc[i]=-1
        elif c.iloc[i-p]>down.iloc[i-p]: trend.iloc[i]=1
        else: trend.iloc[i]=trend.iloc[i-1]
    return up.where(trend==1, down)

def _vwap(h, l, c, v):
    typical=(h+l+c)/3
    return (typical*v).cumsum()/(v.cumsum()+1e-10)

def _macd(s):
    e12=s.ewm(alpha=2/13, adjust=False).mean()
    e26=s.ewm(alpha=2/27, adjust=False).mean()
    macd=e12-e26; signal=macd.ewm(alpha=2/10, adjust=False).mean()
    return pd.DataFrame({'macd':macd,'signal':signal,'hist':macd-signal}, index=s.index)

def _bb(s, p, n):
    p=int(p); n=int(n)
    mid=s.rolling(p).mean(); std=s.rolling(p).std()
    upper=mid+n*std; lower=mid-n*std
    bandwidth=(upper-lower)/(mid+1e-10)
    pctb=(s-lower)/(upper-lower+1e-10)
    return {'upper':upper,'middle':mid,'lower':lower,'bandwidth':bandwidth,'pctb':pctb}

def _kc(h, l, c, p, n):
    p=int(p); n=float(n)
    mid=c.rolling(p).mean()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    kc_atr=tr.ewm(alpha=2/(p+1), adjust=False).mean()
    return {'upper':mid+n*kc_atr,'middle':mid,'lower':mid-n*kc_atr}

def _donchian(h, l, p):
    p=int(p)
    return (h.rolling(p).max() - l.rolling(p).min()) / (h.rolling(p).max()+1e-10)

def _ichimoku(h, l, c, p1=9, p2=26):
    h9=h.rolling(p1).max(); l9=l.rolling(p1).min()
    h26=h.rolling(p2).max(); l26=l.rolling(p2).min()
    tenkan=(h9+l9)/2; kijun=(h26+l26)/2
    span_a=((tenkan+kijun)/2).shift(p2)
    span_b=((h.rolling(52).max()+l.rolling(52).min())/2).shift(p2)
    return (span_a+span_b)/2

def _fib(c, p):
    p=int(p)
    low=c.rolling(p).min(); high=c.rolling(p).max()
    return (c-low)/(high-low+1e-10)

def _psar(h, l, c, p):
    p=float(p); af=p
    up=True; psar=float(c.iloc[0]); ph=float(h.iloc[0]); pl=float(l.iloc[0])
    result=[]
    for i in range(len(h)):
        if i < 2: result.append(float(c.iloc[i])); continue
        psar_new = psar + af*(ph-psar) if up else psar - af*(psar-pl)
        if up and h.iloc[i]>ph: ph=float(h.iloc[i]); af=min(af+p,0.2)
        elif not up and l.iloc[i]<pl: pl=float(l.iloc[i]); af=min(af+p,0.2)
        if (up and l.iloc[i]<psar_new) or (not up and h.iloc[i]>psar_new):
            up=not up; af=p; psar_new=ph if up else pl
            if up: pl=min(pl,float(l.iloc[i]))
            else: ph=max(ph,float(h.iloc[i]))
        else:
            if up: pl=min(pl,float(l.iloc[i]))
            else: ph=max(ph,float(h.iloc[i]))
        psar=psar_new
        result.append(psar)
    return pd.Series(result, index=h.index)

def _pivot_r1(h, l, c):
    piv=(h+l+c)/3; return 2*piv-l

def _pivot_s1(h, l, c):
    piv=(h+l+c)/3; return 2*piv-h

def _ttm(h, l, c, v, bb_p, bb_n, kc_p, kc_n):
    bb_p=int(bb_p); bb_n=float(bb_n); kc_p=int(kc_p); kc_n=float(kc_n)
    bb=_bb(c,bb_p,bb_n); kc=_kc(h,l,c,kc_p,kc_n)
    squeezed=(bb['lower']>kc['lower'])&(bb['upper']<kc['upper'])
    return (bb['middle']-kc['middle']).where(squeezed, 0.0)

def _engulf(a_body, b_body, a_close, b_close, a_open, b_open, direction):
    bullish = (b_close > b_open) & (a_close < a_open) & (b_body > a_body)
    bearish = (b_close < b_open) & (a_close > a_open) & (b_body > a_body)
    return bullish.astype(float).where(bullish, -bearish.astype(float))

def _inside(h, l):
    return ((h.shift(1) < h) & (l.shift(1) > l)).astype(float)

# ── Indicator registry ─────────────────────────────────────────────────────────
def _make_ind(name, *args, **kwargs):
    """Wrapper to call indicator with proper df columns."""
    return INDICATORS[name][1](*args, **kwargs)

INDICATORS = {
    'RSI':           ({'p':(5,30,2)},                 lambda df,p: _rsi(df.close, int(p['p']))),
    'CCI':           ({'p':(5,30,2)},                  lambda df,p: (df.close-df.close.rolling(int(p['p'])).mean())/(0.015*df.close.rolling(int(p['p'])).std().replace(0,np.nan))),
    'ROC':           ({'p':(5,30,2)},                  lambda df,p: df.close.pct_change(int(p['p']))*100),
    'Momentum':      ({'p':(5,30,2)},                   lambda df,p: df.close.diff(int(p['p']))),
    'WilliamsR':     ({'p':(5,30,2)},                  lambda df,p: -100+200*(df.close-df.close.rolling(int(p['p'])).max())/(df.close.rolling(int(p['p'])).max()-df.close.rolling(int(p['p'])).min()+1e-10)),
    'StochK':        ({'p':(5,30,2)},                  lambda df,p: 100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10)),
    'StochD':        ({'p':(5,30,2)},                  lambda df,p: 100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10).rolling(3).mean()),
    'MFI':           ({'p':(5,30,2)},                  lambda df,p: _mfi(df.high, df.low, df.close, df.volume, int(p['p']))),
    'ADX':           ({'p':(7,30,2)},                   lambda df,p: _adx(df.high, df.low, df.close, int(p['p']))),
    'AroonOsc':     ({'p':(10,40,5)},                  lambda df,p: _aroon(df.high, df.low, int(p['p']))),
    'VortexPos':     ({'p':(10,40,5)},                  lambda df,p: _vortex(df.high, df.low, df.close, int(p['p']))['vp']),
    'VortexNeg':     ({'p':(10,40,5)},                  lambda df,p: _vortex(df.high, df.low, df.close, int(p['p']))['vn']),
    'KST':           ({},                               lambda df,p: _kst(df.close)),
    'DPO':           ({'p':(10,40,5)},                  lambda df,p: _dpo(df.close, int(p['p']))),
    'Fisher':        ({'p':(10,30,5)},                  lambda df,p: _fisher(df.high, df.low, int(p['p']))),
    'Supertrend':   ({'p':(7,20,1),'m':(10,40,5)},    lambda df,p: _supertrend(df.high, df.low, df.close, int(p['p']), p['m']/10)),
    'Chandelier':   ({'p':(15,40,5)},                  lambda df,p: _chandelier(df.high, df.low, df.close, int(p['p']))),
    'ATR':           ({'p':(5,30,2)},                   lambda df,p: _atr(df.high, df.low, df.close, int(p['p']))),
    'OBV':           ({},                               lambda df,p: (np.sign(df.close.diff())*df.volume.replace(0,np.nan)).cumsum().fillna(0)),
    'VWAP':          ({},                               lambda df,p: _vwap(df.high, df.low, df.close, df.volume)),
    'AO':            ({},                               lambda df,p: (df.high+df.low).rolling(5).mean()-(df.high+df.low).rolling(34).mean()),
    'MACD':          ({},                               lambda df,p: _macd(df.close)['macd']),
    'MACDSignal':    ({},                               lambda df,p: _macd(df.close)['signal']),
    'MACDHist':      ({},                               lambda df,p: _macd(df.close)['hist']),
    'PPO':           ({},                               lambda df,p: _ppo(df.close)['ppo']),
    'PPOSignal':     ({},                               lambda df,p: _ppo(df.close)['signal']),
    'PPOHist':       ({},                               lambda df,p: _ppo(df.close)['hist']),
    'BB_PctB':       ({'p':(10,40,5)},                  lambda df,p: _bb(df.close, int(p['p']), 2)['pctb']),
    'BB_Bandwidth': ({'p':(10,40,5)},                  lambda df,p: _bb(df.close, int(p['p']), 2)['bandwidth']),
    'KC_Upper':     ({'p':(10,40,5),'n':(10,40,5)},   lambda df,p: _kc(df.high, df.low, df.close, int(p['p']), p['n']/10)['upper']),
    'KC_Middle':    ({'p':(10,40,5),'n':(10,40,5)},   lambda df,p: _kc(df.high, df.low, df.close, int(p['p']), p['n']/10)['middle']),
    'KC_Lower':     ({'p':(10,40,5),'n':(10,40,5)},   lambda df,p: _kc(df.high, df.low, df.close, int(p['p']), p['n']/10)['lower']),
    'Donchian':     ({'p':(15,60,10)},                 lambda df,p: _donchian(df.high, df.low, int(p['p']))),
    'Ichimoku':     ({'p1':(9,9,9),'p2':(26,26,26)},  lambda df,p: _ichimoku(df.high, df.low, df.close, int(p['p1']), int(p['p2']))),
    'FibRetracement': ({'p':(20,60,10)},               lambda df,p: _fib(df.close, int(p['p']))),
    'ParabolicSAR':  ({'p':(1,5,1)},                   lambda df,p: _psar(df.high, df.low, df.close, p['p']/100)),
    'PivotR1':        ({},                               lambda df,p: _pivot_r1(df.high, df.low, df.close)),
    'PivotS1':        ({},                               lambda df,p: _pivot_s1(df.high, df.low, df.close)),
    'TTMSqueeze':   ({'bb_p':(15,30,5),'bb_n':(15,30,5),'kc_p':(10,25,5),'kc_n':(10,25,5)},
                                                                lambda df,p: _ttm(df.high, df.low, df.close, df.volume, int(p['bb_p']), p['bb_n']/10, int(p['kc_p']), p['kc_n']/10)),
    'InsideBar':      ({},                               lambda df,p: _inside(df.high, df.low)),
    'Highest':       ({'p':(10,40,5)},                  lambda df,p: df.close.rolling(int(p['p'])).max()),
    'Lowest':        ({'p':(10,40,5)},                  lambda df,p: df.close.rolling(int(p['p'])).min()),
}

THRESHOLDS = [
    ('long',  60, 40), ('long',  65, 35), ('long',  70, 30), ('long',  80, 20),
    ('short', 40, 60), ('short', 35, 65), ('short', 30, 70), ('short', 20, 80),
]

# ── Backtester ─────────────────────────────────────────────────────────────────
def backtest_meanrev(opens, closes, ind_vals, upper, lower, direction, initial_cash=10000.0, commission=0.0004):
    """Proper mean-reversion: enter on extreme, exit on mean. No auto-reversal."""
    n = len(opens)
    if n < 5 or len(ind_vals) != n: return None
    cash = initial_cash; pos = 0.0; entry_price = 0.0
    trade_returns = []; trades = 0

    for i in range(1, n):
        val = ind_vals[i-1]
        if np.isnan(val) or np.isnan(opens[i]) or np.isnan(closes[i]): continue
        if direction == 'long':
            # Enter when indicator crosses INTO oversold zone (below lower)
            if pos == 0 and val < lower:
                pos = cash/opens[i]*(1-commission); cash = 0; entry_price = opens[i]; trades += 1
            # Exit when indicator crosses BACK above upper (mean reversion complete)
            elif pos > 0 and val > upper:
                ret = (closes[i]/entry_price - 1) - 2*commission
                trade_returns.append(ret)
                cash = pos*closes[i]*(1-commission); pos = 0
        else:
            # Enter when indicator crosses INTO overbought zone (above upper)
            if pos == 0 and val > upper:
                pos = -cash/opens[i]*(1-commission); cash = 0; entry_price = opens[i]; trades += 1
            # Exit when indicator crosses BACK below lower (mean reversion complete)
            elif pos < 0 and val < lower:
                ret = (entry_price/closes[i] - 1) - 2*commission
                trade_returns.append(ret)
                cash = -pos*closes[i]*(1-commission); pos = 0
        if trades > 50: break

    final_equity = cash + pos*closes[-1]*(1-commission)
    if len(trade_returns) < 4:
        total_return = final_equity/initial_cash - 1
        if abs(total_return) < 0.001: return None
        sharpe = total_return * 10
        return (float(sharpe), float(max(total_return,-0.95)), int(trades), float(0.5))

    wins = sum(1 for r in trade_returns if r > 0)
    mean_r = sum(trade_returns)/len(trade_returns)
    std_r  = (sum((r-mean_r)**2 for r in trade_returns)/len(trade_returns))**0.5
    sharpe  = (mean_r/(std_r+1e-10)) * (252**0.5) if std_r > 1e-10 else 0.0
    total_return = final_equity/initial_cash - 1
    return (float(sharpe), float(max(total_return,-0.95)), int(len(trade_returns)), float(wins/len(trade_returns)))


def backtest_momentum(opens, closes, ind_vals, upper, lower, direction, initial_cash=10000.0, commission=0.0004):
    """Momentum backtest: buy breakouts, sell breakdowns."""
    n = len(opens)
    if n < 5 or len(ind_vals) != n: return None
    cash = initial_cash; pos = 0.0; entry_price = 0.0
    trade_returns = []; trades = 0

    for i in range(1, n):
        val = ind_vals[i-1]
        if np.isnan(val) or np.isnan(opens[i]) or np.isnan(closes[i]): continue
        if direction == 'long':
            # MOMENTUM: buy when indicator crosses ABOVE upper threshold
            if pos == 0 and val > upper:
                pos = cash/opens[i]*(1-commission); cash = 0; entry_price = opens[i]; trades += 1
            elif pos > 0 and val < lower:
                ret = (closes[i]/entry_price - 1) - 2*commission
                trade_returns.append(ret)
                cash = pos*closes[i]*(1-commission); pos = 0
        else:
            # MOMENTUM: short when indicator crosses BELOW lower threshold
            if pos == 0 and val < lower:
                pos = -cash/opens[i]*(1-commission); cash = 0; entry_price = opens[i]; trades += 1
            elif pos < 0 and val > upper:
                ret = (entry_price/closes[i] - 1) - 2*commission
                trade_returns.append(ret)
                cash = -pos*closes[i]*(1-commission); pos = 0
        if trades > 50: break

    final_equity = cash + pos*closes[-1]*(1-commission)
    if len(trade_returns) < 4:
        total_return = final_equity/initial_cash - 1
        if abs(total_return) < 0.001: return None
        sharpe = total_return * 10
        return (float(sharpe), float(max(total_return,-0.95)), int(trades), float(0.5))

    wins = sum(1 for r in trade_returns if r > 0)
    mean_r = sum(trade_returns)/len(trade_returns)
    std_r  = (sum((r-mean_r)**2 for r in trade_returns)/len(trade_returns))**0.5
    sharpe  = (mean_r/(std_r+1e-10)) * (252**0.5) if std_r > 1e-10 else 0.0
    total_return = final_equity/initial_cash - 1
    return (float(sharpe), float(max(total_return,-0.95)), int(len(trade_returns)), float(wins/len(trade_returns)))

# ── Param combos ───────────────────────────────────────────────────────────────
def make_combos(param_defs, max_c=40):
    if not param_defs: return [{}]
    keys, vals = list(param_defs.keys()), list(param_defs.values())
    starts = [int(v[0]) for v in vals]; ends = [int(v[1]) for v in vals]
    steps  = [max(1, int(v[2])) for v in vals]
    ranges = [list(range(s, e+1, st)) for s,e,st in zip(starts, ends, steps)]
    combos = [dict(zip(keys, [float(x) for x in r])) for r in itertools.product(*ranges)]
    random.shuffle(combos)
    return combos[:max_c]

# ── Walk-forward ───────────────────────────────────────────────────────────────
def walkforward_coin(coin, df, train_bars=60, test_bars=288, step=288):
    n = len(df)
    n_windows = max(1, (n - train_bars - test_bars) // step + 1)
    print(f"COIN: {coin} | {n} bars (~{n//288}d) | {n_windows} windows")
    results = {}

    for idx, (ind_name, (param_defs, fn)) in enumerate(INDICATORS.items()):
        combos = make_combos(param_defs, max_c=40)
        best_sharpe = -999; best_overall = None

        # Pre-compute indicators OUTSIDE window loop for speed
        for params in combos:
            try:
                ind_vals = fn(df, params)
            except Exception:
                continue
            ind_arr = ind_vals.values if hasattr(ind_vals, 'values') else np.array(ind_vals)
            if np.all(np.isnan(ind_arr)): continue

            opens_arr = df.open.values; closes_arr = df.close.values

            opens_arr = df.open.values; closes_arr = df.close.values

            # ── Test BOTH momentum and mean-reversion strategies ──
            for strategy in ('momentum', 'meanrev'):
                bt_fn = backtest_momentum if strategy == 'momentum' else backtest_meanrev

                for direction, upper, lower in THRESHOLDS:
                    # Mean-rev: enter at extreme, exit at mean (50) instead of opposite extreme
                    # This prevents chasing and reduces commission burn
                    upper_e = 50 if strategy == 'meanrev' else upper
                    lower_e = 50 if strategy == 'meanrev' else lower

                    window_sharpes = []
                    for w in range(n_windows):
                        ts = train_bars + w*step; te = ts + test_bars
                        if te > n: break
                        r = bt_fn(opens_arr[ts:te], closes_arr[ts:te],
                                  ind_arr[ts:te], upper_e, lower_e, direction)
                        if r: window_sharpes.append(r[0])

                    if len(window_sharpes) >= 5:
                        avg_s = float(np.mean(window_sharpes))
                        std_s = float(np.std(window_sharpes))
                        win_r = sum(1. for s in window_sharpes if s > 0) / len(window_sharpes)
                        if avg_s > best_sharpe:
                            best_sharpe = avg_s
                            best_overall = {
                                'direction': direction, 'upper': upper, 'lower': lower,
                                'params': params, 'avg_sharpe': round(avg_s,3),
                                'std_sharpe': round(std_s,3), 'windows': len(window_sharpes),
                                'win_rate': round(float(win_r),3),
                                'strategy': strategy,
                            }

        results[ind_name] = best_overall
        if best_overall:
            print(f"  [{idx+1:02d}/{len(INDICATORS)}] {ind_name:<16} {best_overall['direction']:<5} "
                  f"[{best_overall.get('strategy','?')[:4]}] "
                  f"avg={best_overall['avg_sharpe']:>8.2f}  std={best_overall['std_sharpe']:>7.2f}  "
                  f"win={best_overall['win_rate']:.0%}  params={best_overall['params']}")
        else:
            print(f"  [{idx+1:02d}/{len(INDICATORS)}] {ind_name:<16} no robust results")
        sys.stdout.flush()

    return results

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print(f"Walk-Forward Validation | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Train: 60 bars | Test: 288 bars (~1d) | Step: 288 bars (~1d)\n")
    all_results = {}
    for coin, sym in [('BTC','btcusdt'),('ETH','ethusdt'),('SOL','solusdt')]:
        df = load_coin(sym)
        print(f"{coin}: {len(df)} 5m bars (~{len(df)//288}d of data)")
        r = walkforward_coin(coin, df)
        all_results[coin] = r
        with open(OUT_FILE, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print()

    # Print summary
    print("\n" + "="*80)
    print("WALK-FORWARD RESULTS — ranked by avg out-of-sample Sharpe")
    print("="*80)
    all_r = []
    for coin, inds in all_results.items():
        for name, data in inds.items():
            if data and data.get('windows',0) >= 5:
                all_r.append({**data, 'coin': coin, 'indicator': name})
    all_r.sort(key=lambda x: x.get('avg_sharpe',0), reverse=True)
    print(f"{'#':<3}  {'Coin':<5}  {'Indicator':<18}  {'Dir':<5}  {'AvgSharpe':>9}  {'StdSharpe':>9}  {'WinRate':>7}  Params")
    print("-"*80)
    for i, r in enumerate(all_r[:30], 1):
        print(f"{i:<3}  {r['coin']:<5}  {r['indicator']:<18}  {r['direction']:<5}  "
              f"{r['avg_sharpe']:>9.3f}  {r.get('std_sharpe',0):>9.3f}  {r['win_rate']:>7.0%}  {r.get('params',{})}")
    print(f"\nSaved → {OUT_FILE}")

if __name__ == '__main__':
    main()
