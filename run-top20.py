#!/usr/bin/env python3
"""
Top 20 Hyperliquid Perps — Multi-Timeframe Walkforward Backtest
Timeframes: 3m, 6m, 9m, 18m | 40 TV Editor's Choice Indicators
"""
import sys, json, time, itertools, random, math, os
import numpy as np, pandas as pd

DATA_DIR = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'
OUT_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/top20_results.json'

def resample(candles, ms):
    by_id = {}
    for c in candles:
        bid = c['timestamp'] // ms
        if bid not in by_id:
            by_id[bid] = dict(timestamp=bid*ms, open=c['open'], high=c['high'], low=c['low'], close=c['close'], volume=c['volume'])
        else:
            b = by_id[bid]
            b['high'] = max(b['high'], c['high'])
            b['low'] = min(b['low'], c['low'])
            b['close'] = c['close']
            b['volume'] += c['volume']
    return sorted(by_id.values(), key=lambda x: x['timestamp'])

# ── Indicators ───────────────────────────────────────────────────────────────
def _ema(s, p): return s.ewm(span=p, adjust=False).mean()
def _rsi(s, p):
    d = s.diff().clip(lower=0)
    rs = d.ewm(alpha=2/(p+1), adjust=False).mean()
    rn = (-s.diff().clip(upper=0)).ewm(alpha=2/(p+1), adjust=False).mean()
    return (100 - 100/(1 + rs/(rn+1e-10))).replace([np.inf,-np.inf], np.nan)
def _atr(h, l, c, p):
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=2/(p+1), adjust=False).mean()
def _macd(s, f=12, ss=26, sig=9):
    e12=s.ewm(alpha=2/(f+1), adjust=False).mean(); e26=s.ewm(alpha=2/(ss+1), adjust=False).mean()
    macd=e12-e26; signal=macd.ewm(alpha=2/(sig+1), adjust=False).mean()
    return pd.DataFrame({'macd':macd,'signal':signal,'hist':macd-signal}, index=s.index)
def _adx(h, l, c, p):
    plus_dm = h.diff().clip(lower=0); minus_dm = (-l.diff()).clip(lower=0)
    plus_dm = plus_dm.where(plus_dm > minus_dm, 0.); minus_dm = minus_dm.where(minus_dm > plus_dm, 0.)
    tr = _atr(h,l,c,1)
    plus_di = 100*plus_dm.ewm(alpha=1/p, adjust=False).mean()/tr
    minus_di = 100*minus_dm.ewm(alpha=1/p, adjust=False).mean()/tr
    dx = 100*(plus_di-minus_di).abs()/(plus_di+minus_di+1e-10)
    return dx.ewm(alpha=1/p, adjust=False).mean()
def _kst(s, r1=10, r2=15, r3=20, r4=30, s_=10, sig=9):
    kst = (s.pct_change(r1)*100).rolling(s_).mean()*1+(s.pct_change(r2)*100).rolling(s_).mean()*2+(s.pct_change(r3)*100).rolling(s_).mean()*3+(s.pct_change(r4)*100).rolling(s_).mean()*4
    return kst - kst.rolling(sig).mean()
def _dpo(s, p):
    return s.shift(int(p//2+1)) - s.rolling(p).mean()
def _fisher(h, l, p):
    hl = (h.rolling(p).max()+l.rolling(p).min())/2
    val = 0.66*(h-hl)/(hl+1e-10)
    fish = val.clip(-0.999,0.999).replace(0,np.nan).ewm(alpha=0.1, adjust=False).mean()
    return 0.5*(2*fish - fish.shift(1))
def _supertrend(h, l, c, p, m):
    p=int(p); m=float(m); hl2=(h+l)/2; tr=_atr(h,l,c,p)
    upper=hl2+m*tr; lower=hl2-m*tr
    in_up=pd.Series(True, index=h.index); st=pd.Series(np.nan, index=h.index)
    for i in range(1,len(h)):
        if pd.isna(upper.iloc[i]): continue
        if c.iloc[i]>upper.iloc[i-1]: in_up.iloc[i]=True
        elif c.iloc[i]<lower.iloc[i-1]: in_up.iloc[i]=False
        else: in_up.iloc[i]=in_up.iloc[i-1]
        st.iloc[i]=upper.iloc[i] if in_up.iloc[i] else lower.iloc[i]
    return st
def _chandelier(h, l, c, p):
    p=int(p); up=h.rolling(p).max()-_atr(h,l,c,p); down=l.rolling(p).min()+_atr(h,l,c,p)
    trend=pd.Series(1, index=h.index)
    for i in range(p,len(h)):
        if c.iloc[i-p]<up.iloc[i-p]: trend.iloc[i]=-1
        elif c.iloc[i-p]>down.iloc[i-p]: trend.iloc[i]=1
        else: trend.iloc[i]=trend.iloc[i-1]
    return up.where(trend==1, down)
def _bb(s, p, n):
    mid=s.rolling(p).mean(); std=s.rolling(p).std()
    return (s-mid+n*std)/(2*n*std+1e-10)
def _kc(h, l, c, p, n):
    mid=c.rolling(p).mean()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    kc_atr=tr.ewm(alpha=2/(p+1), adjust=False).mean()
    return {'upper':mid+n*kc_atr,'middle':mid,'lower':mid-n*kc_atr}
def _ppo(s, f=12, ss=26, sig=9):
    fast=s.ewm(alpha=2/(f+1), adjust=False).mean()
    slow=s.ewm(alpha=2/(ss+1), adjust=False).mean()
    ppo=(fast-slow)/slow*100
    signal=ppo.ewm(alpha=2/(sig+1), adjust=False).mean()
    return pd.DataFrame({'ppo':ppo,'signal':signal,'hist':ppo-signal}, index=s.index)
def _ichimoku(h, l, c, p1=9, p2=26):
    h9=h.rolling(p1).max(); l9=l.rolling(p1).min()
    h26=h.rolling(p2).max(); l26=l.rolling(p2).min()
    tenkan=(h9+l9)/2; kijun=(h26+l26)/2
    span_a=((tenkan+kijun)/2).shift(p2)
    span_b=((h.rolling(52).max()+l.rolling(52).min())/2).shift(p2)
    return (span_a+span_b)/2
def _donchian_bo(h, l, c, p):
    hh = h.rolling(p).max(); ll = l.rolling(p).min()
    sig = np.where(c > hh.shift(), 1.0, np.where(c < ll.shift(), -1.0, 0.0))
    return pd.Series(sig, index=c.index)
def _fib(c, p):
    p=int(p); low=c.rolling(p).min(); high=c.rolling(p).max()
    return (c-low)/(high-low+1e-10)
def _williams(s, p):
    p=int(p); hh=s.rolling(p).max(); ll=s.rolling(p).min()
    return -100+200*(s-hh)/(hh-ll+1e-10)
def _ttm(h, l, c, bb_p, bb_n, kc_p, kc_n):
    mid=c.rolling(bb_p).mean(); std=c.rolling(bb_p).std()
    bb_u=mid+bb_n*std; bb_l=mid-bb_n*std
    kc_mid=c.rolling(kc_p).mean()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    kc_atr=tr.ewm(alpha=2/(kc_p+1), adjust=False).mean()
    kc_u=kc_mid+kc_n*kc_atr; kc_l=kc_mid-kc_n*kc_atr
    squeezed=(bb_l>kc_l)&(bb_u<kc_u)
    return (mid-kc_mid).where(squeezed, 0.0)

# ── NEW: TV Editor's Choice ──────────────────────────────────────────────────
def _wavetrend(h, l, c, ap, chlen):
    src = (h + l + c) / 3.0
    esa = _ema(src, ap); d = _ema((src - esa).abs(), ap)
    ci = (src - esa) / (0.015 * d + 1e-10); tci = _ema(ci, chlen)
    return tci - _ema(tci, 4)

def _qqe(s, rsi_p, sf, qqe_mult):
    rsi_val = _rsi(s, int(rsi_p)); rsi_ma = rsi_val.ewm(span=int(sf), adjust=False).mean()
    rsi_tr = rsi_ma.diff().abs().ewm(span=int(sf), adjust=False).mean()
    dar = float(qqe_mult) * rsi_tr.shift(1)
    ut, dt = pd.Series(np.nan, index=s.index), pd.Series(np.nan, index=s.index)
    nl, ns = rsi_ma - dar, rsi_ma + dar
    ut.iloc[0], dt.iloc[0] = nl.iloc[0], ns.iloc[0]
    for i in range(1, len(s)):
        ut.iloc[i] = max(ut.iloc[i-1], nl.iloc[i]) if rsi_ma.iloc[i] > ut.iloc[i-1] else nl.iloc[i]
        dt.iloc[i] = min(dt.iloc[i-1], ns.iloc[i]) if rsi_ma.iloc[i] < dt.iloc[i-1] else ns.iloc[i]
    ql = ut.where(rsi_ma > ut.shift(1), dt)
    return rsi_ma - ql

def _aroon(h, l, p):
    up = h.rolling(p).apply(lambda x: x[::-1].argmax() / (p-1) * 100, raw=True)
    dn = l.rolling(p).apply(lambda x: x[::-1].argmin() / (p-1) * 100, raw=True)
    return up - dn

def _mfi(h, l, c, v, p):
    tp = (h + l + c) / 3; mf = tp * v; d = mf.diff()
    pmf = d.clip(lower=0).rolling(int(p)).sum(); nmf = d.clip(upper=0).abs().rolling(int(p)).sum()
    return 100 - 100 / (1 + pmf / (nmf + 1e-10))

def _cmf(h, l, c, v, p):
    mfm = ((c - l) - (h - c)) / (h - l + 1e-10)
    return (mfm * v).rolling(int(p)).sum() / (v.rolling(int(p)).sum() + 1e-10)

def _vortex(h, l, c, p):
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1).rolling(int(p)).sum()
    vp = (h - l.shift()).abs().rolling(int(p)).sum() / tr
    vn = (l - h.shift()).abs().rolling(int(p)).sum() / tr
    return vp - vn

def _stoch_rsi(s, p, smooth):
    rv = _rsi(s, int(p)); rm, rx = rv.rolling(int(p)).min(), rv.rolling(int(p)).max()
    st = 100 * (rv - rm) / (rx - rm + 1e-10)
    return st.ewm(span=int(smooth), adjust=False).mean()

def _coppock(s, r1, r2, ep):
    return (s.pct_change(int(r1)) + s.pct_change(int(r2))).ewm(span=int(ep), adjust=False).mean()

def _trix(s, p, sp):
    e1 = _ema(s, int(p)); e2 = _ema(e1, int(p)); e3 = _ema(e2, int(p))
    t = e3.pct_change() * 100
    return t - t.ewm(span=int(sp), adjust=False).mean()

def _ultimate_osc(h, l, c, p1, p2, p3):
    pc = c.shift(); tr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
    bp = c - pd.concat([l, pc], axis=1).min(axis=1)
    def ra(p): return bp.rolling(int(p)).sum() / tr.rolling(int(p)).sum()
    return 100 * (4*ra(int(p1)) + 2*ra(int(p2)) + ra(int(p3))) / 7

def _lorentzian(h, l, c, f1_p=14, f2_ema1=10, f2_ema2=21, f2_sig=9,
                f3_p=20, f4_p=14, f5_p=9, lookback=200, k=8, n_forward=4):
    """Lorentzian Classification KNN"""
    n = len(c); k = min(k, lookback - 1); n_f = max(4, n_forward)
    delta = c.diff(); gain = delta.clip(lower=0); loss = (-delta.clip(upper=0))
    rsi = (100 - 100/(1 + gain.ewm(alpha=1/f1_p, adjust=False).mean() / (loss.ewm(alpha=1/f1_p, adjust=False).mean() + 1e-10))).replace([np.inf,-np.inf], np.nan)
    hlc3 = (h + l + c) / 3.0; wt = hlc3.ewm(span=f2_ema1, adjust=False).mean() - hlc3.ewm(span=f2_ema2, adjust=False).mean()
    wt_norm = ((wt + 50) / 100.0).clip(0, 1)
    tp = (h + l + c) / 3.0; tp_sma = tp.rolling(f3_p).mean()
    mad = tp.rolling(f3_p).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci_norm = (((tp - tp_sma) / (0.015 * mad + 1e-10) + 200) / 400.0).clip(0, 1)
    plus_dm = h.diff().clip(lower=0).where(h.diff() > (-l.diff()), 0.)
    minus_dm = (-l.diff()).clip(lower=0).where((-l.diff()) > h.diff(), 0.)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    adx_tr = tr.ewm(alpha=2/(f4_p+1), adjust=False).mean()
    plus_di = 100*plus_dm.ewm(alpha=1/f4_p, adjust=False).mean()/adx_tr
    minus_di = 100*minus_dm.ewm(alpha=1/f4_p, adjust=False).mean()/adx_tr
    dx = 100*(plus_di-minus_di).abs()/(plus_di+minus_di+1e-10)
    adx_norm = ((dx.ewm(alpha=1/f4_p, adjust=False).mean()) / 100.0).clip(0, 1)
    rsi9 = (100 - 100/(1 + gain.ewm(alpha=1/f5_p, adjust=False).mean() / (loss.ewm(alpha=1/f5_p, adjust=False).mean() + 1e-10))).replace([np.inf,-np.inf], np.nan)
    rsi9_norm = (rsi9 / 100.0).clip(0, 1); rsi_norm = (rsi / 100.0).clip(0, 1)
    c_vals = c.values; labels = np.full(n, 0, dtype=np.int32)
    for i in range(n_f, n):
        if c_vals[i] > c_vals[i - n_f]: labels[i] =  1
        elif c_vals[i] < c_vals[i - n_f]: labels[i] = -1
    f1v = rsi_norm.values; f2v = wt_norm.values; f3v = cci_norm.values; f4v = adx_norm.values; f5v = rsi9_norm.values
    result = np.full(n, np.nan)
    for i in range(lookback, n - n_f):
        feat_i = np.array([f1v[i], f2v[i], f3v[i], f4v[i], f5v[i]])
        if np.any(np.isnan(feat_i)): continue
        up_dists, dn_dists = [], []
        for j in range(i - lookback + 1, i):
            if j < 0 or (i - j) % 4 != 0: continue
            feat_j = np.array([f1v[j], f2v[j], f3v[j], f4v[j], f5v[j]])
            if np.any(np.isnan(feat_j)): continue
            d = float(np.log1p(np.abs(feat_i - feat_j).sum()))
            if labels[j] == 1 and len(up_dists) < k: up_dists.append(d)
            elif labels[j] == -1 and len(dn_dists) < k: dn_dists.append(d)
        if up_dists and dn_dists:
            denom = np.mean(up_dists) + np.mean(dn_dists) + 1e-10
            result[i] = (np.mean(dn_dists) - np.mean(up_dists)) / denom
    return pd.Series(result, index=c.index)

INDICATORS = {
    'RSI':          ({'p':(5,30,2)},            lambda df,p: _rsi(df.close, int(p['p']))),
    'MACD':         ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)}, lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['macd']),
    'ADX':          ({'p':(7,30,2)},            lambda df,p: _adx(df.high, df.low, df.close, int(p['p']))),
    'KST':          ({'r1':(5,20,5),'r2':(10,25,5),'r3':(15,30,5),'r4':(20,40,5)},
                                                     lambda df,p: _kst(df.close, int(p['r1']), int(p['r2']), int(p['r3']), int(p['r4']))),
    'DPO':          ({'p':(10,40,5)},           lambda df,p: _dpo(df.close, int(p['p']))),
    'Fisher':       ({'p':(10,30,5)},           lambda df,p: _fisher(df.high, df.low, int(p['p']))),
    'Supertrend':  ({'p':(7,20,1),'m':(10,40,5)}, lambda df,p: _supertrend(df.high, df.low, df.close, int(p['p']), p['m']/10)),
    'Chandelier':  ({'p':(15,40,5)},            lambda df,p: _chandelier(df.high, df.low, df.close, int(p['p']))),
    'ATR':          ({'p':(5,30,2)},            lambda df,p: _atr(df.high, df.low, df.close, int(p['p']))),
    'Momentum':    ({'p':(5,30,2)},             lambda df,p: df.close.diff(int(p['p']))),
    'ROC':          ({'p':(5,30,2)},            lambda df,p: df.close.pct_change(int(p['p']))*100),
    'WilliamsR':   ({'p':(5,30,2)},             lambda df,p: _williams(df.close, int(p['p']))),
    'AO':           ({'fast':(3,15,2),'slow':(15,40,5)},
                                                     lambda df,p: (df.high+df.low).rolling(int(p['fast'])).mean()-(df.high+df.low).rolling(int(p['slow'])).mean()),
    'BB_PctB':     ({'p':(10,50,5),'n':(1,4,1)}, lambda df,p: _bb(df.close, int(p['p']), int(p['n']))),
    'VWAP':         ({'p':(1,30,5)},            lambda df,p: (df.high+df.low+df.close).rolling(int(p['p'])).mean()),
    'DonchianBO':  ({'p':(10,60,10)},           lambda df,p: _donchian_bo(df.high, df.low, df.close, int(p['p']))),
    'TTMSqueeze':  ({'bb_p':(10,30,5),'bb_n':(15,30,5),'kc_p':(10,25,5),'kc_n':(10,25,5)},
                                                     lambda df,p: _ttm(df.high, df.low, df.close,
                                                                      int(p['bb_p']), p['bb_n']/10,
                                                                      int(p['kc_p']), p['kc_n']/10)),
    'OBV':          ({},                         lambda df,p: (np.sign(df.close.diff())*df.volume).cumsum().fillna(0)),
    'Lorentzian':  ({'f1_p':(7,21,2),'f2_ema1':(5,20,3),'f2_ema2':(15,35,5),
                     'f3_p':(10,30,5),'f4_p':(10,25,3),'f5_p':(5,21,2),
                     'lb':(100,200,100),'k':(4,12,2)},
                                                     lambda df,p: _lorentzian(df.high, df.low, df.close,
                                                                       f1_p=int(p['f1_p']), f2_ema1=int(p['f2_ema1']),
                                                                       f2_ema2=int(p['f2_ema2']), f3_p=int(p['f3_p']),
                                                                       f4_p=int(p['f4_p']), f5_p=int(p['f5_p']),
                                                                       lookback=int(p['lb']), k=int(p['k']))),
    'WaveTrend':   ({'ap':(5,20,3),'ch':(3,15,3)}, lambda df,p: _wavetrend(df.high, df.low, df.close,
                                                                       int(p['ap']), int(p['ch']))),
    'QQE':         ({'rsi_p':(5,20,3),'sf':(3,10,2),'qqe_m':(1.0,6.0,1.0)},
                                                     lambda df,p: _qqe(df.close, int(p['rsi_p']),
                                                                      int(p['sf']), float(p['qqe_m']))),
    'AroonOsc':    ({'p':(10,40,5)},             lambda df,p: _aroon(df.high, df.low, int(p['p']))),
    'MFI':         ({'p':(10,30,5)},             lambda df,p: _mfi(df.high, df.low, df.close,
                                                                   df.volume, int(p['p']))),
    'CMF':         ({'p':(10,40,5)},             lambda df,p: _cmf(df.high, df.low, df.close,
                                                                   df.volume, int(p['p']))),
    'Vortex':      ({'p':(10,40,5)},             lambda df,p: _vortex(df.high, df.low, df.close,
                                                                     int(p['p']))),
    'StochRSI':    ({'p':(7,21,2),'smooth':(3,10,2)},
                                                     lambda df,p: _stoch_rsi(df.close, int(p['p']), int(p['smooth']))),
    'Coppock':     ({'r1':(8,16,2),'r2':(10,20,3),'ema':(5,15,3)},
                                                     lambda df,p: _coppock(df.close,
                                                                          int(p['r1']), int(p['r2']),
                                                                          int(p['ema']))),
    'TRIX':        ({'p':(10,25,5),'sig':(5,15,2)},
                                                     lambda df,p: _trix(df.close, int(p['p']), int(p['sig']))),
    'UltimateOsc': ({'p1':(5,14,3),'p2':(15,28,3),'p3':(25,50,5)},
                                                     lambda df,p: _ultimate_osc(df.high, df.low, df.close,
                                                                               int(p['p1']), int(p['p2']),
                                                                               int(p['p3']))),
}

# Walk-forward TF params: (tf_min, train_bars, test_bars, step_bars)
TFS = [
    (3, 500, 200, 100),
    (6, 300, 150, 75),
    (9, 200, 100, 50),
    (18, 150, 80, 40),
]

THRESHOLDS = [
    ('long',  65, 35), ('long',  70, 30),
    ('short', 35, 65), ('short', 30, 70),
]

def bt(opens, closes, ind, upper, lower, direction, model='momentum', cash0=10000.0, comm=0.0004,
       trade_size=10.0, leverage=3):
    n = len(opens)
    if n < 5: return None
    notional = trade_size * leverage
    pos, pnl_total, rets = 0.0, 0.0, []
    for i in range(1, n):
        v = ind[i-1]
        if np.isnan(v) or np.isnan(opens[i]) or np.isnan(closes[i]): continue
        if model == 'meanrev':
            if direction == 'long':
                if pos == 0 and v < lower: pos = notional / opens[i] * (1 - comm)
                elif pos > 0 and v > upper:
                    pnl = pos * closes[i] * (1 - comm) - notional; pnl_total += pnl; rets.append(pnl/trade_size); pos = 0
            else:
                if pos == 0 and v > upper: pos = -notional / opens[i] * (1 - comm)
                elif pos < 0 and v < lower:
                    pnl = abs(pos) * closes[i] * (1 - comm) - notional; pnl_total += pnl; rets.append(pnl/trade_size); pos = 0
        else:  # momentum
            if direction == 'long':
                if pos == 0 and v > upper: pos = notional / opens[i] * (1 - comm)
                elif pos > 0 and v < lower:
                    pnl = pos * closes[i] * (1 - comm) - notional; pnl_total += pnl; rets.append(pnl/trade_size); pos = 0
            else:
                if pos == 0 and v < lower: pos = -notional / opens[i] * (1 - comm)
                elif pos < 0 and v > upper:
                    pnl = abs(pos) * closes[i] * (1 - comm) - notional; pnl_total += pnl; rets.append(pnl/trade_size); pos = 0
    if pos != 0 and n > 1:
        exit_val = abs(pos) * closes[-1] * (1 - comm)
        pnl_total += exit_val - notional
        rets.append(pnl_total / trade_size)
    if len(rets) < 3: return None
    m = sum(rets) / len(rets); s = (sum((r - m) ** 2 for r in rets) / len(rets)) ** 0.5
    sharpe = (m / (s + 1e-10)) * (252 ** 0.5)
    return (float(sharpe), float(max(pnl_total / (trade_size * len(rets)), -0.95)), len(rets), float(sum(1 for r in rets if r > 0) / len(rets)))

def make_combos(pd_def, max_c=5):
    if not pd_def: return [{}]
    keys,vals = list(pd_def.keys()),list(pd_def.values())
    starts=[int(v[0]) for v in vals]; ends=[int(v[1]) for v in vals]; steps=[max(1,int(v[2])) for v in vals]
    ranges=[list(range(s,e+1,st)) for s,e,st in zip(starts,ends,steps)]
    combos=[dict(zip(keys,[float(x) for x in r])) for r in itertools.product(*ranges)]
    random.shuffle(combos)
    return combos[:max_c]

def walkforward(df, coin, tf_min, train, test, step):
    n=len(df); n_win=max(1,(n-train-test)//step+1)
    if n_win < 2: return {}
    print(f"  [{coin} {tf_min}m] {n} bars | {n_win} windows")
    results={}
    for idx,(ind_name,(param_defs,fn)) in enumerate(INDICATORS.items()):
        combos = make_combos(param_defs, max_c=5)
        best_s=-999; best=None
        for params in combos:
            try: iv=fn(df, params)
            except: continue
            iarr=iv.values if hasattr(iv,'values') else np.array(iv)
            if np.all(np.isnan(iarr)): continue
            oa=df.open.values; ca=df.close.values
            for model in ('meanrev','momentum'):
                for direction,upper,lower in THRESHOLDS:
                    ue = 50 if model=='meanrev' else upper
                    le = 50 if model=='meanrev' else lower
                    ws=[]
                    for w in range(n_win):
                        ts=train+w*step; te=ts+test
                        if te>n: break
                        r=bt(oa[ts:te],ca[ts:te],iarr[ts:te],ue,le,direction,model)
                        if r: ws.append(r[0])
                    if len(ws)>=3:
                        avg_s=float(np.mean(ws)); std_s=float(np.std(ws))
                        wr=sum(1. for s in ws if s>0)/len(ws)
                        if avg_s>best_s and wr>=0.40:
                            best_s=avg_s
                            best={'indicator':ind_name,'direction':direction,'strategy':model,
                                  'params':params,'avg_sharpe':round(avg_s,3),'std_sharpe':round(std_s,3),
                                  'windows':len(ws),'win_rate':round(float(wr),3)}
        results[ind_name]=best
        if best:
            o=best
            print(f"    {ind_name:<14} [{o['strategy'][:4]}] {o['direction']:<5} Sharpe={o['avg_sharpe']:>7.3f}  WR={o['win_rate']:.0%}  n={o['windows']}  {o['params']}")
        sys.stdout.flush()
    return results

# ── MAIN ─────────────────────────────────────────────────────────────────────
def find_coins():
    """Scan data dir for valid *-90d-1m.json files > 1MB"""
    found = {}
    for f in os.listdir(DATA_DIR):
        if not f.endswith('-90d-1m.json'): continue
        path = os.path.join(DATA_DIR, f)
        if os.path.getsize(path) < 1_000_000: continue
        # Extract symbol: remove -90d-1m.json suffix
        sym = f.replace('-90d-1m.json', '')
        # Map to coin name
        coin = sym.replace('usdt', '').upper()
        if coin not in found or os.path.getsize(path) > os.path.getsize(os.path.join(DATA_DIR, found[coin].replace('-90d-1m.json','')+ '-90d-1m.json')):
            found[coin] = f
    return found

if __name__ == '__main__':
    coin_files = find_coins()
    # Prioritize top 20
    TOP20 = ["BTC", "ETH", "SOL", "HYPE", "TAO", "XRP", "ZEC", "FARTCOIN", "LIT", "XPL", "MON", "PUMP", "KPEPE", "SUI", "PAXG", "WLD", "BNB", "DOGE", "ENA", "AVAX"]
    
    coins_to_run = []
    for c in TOP20:
        if c in coin_files:
            coins_to_run.append((c, coin_files[c]))
    
    print(f"Starting backtest: {len(coins_to_run)} coins × {len(INDICATORS)} indicators × 4 timeframes")
    print(f"Timeframes: {', '.join(f'{t[0]}m' for t in TFS)}")
    print(f"Coins: {', '.join(c[0] for c in coins_to_run)}\n")
    
    all_results={}
    t0=time.time()

    for coin, fname in coins_to_run:
        t1=time.time()
        path = os.path.join(DATA_DIR, fname)
        with open(path) as f: raw=json.load(f)
        print(f"\n{'='*55}")
        print(f"{coin}: {len(raw)} raw 1m candles")
        coin_results={}
        for tf,train,test,step in TFS:
            candles=resample(raw, tf*60_000)
            dff=pd.DataFrame(candles)
            dff['datetime']=pd.to_datetime(dff['timestamp'],unit='ms',utc=True)
            dff=dff[['datetime','open','high','low','close','volume']].set_index('datetime')
            print(f"\n  ── {tf}m ({len(dff)} bars) ──")
            key=f"{coin}_{tf}m"
            coin_results[key]=walkforward(dff,coin,tf,train,test,step)
        all_results.update(coin_results)
        print(f"\n{coin} done in {time.time()-t1:.0f}s")
        with open(OUT_FILE,'w') as f: json.dump(all_results,f,indent=2,default=str)
        print(f"Saved checkpoint → {OUT_FILE}")

    with open(OUT_FILE,'w') as f: json.dump(all_results,f,indent=2,default=str)

    # Ranked summary
    print(f"\n\n{'='*80}")
    print(f"TOP 20 PERPS — 3m+6m+9m+18m | {len(INDICATORS)} Indicators")
    print(f"{'='*80}")
    all_r=[]
    for key,inds in all_results.items():
        for name,data in inds.items():
            if data: all_r.append({**data,'tf_key':key})
    all_r.sort(key=lambda x: x['avg_sharpe'], reverse=True)
    print(f"{'#':<4}  {'Timeframe':<12}  {'Indicator':<14}  {'Model':<8}  {'Dir':<6}  {'Sharpe':>7}  {'Std':>6}  {'WR%':>5}  Wins  Params")
    print('-'*80)
    for i,r in enumerate(all_r[:50],1):
        print(f"{i:<4}  {r['tf_key']:<12}  {r['indicator']:<14}  {r['strategy']:<8}  {r['direction']:<6}  "
              f"{r['avg_sharpe']:>7.3f}  {r['std_sharpe']:>6.3f}  {r['win_rate']:.0%}  {r['windows']:>4}  {r['params']}")
    print(f"\nSaved → {OUT_FILE}  |  Total time: {time.time()-t0:.0f}s")
