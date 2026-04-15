#!/usr/bin/env python3
"""
TP/SL Trade Count Analysis — 12 Coins × ALL 29 Indicators
Fine-grained decoupled TP/SL: 0.2%—1.5%, step 0.1% (14×14 = 196 combos + baseline)
$10 margin × 3x leverage
"""
import json, time, itertools, os, sys
import numpy as np, pandas as pd

DATA_DIR = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'
OUT_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/tpsl_29ind_results.json'

def resample(candles, ms):
    by_id = {}
    for c in candles:
        bid = c['timestamp'] // ms
        if bid not in by_id:
            by_id[bid] = dict(timestamp=bid*ms, open=c['open'], high=c['high'], low=c['low'], close=c['close'], volume=c['volume'])
        else:
            b = by_id[bid]
            b['high'] = max(b['high'], c['high']); b['low'] = min(b['low'], c['low'])
            b['close'] = c['close']; b['volume'] += c['volume']
    return sorted(by_id.values(), key=lambda x: x['timestamp'])

def _ema(s, p): return s.ewm(span=p, adjust=False).mean()

def _atr(h, l, c, p):
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=2/(p+1), adjust=False).mean()

def _rsi(s, p):
    d = s.diff().clip(lower=0)
    rs = d.ewm(alpha=2/(p+1), adjust=False).mean()
    rn = (-s.diff().clip(upper=0)).ewm(alpha=2/(p+1), adjust=False).mean()
    return (100 - 100/(1 + rs/(rn+1e-10))).replace([np.inf,-np.inf], np.nan)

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

def _psar(h, l, c, step):
    step=float(step); af=step; psar_val=float(c.iloc[0])
    up=True; ph=float(h.iloc[0]); pl=float(l.iloc[0])
    result=[]
    for i in range(len(h)):
        if i<2: result.append(float(c.iloc[i])); continue
        psar_new=psar_val+af*(ph-psar_val) if up else psar_val-af*(psar_val-pl)
        if up and h.iloc[i]>ph: ph=float(h.iloc[i]); af=min(af+step,0.2)
        elif not up and l.iloc[i]<pl: pl=float(l.iloc[i]); af=min(af+step,0.2)
        if (up and l.iloc[i]<psar_new) or (not up and h.iloc[i]>psar_new):
            up=not up; af=step; psar_new=ph if up else pl
            if up: pl=min(pl,float(l.iloc[i]))
            else: ph=max(ph,float(h.iloc[i]))
        else:
            if up: pl=min(pl,float(l.iloc[i]))
            else: ph=max(ph,float(h.iloc[i]))
        psar_val=psar_new; result.append(psar_val)
    return pd.Series(result, index=h.index)

def _ttm(h, l, c, bb_p, bb_n, kc_p, kc_n):
    mid=c.rolling(bb_p).mean(); std=c.rolling(bb_p).std()
    bb_u=mid+bb_n*std; bb_l=mid-bb_n*std
    kc_mid=c.rolling(kc_p).mean()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    kc_atr=tr.ewm(alpha=2/(kc_p+1), adjust=False).mean()
    kc_u=kc_mid+kc_n*kc_atr; kc_l=kc_mid-kc_n*kc_atr
    squeezed=(bb_l>kc_l)&(bb_u<kc_u)
    return (mid-kc_mid).where(squeezed, 0.0)

def _wavetrend(h, l, c, ap, chlen):
    src = (h + l + c) / 3.0
    esa = _ema(src, int(ap)); d = _ema((src - esa).abs(), int(ap))
    ci = (src - esa) / (0.015 * d + 1e-10); tci = _ema(ci, int(chlen))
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
    up = h.rolling(int(p)).apply(lambda x: x[::-1].argmax() / (p-1) * 100, raw=True)
    dn = l.rolling(int(p)).apply(lambda x: x[::-1].argmin() / (p-1) * 100, raw=True)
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

def _ao(h, l, fast, slow):
    return ((h+l)/2.0).rolling(int(fast)).mean() - ((h+l)/2.0).rolling(int(slow)).mean()

# ALL 29 INDICATORS
INDICATORS = {
    'RSI':          ({'p':(5,30,5)},            lambda df,p: _rsi(df.close, int(p['p']))),
    'MACD':         ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)}, lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['macd']),
    'ADX':          ({'p':(7,30,5)},            lambda df,p: _adx(df.high, df.low, df.close, int(p['p']))),
    'KST':          ({'r1':(5,20,5),'r2':(10,25,5),'r3':(15,30,5),'r4':(20,40,5)},
                                                     lambda df,p: _kst(df.close, int(p['r1']), int(p['r2']), int(p['r3']), int(p['r4']))),
    'DPO':          ({'p':(10,40,5)},           lambda df,p: _dpo(df.close, int(p['p']))),
    'Fisher':       ({'p':(10,30,5)},           lambda df,p: _fisher(df.high, df.low, int(p['p']))),
    'Supertrend':  ({'p':(7,20,1),'m':(10,40,5)}, lambda df,p: _supertrend(df.high, df.low, df.close, int(p['p']), p['m']/10)),
    'Chandelier':  ({'p':(15,40,5)},            lambda df,p: _chandelier(df.high, df.low, df.close, int(p['p']))),
    'ATR':          ({'p':(5,30,5)},            lambda df,p: _atr(df.high, df.low, df.close, int(p['p']))),
    'Momentum':    ({'p':(5,30,5)},             lambda df,p: df.close.diff(int(p['p']))),
    'WilliamsR':   ({'p':(5,30,5)},             lambda df,p: _williams(df.close, int(p['p']))),
    'AO':           ({'fast':(3,15,3),'slow':(15,40,5)},
                                                     lambda df,p: _ao(df.high, df.low, int(p['fast']), int(p['slow']))),
    'BB_PctB':     ({'p':(10,50,5),'n':(1,4,1)}, lambda df,p: _bb(df.close, int(p['p']), int(p['n']))),
    'VWAP':         ({'p':(1,30,5)},            lambda df,p: (df.high+df.low+df.close).rolling(int(p['p'])).mean()),
    'DonchianBO':  ({'p':(10,60,10)},           lambda df,p: _donchian_bo(df.high, df.low, df.close, int(p['p']))),
    'TTMSqueeze':  ({'bb_p':(10,30,5),'bb_n':(15,30,5),'kc_p':(10,25,5),'kc_n':(10,25,5)},
                                                     lambda df,p: _ttm(df.high, df.low, df.close,
                                                                      int(p['bb_p']), p['bb_n']/10,
                                                                      int(p['kc_p']), p['kc_n']/10)),
    'ParabolicSAR':({'p':(1,5,1)},              lambda df,p: _psar(df.high, df.low, df.close, p['p']/100)),
    'OBV':          ({},                         lambda df,p: (np.sign(df.close.diff())*df.volume).cumsum().fillna(0)),
    'WaveTrend':   ({'ap':(5,20,3),'ch':(3,15,3)}, lambda df,p: _wavetrend(df.high, df.low, df.close,
                                                                       int(p['ap']), int(p['ch']))),
    'QQE':         ({'rsi_p':(5,20,5),'sf':(3,10,2),'qqe_m':(1.0,6.0,1.0)},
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
    'PPO':          ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)},
                                                     lambda df,p: _ppo(df.close, int(p['f']), int(p['ss']), int(p['sig']))['ppo']),
}

def bt_count(opens, highs, lows, closes, ind, upper, lower, direction, model,
             tp_pct, sl_pct, trade_size=10.0, leverage=3, comm=0.0004):
    n = len(opens)
    if n < 5: return None
    notional = trade_size * leverage
    pos, entry_price, pnl_total, rets, trade_count = 0.0, 0.0, 0.0, [], 0
    
    for i in range(1, n):
        v = ind[i-1]
        if np.isnan(v): continue
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        
        if pos > 0:  # LONG
            if sl_pct > 0 and l <= entry_price * (1 - sl_pct/100):
                pnl = pos * entry_price * (1 - sl_pct/100) * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
            if tp_pct > 0 and h >= entry_price * (1 + tp_pct/100):
                pnl = pos * entry_price * (1 + tp_pct/100) * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
            long_exit = (model=='meanrev' and v > upper) or (model=='momentum' and v < lower)
            if long_exit:
                pnl = pos * c * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
        elif pos < 0:  # SHORT
            if sl_pct > 0 and h >= entry_price * (1 + sl_pct/100):
                pnl = abs(pos) * entry_price * (1 - sl_pct/100) * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
            if tp_pct > 0 and l <= entry_price * (1 - tp_pct/100):
                pnl = abs(pos) * entry_price * (1 + tp_pct/100) * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
            short_exit = (model=='meanrev' and v < lower) or (model=='momentum' and v > upper)
            if short_exit:
                pnl = abs(pos) * c * (1 - comm) - notional
                pnl_total += pnl; rets.append(pnl/trade_size); pos = 0; trade_count += 1; continue
        
        if pos == 0:
            if model == 'meanrev':
                if direction == 'long' and v < lower:
                    pos = notional / o * (1 - comm); entry_price = o; trade_count += 1
                elif direction == 'short' and v > upper:
                    pos = -notional / o * (1 - comm); entry_price = o; trade_count += 1
            else:
                if direction == 'long' and v > upper:
                    pos = notional / o * (1 - comm); entry_price = o; trade_count += 1
                elif direction == 'short' and v < lower:
                    pos = -notional / o * (1 - comm); entry_price = o; trade_count += 1
    
    if pos > 0:
        pnl = pos * closes[-1] * (1 - comm) - notional
        pnl_total += pnl; rets.append(pnl/trade_size)
    elif pos < 0:
        pnl = abs(pos) * closes[-1] * (1 - comm) - notional
        pnl_total += pnl; rets.append(pnl/trade_size)
    
    if not rets: return None
    m = np.mean(rets); s = np.std(rets) if len(rets) > 1 else 1e-10
    sharpe = (m / (s + 1e-10)) * (252 ** 0.5)
    return {
        'sharpe': round(sharpe, 3), 'win_rate': round(sum(1 for r in rets if r > 0) / len(rets), 3),
        'trades': trade_count, 'wins': sum(1 for r in rets if r > 0), 'losses': sum(1 for r in rets if r <= 0),
        'avg_pnl_pct': round(m, 3),
    }

TFS = [(3, 500, 200, 100), (6, 300, 150, 75), (9, 200, 100, 50)] # 3 TFs for speed
THRESHOLDS = [('long', 65, 35), ('long', 70, 30), ('short', 35, 65), ('short', 30, 70)]

# Decoupled TP/SL: 0.2%—1.5%, step 0.1%
TP_VALS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
SL_VALS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
TPSLS = [(tp, sl) for tp in TP_VALS for sl in SL_VALS]
TPSLS.append((0.0, 0.0))

def make_combos(pd_def, max_c=3):
    if not pd_def: return [{}]
    keys,vals = list(pd_def.keys()),list(pd_def.values())
    ranges = [list(range(int(v[0]), int(v[1])+1, max(1,int(v[2])))) for v in vals]
    combos = [dict(zip(keys, [float(x) for x in r])) for r in itertools.product(*ranges)]
    np.random.shuffle(combos)
    return combos[:max_c]

def find_coins():
    found = {}
    for f in os.listdir(DATA_DIR):
        if not f.endswith('-90d-1m.json'): continue
        path = os.path.join(DATA_DIR, f)
        if os.path.getsize(path) < 1_000_000: continue
        sym = f.replace('-90d-1m.json', '').replace('usdt', '').upper()
        if sym not in found or os.path.getsize(path) > os.path.getsize(os.path.join(DATA_DIR, found[sym])):
            found[sym] = f
    return found

if __name__ == '__main__':
    TOP20 = ["BTC", "ETH", "SOL", "TAO", "XRP", "ZEC", "SUI", "WLD", "BNB", "DOGE", "ENA", "AVAX"]
    coin_files = find_coins()
    coins = [(c, coin_files[c]) for c in TOP20 if c in coin_files]
    
    print(f"TP/SL Analysis: {len(coins)} coins × {len(INDICATORS)} indicators × 3 TFs × {len(TPSLS)} TP/SL configs")
    print(f"TP range: {TP_VALS[0]}% — {TP_VALS[-1]}%, step 0.1%")
    print(f"SL range: {SL_VALS[0]}% — {SL_VALS[-1]}%, step 0.1%")
    print(f"Trade size: $10 × 3x | Commission: 0.04%\n")
    
    all_results = {}; flat_results = []; t0 = time.time()
    
    for coin, fname in coins:
        with open(os.path.join(DATA_DIR, fname)) as f: raw = json.load(f)
        coin_t0 = time.time()
        print(f"\n{'='*60}\n{coin}")
        
        for tf, train, test, step in TFS:
            candles = resample(raw, tf*60_000)
            df = pd.DataFrame(candles)
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
            df = df[['datetime','open','high','low','close','volume']].set_index('datetime')
            
            n = len(df); n_win = max(1, (n-train-test)//step+1)
            print(f"\n  ── {tf}m ({n} bars, {n_win} windows) ──")
            
            for ind_name, (param_defs, fn) in INDICATORS.items():
                combos = make_combos(param_defs, max_c=3)
                best_overall = None; best_sharpe = -999
                
                for params in combos:
                    try: iv = fn(df, params)
                    except: continue
                    iarr = iv.values
                    if np.all(np.isnan(iarr)): continue
                    
                    for model in ('meanrev', 'momentum'):
                        for direction, upper, lower in THRESHOLDS:
                            for tp, sl in TPSLS:
                                ws = []
                                for w in range(n_win):
                                    ts = train + w*step; te = ts+test
                                    if te > n: break
                                    r = bt_count(df.open.values[ts:te], df.high.values[ts:te],
                                               df.low.values[ts:te], df.close.values[ts:te],
                                               iarr[ts:te], upper, lower, direction, model, tp, sl)
                                    if r: ws.append(r)
                                
                                if len(ws) >= 3:
                                    avg_sharpe = np.mean([x['sharpe'] for x in ws])
                                    total_trades = sum(x['trades'] for x in ws)
                                    avg_wr = np.mean([x['win_rate'] for x in ws])
                                    
                                    if avg_sharpe > best_sharpe and total_trades >= 10:
                                        best_sharpe = avg_sharpe
                                        best_overall = {
                                            'coin': coin, 'tf': tf, 'ind': ind_name,
                                            'model': model, 'dir': direction, 'params': params,
                                            'tp': tp, 'sl': sl, 'sharpe': round(avg_sharpe, 3),
                                            'win_rate': round(avg_wr, 3), 'total_trades': total_trades,
                                            'windows': len(ws),
                                            'avg_pnl': round(np.mean([x['avg_pnl_pct'] for x in ws]), 3),
                                        }
                
                if best_overall:
                    r = best_overall
                    tp_str = f"TP{r['tp']:.1f}/SL{r['sl']:.1f}" if r['tp'] > 0 else "No TP/SL"
                    print(f"    {r['ind']:<12} {r['model'][:4]:<4} {r['dir']:<5} | "
                          f"Sharpe={r['sharpe']:>7.3f} WR={r['win_rate']:.0%} | "
                          f"Trades={r['total_trades']:>5} Wins={r['total_trades']*r['win_rate']:>4.0f} | "
                          f"{tp_str:<13} | {r['params']}")
                    all_results[f"{r['coin']}_{r['tf']}m_{r['ind']}"] = r
                    flat_results.append(r)
                else:
                    print(f"    {ind_name:<12} — no qualifying config")
                sys.stdout.flush()
        
        print(f"\n{coin} done in {time.time()-coin_t0:.0f}s")
        sys.stdout.flush()
        with open(OUT_FILE, 'w') as f: json.dump({'all': all_results, 'flat': flat_results}, f, indent=2, default=str)
    
    with open(OUT_FILE, 'w') as f: json.dump({'all': all_results, 'flat': flat_results}, f, indent=2, default=str)
    
    print(f"\n\n{'='*110}")
    print(f"TOP 20 BY TRADE VOLUME")
    print(f"{'='*110}")
    sorted_vol = sorted(flat_results, key=lambda x: x['total_trades'], reverse=True)[:20]
    for i, r in enumerate(sorted_vol, 1):
        tp_str = f"TP{r['tp']:.1f}/SL{r['sl']:.1f}" if r['tp'] > 0 else "None"
        print(f"{i:<3} {r['coin']:<6} {r['tf']}m {r['ind']:<12} {r['model'][:4]:<4} {r['dir']:<5} "
              f"{tp_str:<13} {r['total_trades']:>7} {r['total_trades']*r['win_rate']:>5.0f} {r['win_rate']:.0%} "
              f"{r['sharpe']:>8.1f}  {r['params']}")
    
    print(f"\n\n{'='*110}")
    print(f"TOP 20 BY SHARPE")
    print(f"{'='*110}")
    sorted_sharpe = sorted(flat_results, key=lambda x: x['sharpe'], reverse=True)[:20]
    for i, r in enumerate(sorted_sharpe, 1):
        tp_str = f"TP{r['tp']:.1f}/SL{r['sl']:.1f}" if r['tp'] > 0 else "None"
        print(f"{i:<3} {r['coin']:<6} {r['tf']}m {r['ind']:<12} {r['model'][:4]:<4} {r['dir']:<5} "
              f"{tp_str:<13} {r['total_trades']:>7} {r['total_trades']*r['win_rate']:>5.0f} {r['win_rate']:.0%} "
              f"{r['sharpe']:>8.1f}  {r['params']}")
    
    print(f"\n--- KEY FINDINGS ---")
    tp_used = [r for r in flat_results if r['tp'] > 0]
    print(f"TP/SL preferred: {len(tp_used)}/{len(flat_results)}")
    if tp_used:
        print(f"Most common TP: {max(set(r['tp'] for r in tp_used), key=lambda x: sum(1 for r in tp_used if r['tp']==x)):.1f}%")
        print(f"Most common SL: {max(set(r['sl'] for r in tp_used), key=lambda x: sum(1 for r in tp_used if r['sl']==x)):.1f}%")
    
    print(f"\nSaved → {OUT_FILE}  |  Total time: {(time.time()-t0)/60:.1f} min")
