#!/usr/bin/env python3
"""Test all indicators compute correctly."""
import sys, json, itertools, random
import numpy as np, pandas as pd

DATA = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data/btcusdt-90d-1m.json'

# Load sample data
with open(DATA) as f:
    raw = json.load(f)
candles = sorted(raw, key=lambda x: x['timestamp'])[:10000]
df = pd.DataFrame(candles)
df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
df = df[['datetime','open','high','low','close','volume']].set_index('datetime')

# Copy all indicator functions from run-all-tf.py
def _rsi(s, p):
    d = s.diff().clip(lower=0)
    rs = d.ewm(alpha=2/(p+1), adjust=False).mean()
    rn = (-s.diff().clip(upper=0)).ewm(alpha=2/(p+1), adjust=False).mean()
    return (100 - 100/(1 + rs/(rn+1e-10))).replace([np.inf,-np.inf], np.nan)

def _atr(h, l, c, p):
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=2/(p+1), adjust=False).mean()

def _williams(s, p):
    p=int(p); hh=s.rolling(p).max(); ll=s.rolling(p).min()
    return -100+200*(s-hh)/(hh-ll+1e-10)

def _kst(s, r1=10, r2=15, r3=20, r4=30, s_=10, sig=9):
    kst=(s.pct_change(r1)*100).rolling(s_).mean()*1+(s.pct_change(r2)*100).rolling(s_).mean()*2+(s.pct_change(r3)*100).rolling(s_).mean()*3+(s.pct_change(r4)*100).rolling(s_).mean()*4
    return kst-kst.rolling(sig).mean()

def _dpo(s, p):
    return s.shift(int(p//2+1))-s.rolling(p).mean()

def _fisher(h, l, p):
    hl=(h.rolling(p).max()+l.rolling(p).min())/2
    val=0.66*(h-hl)/(hl+1e-10)
    fish=val.clip(-0.999,0.999).replace(0,np.nan).ewm(alpha=0.1,adjust=False).mean()
    return 0.5*(2*fish-fish.shift(1))

def _supertrend(h, l, c, p, m):
    p=int(p); m=float(m); hl2=(h+l)/2; tr=_atr(h,l,c,p)
    upper=hl2+m*tr; lower=hl2-m*tr
    in_up=pd.Series(True,index=h.index); st=pd.Series(np.nan,index=h.index)
    for i in range(1,len(h)):
        if pd.isna(upper.iloc[i]): continue
        if c.iloc[i]>upper.iloc[i-1]: in_up.iloc[i]=True
        elif c.iloc[i]<lower.iloc[i-1]: in_up.iloc[i]=False
        else: in_up.iloc[i]=in_up.iloc[i-1]
        st.iloc[i]=upper.iloc[i] if in_up.iloc[i] else lower.iloc[i]
    return st

def _chandelier(h, l, c, p):
    p=int(p); up=h.rolling(p).max()-_atr(h,l,c,p); down=l.rolling(p).min()+_atr(h,l,c,p)
    trend=pd.Series(1,index=h.index)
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

def _ttm(h, l, c, v, bb_p, bb_n, kc_p, kc_n):
    bb_p=int(bb_p); bb_n=float(bb_n); kc_p=int(kc_p); kc_n=float(kc_n)
    mid=c.rolling(bb_p).mean(); std=c.rolling(bb_p).std()
    bb_u=mid+bb_n*std; bb_l=mid-bb_n*std
    kc_mid=c.rolling(kc_p).mean()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    kc_atr=tr.ewm(alpha=2/(kc_p+1), adjust=False).mean()
    kc_u=kc_mid+kc_n*kc_atr; kc_l=kc_mid-kc_n*kc_atr
    squeezed=(bb_l>kc_l)&(bb_u<kc_u)
    return (mid-kc_mid).where(squeezed, 0.0)

def _macd(s, f=12, ss=26, sig=9):
    e12=s.ewm(alpha=2/(f+1), adjust=False).mean(); e26=s.ewm(alpha=2/(ss+1), adjust=False).mean()
    macd=e12-e26; signal=macd.ewm(alpha=2/(sig+1), adjust=False).mean()
    return pd.DataFrame({'macd':macd,'signal':signal,'hist':macd-signal}, index=s.index)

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

def _fib(c, p):
    p=int(p); low=c.rolling(p).min(); high=c.rolling(p).max()
    return (c-low)/(high-low+1e-10)

def _psar(h, l, c, p):
    p=float(p); af=p; psar_val=float(c.iloc[0])
    up=True; ph=float(h.iloc[0]); pl=float(l.iloc[0]); result=[]
    for i in range(len(h)):
        if i<2: result.append(float(c.iloc[i])); continue
        psar_new=psar_val+af*(ph-psar_val) if up else psar_val-af*(psar_val-pl)
        if up and h.iloc[i]>ph: ph=float(h.iloc[i]); af=min(af+p,0.2)
        elif not up and l.iloc[i]<pl: pl=float(l.iloc[i]); af=min(af+p,0.2)
        if (up and l.iloc[i]<psar_new) or (not up and h.iloc[i]>psar_new):
            up=not up; af=p; psar_new=ph if up else pl
            if up: pl=min(pl,float(l.iloc[i]))
            else: ph=max(ph,float(h.iloc[i]))
        else:
            if up: pl=min(pl,float(l.iloc[i]))
            else: ph=max(ph,float(h.iloc[i]))
        psar_val=psar_new; result.append(psar_val)
    return pd.Series(result, index=h.index)

def _adx(h, l, c, p):
    plus_dm=h.diff().clip(lower=0); minus_dm=(-l.diff()).clip(lower=0)
    plus_dm=plus_dm.where(plus_dm>minus_dm, 0.); minus_dm=minus_dm.where(minus_dm>plus_dm, 0.)
    tr=_atr(h,l,c,1)
    plus_di=100*plus_dm.ewm(alpha=1/p, adjust=False).mean()/tr
    minus_di=100*minus_dm.ewm(alpha=1/p, adjust=False).mean()/tr
    dx=100*(plus_di-minus_di).abs()/(plus_di+minus_di+1e-10)
    return dx.ewm(alpha=1/p, adjust=False).mean()

def make_combos(pd_def, max_c=30):
    if not pd_def: return [{}]
    keys,vals=list(pd_def.keys()),list(pd_def.values())
    starts=[int(v[0]) for v in vals]; ends=[int(v[1]) for v in vals]; steps=[max(1,int(v[2])) for v in vals]
    ranges=[list(range(s,e+1,st)) for s,e,st in zip(starts,ends,steps)]
    combos=[dict(zip(keys,[float(x) for x in r])) for r in itertools.product(*ranges)]
    random.shuffle(combos)
    return combos[:max_c]

INDICATORS = {
    'RSI':         ({'p':(5,30,2)},              lambda df,p: _rsi(df.close, int(p['p']))),
    'CCI':          ({'p':(5,30,2)},               lambda df,p: (df.close-df.close.rolling(int(p['p'])).mean())/(0.015*df.close.rolling(int(p['p'])).std().replace(0,np.nan))),
    'StochK':      ({'p':(5,30,2)},               lambda df,p: 100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10)),
    'StochD':      ({'p':(5,30,2)},               lambda df,p: 100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10).rolling(3).mean()),
    'ADX':          ({'p':(7,30,2)},               lambda df,p: _adx(df.high, df.low, df.close, int(p['p']))),
    'KST':          ({'r1':(5,20,5),'r2':(10,25,5),'r3':(15,30,5),'r4':(20,40,5),'s_':(5,15,2),'sig':(5,15,2)},
                                                            lambda df,p: _kst(df.close, int(p['r1']), int(p['r2']), int(p['r3']), int(p['r4']), int(p['s_']), int(p['sig']))),
    'DPO':          ({'p':(10,40,5)},              lambda df,p: _dpo(df.close, int(p['p']))),
    'Fisher':       ({'p':(10,30,5)},              lambda df,p: _fisher(df.high, df.low, int(p['p']))),
    'Supertrend':  ({'p':(7,20,1),'m':(10,40,5)},lambda df,p: _supertrend(df.high, df.low, df.close, int(p['p']), p['m']/10)),
    'Chandelier':  ({'p':(15,40,5)},              lambda df,p: _chandelier(df.high, df.low, df.close, int(p['p']))),
    'ATR':          ({'p':(5,30,2)},               lambda df,p: _atr(df.high, df.low, df.close, int(p['p']))),
    'Momentum':    ({'p':(5,30,2)},              lambda df,p: df.close.diff(int(p['p']))),
    'ROC':           ({'p':(5,30,2)},               lambda df,p: df.close.pct_change(int(p['p']))*100),
    'WilliamsR':    ({'p':(5,30,2)},              lambda df,p: _williams(df.close, int(p['p']))),
    'MACDHist':    ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)},
                                                            lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['hist']),
    'MACDSignal': ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)},
                                                            lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['signal']),
    'MACD':         ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)},
                                                            lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['macd']),
    'AO':           ({'fast':(3,15,2),'slow':(15,40,5)},
                                                            lambda df,p: (df.high+df.low).rolling(int(p['fast'])).mean()-(df.high+df.low).rolling(int(p['slow'])).mean()),
    'PPO':          ({'f':(8,20,4),'ss':(20,40,5),'sig':(5,15,2)},
                                                            lambda df,p: _ppo(df.close, int(p['f']), int(p['ss']), int(p['sig']))),
    'BB_PctB':     ({'p':(10,50,5),'n':(1,4,1)},  lambda df,p: _bb(df.close, int(p['p']), int(p['n']))),
    'KC_Upper':   ({'p':(10,40,5),'n':(1,4,1)},   lambda df,p: _kc(df.high, df.low, df.close, int(p['p']), float(p['n']))['upper']),
    'KC_Lower':   ({'p':(10,40,5),'n':(1,4,1)},   lambda df,p: _kc(df.high, df.low, df.close, int(p['p']), float(p['n']))['lower']),
    'KC_Middle':  ({'p':(10,40,5),'n':(1,4,1)},   lambda df,p: _kc(df.high, df.low, df.close, int(p['p']), float(p['n']))['middle']),
    'VWAP':         ({'p':(5,30,5)},               lambda df,p: (df.high+df.low+df.close).rolling(int(p['p'])).mean()),
    'Donchian':    ({'p':(10,60,10)},             lambda df,p: (df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()+1e-10)),
    'TTMSqueeze': ({'bb_p':(10,30,5),'bb_n':(15,30,5),'kc_p':(10,25,5),'kc_n':(10,25,5)},
                                                            lambda df,p: _ttm(df.high, df.low, df.close, df.volume, int(p['bb_p']), p['bb_n']/10, int(p['kc_p']), p['kc_n']/10)),
    'Ichimoku':    ({'p1':(5,15,2),'p2':(20,40,5)},
                                                            lambda df,p: _ichimoku(df.high, df.low, df.close, int(p['p1']), int(p['p2']))),
    'ParabolicSAR':({'p':(1,5,1)},                 lambda df,p: _psar(df.high, df.low, df.close, p['p']/100)),
    'FibRetracement': ({'p':(20,80,10)},        lambda df,p: _fib(df.close, int(p['p']))),
    'InsideBar':    ({},                            lambda df,p: ((df.high.shift(1)<df.high)&(df.low.shift(1)>df.low)).astype(float)),
    'OBV':          ({},                            lambda df,p: (np.sign(df.close.diff())*df.volume.replace(0,np.nan)).cumsum().fillna(0)),
    'Highest':     ({'p':(5,40,5)},              lambda df,p: df.close.rolling(int(p['p'])).max()),
    'Lowest':      ({'p':(5,40,5)},              lambda df,p: df.close.rolling(int(p['p'])).min()),
}

print(f"Testing {len(INDICATORS)} indicators on {len(df)} bars of data...\n")
passed = failed = 0
for name, (param_defs, fn) in INDICATORS.items():
    combos = make_combos(param_defs, max_c=2) if param_defs else [{}]
    n_combos = len(make_combos(param_defs, 999)) if param_defs else 1
    try:
        result = fn(df, combos[0])
        arr = result.values if hasattr(result, 'values') else np.array(result)
        valid = int(np.sum(~np.isnan(arr)))
        print(f"  OK  {name:<18} params={str(combos[0])[:35]:<35} {n_combos:>4} combos  valid={valid}")
        passed += 1
    except Exception as e:
        print(f"  ERR {name:<18} {e}")
        failed += 1

print(f"\n{passed}/{len(INDICATORS)} passed, {failed} failed")
