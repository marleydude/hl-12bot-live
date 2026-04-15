#!/usr/bin/env python3
"""BTC only — multi-timeframe walkforward"""
import sys, json, time, itertools, random
import numpy as np, pandas as pd

DATA_DIR = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'
OUT_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/multi_tf_results.json'

def resample(candles, ms):
    by_id = {}
    for c in candles:
        bid = c['timestamp'] // ms
        if bid not in by_id:
            by_id[bid] = {'timestamp': bid*ms, 'open': c['open'], 'high': c['high'],
                          'low': c['low'], 'close': c['close'], 'volume': c['volume']}
        else:
            b = by_id[bid]
            b['high'] = max(b['high'], c['high'])
            b['low']  = min(b['low'],  c['low'])
            b['close'] = c['close']
            b['volume'] += c['volume']
    return sorted(by_id.values(), key=lambda x: x['timestamp'])

def _rsi(s, p):
    d = s.diff().clip(lower=0)
    rs = d.ewm(alpha=2/(p+1), adjust=False).mean()
    rn = (-s.diff().clip(upper=0)).ewm(alpha=2/(p+1), adjust=False).mean()
    return (100 - 100/(1 + rs/(rn+1e-10))).replace([np.inf,-np.inf], np.nan)

def _atr(h, l, c, p):
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=2/(p+1), adjust=False).mean()

def _macd(s):
    e12=s.ewm(alpha=2/13, adjust=False).mean(); e26=s.ewm(alpha=2/27, adjust=False).mean()
    macd=e12-e26; signal=macd.ewm(alpha=2/10, adjust=False).mean()
    return pd.DataFrame({'macd':macd,'signal':signal,'hist':macd-signal}, index=s.index)

def _adx(h, l, c, p):
    plus_dm=h.diff().clip(lower=0); minus_dm=(-l.diff()).clip(lower=0)
    plus_dm=plus_dm.where(plus_dm>minus_dm, 0.); minus_dm=minus_dm.where(minus_dm>plus_dm, 0.)
    tr=_atr(h,l,c,1)
    plus_di=100*plus_dm.ewm(alpha=1/p, adjust=False).mean()/tr
    minus_di=100*minus_dm.ewm(alpha=1/p, adjust=False).mean()/tr
    dx=100*(plus_di-minus_di).abs()/(plus_di+minus_di+1e-10)
    return dx.ewm(alpha=1/p, adjust=False).mean()

def _kst(s):
    kst=(s.pct_change(10)*100).rolling(10).mean()*1+(s.pct_change(15)*100).rolling(10).mean()*2+(s.pct_change(20)*100).rolling(10).mean()*3+(s.pct_change(30)*100).rolling(10).mean()*4
    return kst-kst.rolling(9).mean()

def _dpo(s, p):
    return s.shift(int(p//2+1))-s.rolling(p).mean()

def _fisher(h, l, p):
    hl=(h.rolling(p).max()+l.rolling(p).min())/2
    val=0.66*(h-hl)/(hl+1e-10)
    fish=val.clip(-0.999,0.999).replace(0,np.nan).ewm(alpha=0.1, adjust=False).mean()
    return 0.5*(2*fish-fish.shift(1))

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

def _ttm(h, l, c, v, bb_p, bb_n, kc_p, kc_n):
    bb_p=int(bb_p); bb_n=float(bb_n); kc_p=int(kc_p); kc_n=float(kc_n)
    mid=c.rolling(bb_p).mean(); std=c.rolling(bb_p).std()
    bb_u=mid+bb_n*std; bb_l=mid-bb_n*std
    kc_mid=c.rolling(kc_p).mean()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    kc_atr=tr.ewm(alpha=2/(kc_p+1), adjust=False).mean()
    kc_u=kc_mid+kc_n*kc_atr; kc_l=kc_mid-kc_n*kc_atr
    sqz=(bb_l>kc_l)&(bb_u<kc_u)
    return (bb_mid-kc_mid).where(sqz, 0.0) if 'bb_mid' in dir() else pd.Series(0.0, index=c.index)

def _bb(s, p, n):
    mid=s.rolling(p).mean(); std=s.rolling(p).std()
    return {'pctb':(s-mid+n*std)/(2*n*std+1e-10)}

def INDICATORS():
    return {
        'RSI':         ({'p':(5,30,2)},            lambda df,p: _rsi(df.close, int(p['p']))),
        'CCI':          ({'p':(5,30,2)},             lambda df,p: (df.close-df.close.rolling(int(p['p'])).mean())/(0.015*df.close.rolling(int(p['p'])).std().replace(0,np.nan))),
        'StochK':      ({'p':(5,30,2)},             lambda df,p: 100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10)),
        'StochD':      ({'p':(5,30,2)},             lambda df,p: 100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10).rolling(3).mean()),
        'ADX':          ({'p':(7,30,2)},              lambda df,p: _adx(df.high, df.low, df.close, int(p['p']))),
        'KST':          ({},                           lambda df,p: _kst(df.close)),
        'DPO':          ({'p':(10,40,5)},             lambda df,p: _dpo(df.close, int(p['p']))),
        'Fisher':       ({'p':(10,30,5)},             lambda df,p: _fisher(df.high, df.low, int(p['p']))),
        'Supertrend': ({'p':(7,20,1),'m':(10,40,5)},lambda df,p: _supertrend(df.high, df.low, df.close, int(p['p']), p['m']/10)),
        'Chandelier': ({'p':(15,40,5)},             lambda df,p: _chandelier(df.high, df.low, df.close, int(p['p']))),
        'ATR':          ({'p':(5,30,2)},              lambda df,p: _atr(df.high, df.low, df.close, int(p['p']))),
        'MACDHist':     ({},                          lambda df,p: _macd(df.close)['hist']),
        'MACDSignal':  ({},                          lambda df,p: _macd(df.close)['signal']),
        'BB_PctB':     ({'p':(10,40,5)},            lambda df,p: _bb(df.close, int(p['p']), 2)['pctb']),
        'TTMSqueeze': ({}, lambda df,p: pd.Series(0.0, index=df.close.index)),  # placeholder
        'AO':           ({},                          lambda df,p: (df.high+df.low).rolling(5).mean()-(df.high+df.low).rolling(34).mean()),
        'Momentum':    ({'p':(5,30,2)},             lambda df,p: df.close.diff(int(p['p']))),
    }

THRESHOLDS = [
    ('long',  60, 40), ('long',  65, 35), ('long',  70, 30), ('long',  80, 20),
    ('short', 40, 60), ('short', 35, 65), ('short', 30, 70), ('short', 20, 80),
]

def bt_mom(opens, closes, ind, upper, lower, direction, cash0=10000.0, comm=0.0004):
    n = len(opens)
    if n < 5: return None
    cash=cash0; pos=0.0; entry=0.0; rets=[]; trades=0
    for i in range(1, n):
        v=ind[i-1]
        if np.isnan(v) or np.isnan(opens[i]) or np.isnan(closes[i]): continue
        if direction=='long':
            if pos==0 and v>upper: pos=cash/opens[i]*(1-comm); cash=0; entry=opens[i]; trades+=1
            elif pos>0 and v<lower: rets.append(closes[i]/entry-1-2*comm); cash=pos*closes[i]*(1-comm); pos=0
        else:
            if pos==0 and v<lower: pos=-cash/opens[i]*(1-comm); cash=0; entry=opens[i]; trades+=1
            elif pos<0 and v>upper: rets.append(entry/closes[i]-1-2*comm); cash=-pos*closes[i]*(1-comm); pos=0
    if len(rets)<3: return None
    final=(cash+pos*closes[-1]*(1-comm))/cash0-1
    m=sum(rets)/len(rets); s=(sum((r-m)**2 for r in rets)/len(rets))**0.5
    sharpe=(m/(s+1e-10))*(252**0.5)
    return (float(sharpe), float(max(final,-0.95)), len(rets), float(sum(1 for r in rets if r>0)/len(rets)))

def bt_mean(opens, closes, ind, upper, lower, direction, cash0=10000.0, comm=0.0004):
    n = len(opens)
    if n < 5: return None
    cash=cash0; pos=0.0; entry=0.0; rets=[]; trades=0
    for i in range(1, n):
        v=ind[i-1]
        if np.isnan(v) or np.isnan(opens[i]) or np.isnan(closes[i]): continue
        if direction=='long':
            if pos==0 and v<lower: pos=cash/opens[i]*(1-comm); cash=0; entry=opens[i]; trades+=1
            elif pos>0 and v>upper: rets.append(closes[i]/entry-1-2*comm); cash=pos*closes[i]*(1-comm); pos=0
        else:
            if pos==0 and v>upper: pos=-cash/opens[i]*(1-comm); cash=0; entry=opens[i]; trades+=1
            elif pos<0 and v<lower: rets.append(entry/closes[i]-1-2*comm); cash=-pos*closes[i]*(1-comm); pos=0
    if len(rets)<3: return None
    final=(cash+pos*closes[-1]*(1-comm))/cash0-1
    m=sum(rets)/len(rets); s=(sum((r-m)**2 for r in rets)/len(rets))**0.5
    sharpe=(m/(s+1e-10))*(252**0.5)
    return (float(sharpe), float(max(final,-0.95)), len(rets), float(sum(1 for r in rets if r>0)/len(rets)))

def make_combos(pd, max_c=30):
    if not pd: return [{}]
    keys, vals = list(pd.keys()), list(pd.values())
    starts=[int(v[0]) for v in vals]; ends=[int(v[1]) for v in vals]; steps=[max(1,int(v[2])) for v in vals]
    ranges=[list(range(s,e+1,st)) for s,e,st in zip(starts,ends,steps)]
    combos=[dict(zip(keys,[float(x) for x in r])) for r in itertools.product(*ranges)]
    random.shuffle(combos)
    return combos[:max_c]

def wf(df, coin, tf_min, train=200, test=144, step=144):
    n=len(df); n_win=max(1,(n-train-test)//step+1)
    print(f"  [{coin} {tf_min}m] {n} bars | train={train} test={test} step={step} | {n_win} windows")
    results={}

    for idx, (ind_name,(param_defs,fn)) in enumerate(INDICATORS().items()):
        combos=make_combos(param_defs, max_c=30)
        best_s=-999; best=None

        for params in combos:
            try: iv=fn(df,params)
            except: continue
            iarr=iv.values if hasattr(iv,'values') else np.array(iv)
            if np.all(np.isnan(iarr)): continue
            oa=df.open.values; ca=df.close.values

            for strat,btf in [('momentum',bt_mom),('meanrev',bt_mean)]:
                for direction,upper,lower in THRESHOLDS:
                    ue=50 if strat=='meanrev' else upper
                    le=50 if strat=='meanrev' else lower
                    ws=[]
                    for w in range(n_win):
                        ts=train+w*step; te=ts+test
                        if te>n: break
                        r=btf(oa[ts:te],ca[ts:te],iarr[ts:te],ue,le,direction)
                        if r: ws.append(r[0])
                    if len(ws)>=3:
                        avg_s=float(np.mean(ws)); std_s=float(np.std(ws))
                        wr=sum(1. for s in ws if s>0)/len(ws)
                        if avg_s>best_s and wr>=0.40:
                            best_s=avg_s
                            best={'indicator':ind_name,'direction':direction,'strategy':strat,
                                  'upper':upper,'lower':lower,'params':params,
                                  'avg_sharpe':round(avg_s,3),'std_sharpe':round(std_s,3),
                                  'windows':len(ws),'win_rate':round(float(wr),3)}

        results[ind_name]=best
        if best:
            o=best
            print(f"    [{idx+1:02d}/{len(INDICATORS())}] {ind_name:<14} [{o['strategy'][:4]}] {o['direction']:<5} "
                  f"Sharpe={o['avg_sharpe']:>7.3f}  WR={o['win_rate']:.0%}  wins={o['windows']}  {o['params']}")
        sys.stdout.flush()
    return results

# ── MAIN ─────────────────────────────────────────────────────────────────────
print("Multi-TF Walk-Forward | BTC |", flush=True)

with open(f'{DATA_DIR}/btcusdt-90d-1m.json') as f:
    raw = json.load(f)
print(f"BTC: {len(raw)} raw candles\n", flush=True)

t0=time.time()
configs = [(3,500,200,100),(6,300,150,75),(9,200,100,50),(18,150,80,40)]
all_results = {}

for tf,train,test,step in configs:
    candles=resample(raw, tf*60_000)
    dff=pd.DataFrame(candles)
    dff['datetime']=pd.to_datetime(dff['timestamp'],unit='ms',utc=True)
    dff=dff[['datetime','open','high','low','close','volume']].set_index('datetime')
    key=f"BTC_{tf}m"
    print(f"\n  ── {tf}-minute ({len(dff)} bars, {len(dff)//288:.0f}d) ──", flush=True)
    all_results[key]=wf(dff,'BTC',tf,train,test,step)

print(f"\nTotal time: {time.time()-t0:.0f}s", flush=True)

# Save
with open(OUT_FILE,'w') as f: json.dump(all_results,f,indent=2,default=str)

# Rank
all_r=[]
for key,inds in all_results.items():
    for name,data in inds.items():
        if data: all_r.append({**data,'tf_key':key})
all_r.sort(key=lambda x: x['avg_sharpe'], reverse=True)
print(f"\n{'='*75}")
print("BTC MULTI-TIMEFRAME — by Sharpe")
print(f"{'='*75}")
print(f"{'Rank':<5}  {'TF':<8}  {'Indicator':<14}  {'Model':<8}  {'Dir':<6}  {'Sharpe':>7}  {'Std':>6}  {'WR%':>5}  Wins  Params")
print('-'*75)
for i,r in enumerate(all_r[:25],1):
    print(f"{i:<5}  {r['tf_key']:<8}  {r['indicator']:<14}  {r['strategy']:<8}  {r['direction']:<6}  "
          f"{r['avg_sharpe']:>7.3f}  {r['std_sharpe']:>6.3f}  {r['win_rate']:.0%}  {r['windows']:>4}  {r['params']}")
print(f"\nSaved → {OUT_FILE}")
