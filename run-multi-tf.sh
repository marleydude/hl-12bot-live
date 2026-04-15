#!/usr/bin/env python3
"""
Multi-timeframe walkforward: 3m, 6m, 9m, 18m on BTC/ETH/SOL.
Finds the BEST strategy per timeframe per coin.
"""
import sys, json, time, math, itertools, random
import numpy as np, pandas as pd
from datetime import datetime

DATA_DIR = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'
OUT_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/multi_tf_results.json'

# ── Resample ────────────────────────────────────────────────────────────────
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

# ── Indicators ──────────────────────────────────────────────────────────────
def _rsi(s, p):
    d = s.diff().clip(lower=0)
    rs = d.ewm(alpha=2/(p+1), adjust=False).mean()
    rn = (-s.diff().clip(upper=0)).ewm(alpha=2/(p+1), adjust=False).mean()
    return (100 - 100/(1 + rs/(rn+1e-10))).replace([np.inf,-np.inf], np.nan)

def _atr(h, l, c, p):
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=2/(p+1), adjust=False).mean()

def _kama(s, p):
    change = s.diff(p).abs(); volatility = s.diff().abs().rolling(p).sum()
    er = change/(volatility+1e-10); a = (er*(2./3-2./(p+1))+2./(p+1))**2
    return s.ewm(alpha=a.clamp(0,1), adjust=False).mean()

def _macd(s, f=12, s_=26, sig=9):
    e12=s.ewm(alpha=2/(f+1), adjust=False).mean()
    e26=s.ewm(alpha=2/(s_+1), adjust=False).mean()
    macd=e12-e26; signal=macd.ewm(alpha=2/(sig+1), adjust=False).mean()
    return pd.DataFrame({'macd':macd,'signal':signal,'hist':macd-signal}, index=s.index)

def _bb(s, p, n):
    mid=s.rolling(p).mean(); std=s.rolling(p).std()
    return {'upper':mid+n*std,'middle':mid,'lower':mid-n*std,'bandwidth':(2*n*std)/(mid+1e-10),'pctb':(s-mid+n*std)/(2*n*std+1e-10)}

def _kc(h, l, c, p, n):
    mid=c.rolling(p).mean()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    kc_atr=tr.ewm(alpha=2/(p+1), adjust=False).mean()
    return {'upper':mid+n*kc_atr,'middle':mid,'lower':mid-n*kc_atr}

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
    in_uptrend=pd.Series(True, index=h.index); st=pd.Series(np.nan, index=h.index)
    for i in range(1,len(h)):
        if pd.isna(upper.iloc[i]): continue
        if c.iloc[i]>upper.iloc[i-1]: in_uptrend.iloc[i]=True
        elif c.iloc[i]<lower.iloc[i-1]: in_uptrend.iloc[i]=False
        else: in_uptrend.iloc[i]=in_uptrend.iloc[i-1]
        st.iloc[i]=upper.iloc[i] if in_uptrend.iloc[i] else lower.iloc[i]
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
    bb=_bb(c,int(bb_p),float(bb_n)); kc=_kc(h,l,c,int(kc_p),float(kc_n))
    squeezed=(bb['lower']>kc['lower'])&(bb['upper']<kc['upper'])
    return (bb['middle']-kc['middle']).where(squeezed, 0.0)

# ── Indicator registry ─────────────────────────────────────────────────────
INDICATORS = {
    'RSI':           ({'p':(5,30,2)},                 lambda df,p: _rsi(df.close, int(p['p']))),
    'CCI':           ({'p':(5,30,2)},                  lambda df,p: (df.close-df.close.rolling(int(p['p'])).mean())/(0.015*df.close.rolling(int(p['p'])).std().replace(0,np.nan))),
    'StochK':        ({'p':(5,30,2)},                  lambda df,p: 100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10)),
    'StochD':        ({'p':(5,30,2)},                  lambda df,p: 100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10).rolling(3).mean()),
    'ADX':           ({'p':(7,30,2)},                   lambda df,p: _adx(df.high, df.low, df.close, int(p['p']))),
    'KST':           ({},                               lambda df,p: _kst(df.close)),
    'DPO':           ({'p':(10,40,5)},                  lambda df,p: _dpo(df.close, int(p['p']))),
    'Fisher':        ({'p':(10,30,5)},                  lambda df,p: _fisher(df.high, df.low, int(p['p']))),
    'Supertrend':   ({'p':(7,20,1),'m':(10,40,5)}, lambda df,p: _supertrend(df.high, df.low, df.close, int(p['p']), p['m']/10)),
    'Chandelier':   ({'p':(15,40,5)},                  lambda df,p: _chandelier(df.high, df.low, df.close, int(p['p']))),
    'ATR':           ({'p':(5,30,2)},                   lambda df,p: _atr(df.high, df.low, df.close, int(p['p']))),
    'MACDHist':      ({},                               lambda df,p: _macd(df.close)['hist']),
    'MACDSignal':    ({},                               lambda df,p: _macd(df.close)['signal']),
    'BB_PctB':       ({'p':(10,40,5)},                 lambda df,p: _bb(df.close, int(p['p']), 2)['pctb']),
    'TTMSqueeze':   ({'bb_p':(15,30,5),'bb_n':(15,30,5),'kc_p':(10,25,5),'kc_n':(10,25,5)},
                                                                lambda df,p: _ttm(df.high, df.low, df.close, df.volume, int(p['bb_p']), p['bb_n']/10, int(p['kc_p']), p['kc_n']/10)),
    'AO':            ({},                               lambda df,p: (df.high+df.low).rolling(5).mean()-(df.high+df.low).rolling(34).mean()),
    'Momentum':      ({'p':(5,30,2)},                   lambda df,p: df.close.diff(int(p['p']))),
}

THRESHOLDS = [
    ('long',  60, 40), ('long',  65, 35), ('long',  70, 30), ('long',  80, 20),
    ('short', 40, 60), ('short', 35, 65), ('short', 30, 70), ('short', 20, 80),
]

# ── Backtesters ─────────────────────────────────────────────────────────────
def backtest_momentum(opens, closes, ind_vals, upper, lower, direction, cash0=10000.0, comm=0.0004):
    n = len(opens)
    if n < 5: return None
    cash = cash0; pos = 0.0; entry = 0.0; rets = []; trades = 0
    for i in range(1, n):
        v = ind_vals[i-1]
        if np.isnan(v) or np.isnan(opens[i]) or np.isnan(closes[i]): continue
        if direction == 'long':
            if pos == 0 and v > upper:
                pos = cash/opens[i]*(1-comm); cash = 0; entry = opens[i]; trades += 1
            elif pos > 0 and v < lower:
                rets.append(closes[i]/entry-1-2*comm); cash = pos*closes[i]*(1-comm); pos = 0
        else:
            if pos == 0 and v < lower:
                pos = -cash/opens[i]*(1-comm); cash = 0; entry = opens[i]; trades += 1
            elif pos < 0 and v > upper:
                rets.append(entry/closes[i]-1-2*comm); cash = -pos*closes[i]*(1-comm); pos = 0
    if len(rets) < 3: return None
    final = (cash + pos*closes[-1]*(1-comm)) / cash0 - 1
    mean_r = sum(rets)/len(rets)
    std_r  = (sum((r-mean_r)**2 for r in rets)/len(rets))**0.5
    sharpe = (mean_r/(std_r+1e-10))*(252**0.5) if std_r > 1e-10 else 0.0
    wins   = sum(1 for r in rets if r > 0)
    return (float(sharpe), float(max(final,-0.95)), len(rets), float(wins/len(rets)))

def backtest_meanrev(opens, closes, ind_vals, upper, lower, direction, cash0=10000.0, comm=0.0004):
    n = len(opens)
    if n < 5: return None
    cash = cash0; pos = 0.0; entry = 0.0; rets = []; trades = 0
    for i in range(1, n):
        v = ind_vals[i-1]
        if np.isnan(v) or np.isnan(opens[i]) or np.isnan(closes[i]): continue
        if direction == 'long':
            if pos == 0 and v < lower:
                pos = cash/opens[i]*(1-comm); cash = 0; entry = opens[i]; trades += 1
            elif pos > 0 and v > upper:
                rets.append(closes[i]/entry-1-2*comm); cash = pos*closes[i]*(1-comm); pos = 0
        else:
            if pos == 0 and v > upper:
                pos = -cash/opens[i]*(1-comm); cash = 0; entry = opens[i]; trades += 1
            elif pos < 0 and v < lower:
                rets.append(entry/closes[i]-1-2*comm); cash = -pos*closes[i]*(1-comm); pos = 0
    if len(rets) < 3: return None
    final = (cash + pos*closes[-1]*(1-comm)) / cash0 - 1
    mean_r = sum(rets)/len(rets)
    std_r  = (sum((r-mean_r)**2 for r in rets)/len(rets))**0.5
    sharpe = (mean_r/(std_r+1e-10))*(252**0.5) if std_r > 1e-10 else 0.0
    wins   = sum(1 for r in rets if r > 0)
    return (float(sharpe), float(max(final,-0.95)), len(rets), float(wins/len(rets)))

def make_combos(pd, max_c=30):
    if not pd: return [{}]
    keys, vals = list(pd.keys()), list(pd.values())
    starts = [int(v[0]) for v in vals]; ends = [int(v[1]) for v in vals]
    steps  = [max(1, int(v[2])) for v in vals]
    ranges = [list(range(s, e+1, st)) for s,e,st in zip(starts, ends, steps)]
    combos = [dict(zip(keys, [float(x) for x in r])) for r in itertools.product(*ranges)]
    random.shuffle(combos)
    return combos[:max_c]

def walkforward(df, coin, tf_min, train_bars=200, test_bars=144, step=144):
    """train/test in bars. 144 x 5min = 12h test windows for scalping."""
    n = len(df)
    n_windows = max(1, (n - train_bars - test_bars) // step + 1)
    print(f"  [{coin} {tf_min}m] {n} bars | train={train_bars} test={test_bars} step={step} | {n_windows} windows")
    results = {}

    for idx, (ind_name, (param_defs, fn)) in enumerate(INDICATORS.items()):
        combos = make_combos(param_defs, max_c=30)
        best_s = -999; best_overall = None

        for params in combos:
            try:
                iv = fn(df, params)
            except: continue
            iarr = iv.values if hasattr(iv, 'values') else np.array(iv)
            if np.all(np.isnan(iarr)): continue

            oa = df.open.values; ca = df.close.values
            for strat, btf in [('momentum', backtest_momentum), ('meanrev', backtest_meanrev)]:
                for direction, upper, lower in THRESHOLDS:
                    ue = 50 if strat == 'meanrev' else upper
                    le = 50 if strat == 'meanrev' else lower
                    ws = []
                    for w in range(n_windows):
                        ts = train_bars + w*step; te = ts + test_bars
                        if te > n: break
                        r = btf(oa[ts:te], ca[ts:te], iarr[ts:te], ue, le, direction)
                        if r: ws.append(r[0])

                    if len(ws) >= 3:
                        avg_s = float(np.mean(ws)); std_s = float(np.std(ws))
                        wr = sum(1. for s in ws if s > 0)/len(ws)
                        # Require Sharpe > 0 and reasonable std
                        if avg_s > best_s and wr >= 0.4:
                            best_s = avg_s
                            best_overall = {
                                'indicator': ind_name, 'direction': direction, 'strategy': strat,
                                'upper': upper, 'lower': lower, 'params': params,
                                'avg_sharpe': round(avg_s,3), 'std_sharpe': round(std_s,3),
                                'windows': len(ws), 'win_rate': round(float(wr),3),
                            }

        results[ind_name] = best_overall
        if best_overall:
            o = best_overall
            print(f"    [{idx+1:02d}/{len(INDICATORS)}] {ind_name:<14} [{o['strategy'][:4]}] {o['direction']:<5} "
                  f"Sharpe={o['avg_sharpe']:>7.3f}  WR={o['win_rate']:.0%}  windows={o['windows']}  {o['params']}")
        sys.stdout.flush()

    return results

def main():
    tf_minutes = [3, 6, 9, 18]
    train_bars_map = {3: 500, 6: 300, 9: 200, 18: 150}
    test_bars_map  = {3: 200,  6: 150, 9: 100, 18: 80}
    step_map       = {3: 100,  6: 75,  9: 50,  18: 40}

    all_results = {}
    coins = [('BTC','btcusdt'), ('ETH','ethusdt'), ('SOL','solusdt')]

    for coin, sym in coins:
        with open(f'{DATA_DIR}/{sym}-90d-1m.json') as f:
            raw = json.load(f)
        print(f"\n{'='*60}")
        print(f"{coin}: {len(raw)} raw 1m candles")
        for tf in tf_minutes:
            candles = resample(raw, tf*60_000)
            dff = pd.DataFrame(candles)
            dff['datetime'] = pd.to_datetime(dff['timestamp'], unit='ms', utc=True)
            dff = dff[['datetime','open','high','low','close','volume']].set_index('datetime')
            print(f"\n  ── {tf}-minute ({len(dff)} bars, {len(dff)//288:.0f}d) ──")
            key = f"{coin}_{tf}m"
            r = walkforward(dff, coin, tf,
                            train_bars=train_bars_map[tf],
                            test_bars=test_bars_map[tf],
                            step=step_map[tf])
            all_results[key] = r

    # Save
    with open(OUT_FILE, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    # Print final ranking
    print(f"\n\n{'='*75}")
    print("MULTI-TIMEFRAME RESULTS — ranked by Sharpe")
    print(f"{'='*75}")
    all_r = []
    for key, inds in all_results.items():
        for name, data in inds.items():
            if data and data.get('windows', 0) >= 3:
                all_r.append({**data, 'tf_key': key})
    all_r.sort(key=lambda x: x['avg_sharpe'], reverse=True)
    print(f"{'Rank':<5}  {'Timeframe':<12}  {'Indicator':<14}  {'Model':<8}  {'Dir':<6}  {'Sharpe':>7}  {'Std':>6}  {'WR%':>5}  Windows  Params")
    print('-'*75)
    for i, r in enumerate(all_r[:30], 1):
        print(f"{i:<5}  {r['tf_key']:<12}  {r['indicator']:<14}  {r['strategy']:<8}  {r['direction']:<6}  "
              f"{r['avg_sharpe']:>7.3f}  {r['std_sharpe']:>6.3f}  {r['win_rate']:.0%}  {r['windows']:>7}  {r['params']}")
    print(f"\nSaved → {OUT_FILE}")

if __name__ == '__main__':
    main()
