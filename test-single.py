#!/usr/bin/env python3
"""Test single coin/TF to check runtime."""
import sys, json, time, itertools, random
import numpy as np, pandas as pd

DATA_DIR = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'

def resample(candles, ms):
    by_id = {}
    for c in candles:
        bid = c['timestamp'] // ms
        if bid not in by_id:
            by_id[bid] = dict(timestamp=bid*ms, open=c['open'], high=c['high'],
                              low=c['low'], close=c['close'], volume=c['volume'])
        else:
            b = by_id[bid]
            b['high'] = max(b['high'], c['high'])
            b['low'] = min(b['low'], c['low'])
            b['close'] = c['close']
            b['volume'] += c['volume']
    return sorted(by_id.values(), key=lambda x: x['timestamp'])

# Indicators (copy from run-all-tf.py)
def _rsi(s, p):
    d = s.diff().clip(lower=0)
    rs = d.ewm(alpha=2/(p+1), adjust=False).mean()
    rn = (-s.diff().clip(upper=0)).ewm(alpha=2/(p+1), adjust=False).mean()
    return (100 - 100/(1 + rs/(rn+1e-10))).replace([np.inf,-np.inf], np.nan)

def _atr(h, l, c, p):
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=2/(p+1), adjust=False).mean()

def _williams(s, p):
    p = int(p); hh = s.rolling(p).max(); ll = s.rolling(p).min()
    return -100 + 200 * (s - hh) / (hh - ll + 1e-10)

def _kst(s, r1=10, r2=15, r3=20, r4=30, s_=10, sig=9):
    kst = ((s.pct_change(r1)*100).rolling(s_).mean() * 1 +
           (s.pct_change(r2)*100).rolling(s_).mean() * 2 +
           (s.pct_change(r3)*100).rolling(s_).mean() * 3 +
           (s.pct_change(r4)*100).rolling(s_).mean() * 4)
    return kst - kst.rolling(sig).mean()

def _dpo(s, p):
    return s.shift(int(p//2+1)) - s.rolling(p).mean()

def _fisher(h, l, p):
    hl = (h.rolling(p).max() + l.rolling(p).min()) / 2
    val = 0.66 * (h - hl) / (hl + 1e-10)
    fish = val.clip(-0.999, 0.999).replace(0, np.nan).ewm(alpha=0.1, adjust=False).mean()
    return 0.5 * (2*fish - fish.shift(1))

def _supertrend(h, l, c, p, m):
    p = int(p); m = float(m); hl2 = (h+l)/2; tr = _atr(h,l,c,p)
    upper = hl2 + m*tr; lower = hl2 - m*tr
    in_up = pd.Series(True, index=h.index); st = pd.Series(np.nan, index=h.index)
    for i in range(1, len(h)):
        if pd.isna(upper.iloc[i]): continue
        if c.iloc[i] > upper.iloc[i-1]: in_up.iloc[i] = True
        elif c.iloc[i] < lower.iloc[i-1]: in_up.iloc[i] = False
        else: in_up.iloc[i] = in_up.iloc[i-1]
        st.iloc[i] = upper.iloc[i] if in_up.iloc[i] else lower.iloc[i]
    return st

def _chandelier(h, l, c, p):
    p = int(p)
    up = h.rolling(p).max() - _atr(h,l,c,p)
    down = l.rolling(p).min() + _atr(h,l,c,p)
    trend = pd.Series(1, index=h.index)
    for i in range(p, len(h)):
        if c.iloc[i-p] < up.iloc[i-p]: trend.iloc[i] = -1
        elif c.iloc[i-p] > down.iloc[i-p]: trend.iloc[i] = 1
        else: trend.iloc[i] = trend.iloc[i-1]
    return up.where(trend==1, down)

def _macd(s, f=12, ss=26, sig=9):
    e12 = s.ewm(alpha=2/(f+1), adjust=False).mean()
    e26 = s.ewm(alpha=2/(ss+1), adjust=False).mean()
    macd = e12 - e26
    signal = macd.ewm(alpha=2/(sig+1), adjust=False).mean()
    return pd.DataFrame({'macd': macd, 'signal': signal, 'hist': macd - signal}, index=s.index)

def _ppo(s, f=12, ss=26, sig=9):
    fast = s.ewm(alpha=2/(f+1), adjust=False).mean()
    slow = s.ewm(alpha=2/(ss+1), adjust=False).mean()
    ppo = (fast - slow) / slow * 100
    signal = ppo.ewm(alpha=2/(sig+1), adjust=False).mean()
    return pd.DataFrame({'ppo': ppo, 'signal': signal, 'hist': ppo - signal}, index=s.index)

def _adx(h, l, c, p):
    plus_dm = h.diff().clip(lower=0); minus_dm = (-l.diff()).clip(lower=0)
    plus_dm = plus_dm.where(plus_dm > minus_dm, 0.)
    minus_dm = minus_dm.where(minus_dm > plus_dm, 0.)
    tr = _atr(h, l, c, 1)
    plus_di = 100 * plus_dm.ewm(alpha=1/p, adjust=False).mean() / tr
    minus_di = 100 * minus_dm.ewm(alpha=1/p, adjust=False).mean() / tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    return dx.ewm(alpha=1/p, adjust=False).mean()

INDICATORS = {
    'RSI':         ({'p': (5,30,2)},             lambda df,p: _rsi(df.close, int(p['p']))),
    'CCI':          ({'p': (5,30,2)},              lambda df,p: (df.close-df.close.rolling(int(p['p'])).mean())/(0.015*df.close.rolling(int(p['p'])).std().replace(0,np.nan))),
    'StochK':      ({'p': (5,30,2)},              lambda df,p: 100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10)),
    'StochD':      ({'p': (5,30,2)},              lambda df,p: (100*(df.close-df.low.rolling(int(p['p'])).min())/(df.high.rolling(int(p['p'])).max()-df.low.rolling(int(p['p'])).min()+1e-10)).rolling(3).mean()),
    'ADX':          ({'p': (7,30,2)},              lambda df,p: _adx(df.high, df.low, df.close, int(p['p']))),
    'WilliamsR':   ({'p': (5,30,2)},               lambda df,p: _williams(df.close, int(p['p']))),
    'KST':          ({'r1': (5,20,5), 'r2': (10,25,5), 'r3': (15,30,5), 'r4': (20,40,5),
                      's_': (5,15,2), 'sig': (5,15,2)},
                                                          lambda df,p: _kst(df.close, int(p['r1']), int(p['r2']),
                                                                            int(p['r3']), int(p['r4']), int(p['s_']), int(p['sig']))),
    'DPO':          ({'p': (10,40,5)},             lambda df,p: _dpo(df.close, int(p['p']))),
    'Fisher':       ({'p': (10,30,5)},             lambda df,p: _fisher(df.high, df.low, int(p['p']))),
    'Supertrend': ({'p': (7,20,1), 'm': (10,40,5)},
                                                         lambda df,p: _supertrend(df.high, df.low, df.close, int(p['p']), p['m']/10)),
    'Chandelier':  ({'p': (15,40,5)},             lambda df,p: _chandelier(df.high, df.low, df.close, int(p['p']))),
    'MACDHist':    ({'f': (8,20,4), 'ss': (20,40,5), 'sig': (5,15,2)},
                                                          lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['hist']),
    'MACDSignal': ({'f': (8,20,4), 'ss': (20,40,5), 'sig': (5,15,2)},
                                                          lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['signal']),
    'MACD':         ({'f': (8,20,4), 'ss': (20,40,5), 'sig': (5,15,2)},
                                                          lambda df,p: _macd(df.close, int(p['f']), int(p['ss']), int(p['sig']))['macd']),
    'PPO':          ({'f': (8,20,4), 'ss': (20,40,5), 'sig': (5,15,2)},
                                                          lambda df,p: _ppo(df.close, int(p['f']), int(p['ss']), int(p['sig']))['ppo']),
    'PPOSignal':   ({'f': (8,20,4), 'ss': (20,40,5), 'sig': (5,15,2)},
                                                          lambda df,p: _ppo(df.close, int(p['f']), int(p['ss']), int(p['sig']))['signal']),
    'PPOHist':     ({'f': (8,20,4), 'ss': (20,40,5), 'sig': (5,15,2)},
                                                          lambda df,p: _ppo(df.close, int(p['f']), int(p['ss']), int(p['sig']))['hist']),
}

THRESHOLDS = [
    ('long',  60, 40), ('long',  65, 35), ('long',  70, 30), ('long',  80, 20),
    ('short', 40, 60), ('short', 35, 65), ('short', 30, 70), ('short', 20, 80),
]

def make_combos(pd_def, max_c=30):
    if not pd_def: return [{}]
    keys = list(pd_def.keys()); vals = list(pd_def.values())
    starts = [int(v[0]) for v in vals]; ends = [int(v[1]) for v in vals]
    steps = [max(1, int(v[2])) for v in vals]
    ranges = [list(range(s, e+1, st)) for s, e, st in zip(starts, ends, steps)]
    combos = [dict(zip(keys, [float(x) for x in r])) for r in itertools.product(*ranges)]
    random.shuffle(combos)
    return combos[:max_c]

def bt(opens, closes, ind, upper, lower, direction, model='momentum', cash0=10000.0, comm=0.0004):
    n = len(opens)
    if n < 5: return None
    cash = cash0; pos = 0.0; entry = 0.0; rets = []; trades = 0
    for i in range(1, n):
        v = ind[i-1]
        if np.isnan(v) or np.isnan(opens[i]) or np.isnan(closes[i]): continue
        if model == 'meanrev':
            if direction == 'long':
                if pos == 0 and v < lower: pos = cash/opens[i]*(1-comm); cash = 0; entry = opens[i]; trades += 1
                elif pos > 0 and v > upper: rets.append(closes[i]/entry-1-2*comm); cash = pos*closes[i]*(1-comm); pos = 0
            else:
                if pos == 0 and v > upper: pos = -cash/opens[i]*(1-comm); cash = 0; entry = opens[i]; trades += 1
                elif pos < 0 and v < lower: rets.append(entry/closes[i]-1-2*comm); cash = -pos*closes[i]*(1-comm); pos = 0
        else:
            if direction == 'long':
                if pos == 0 and v > upper: pos = cash/opens[i]*(1-comm); cash = 0; entry = opens[i]; trades += 1
                elif pos > 0 and v < lower: rets.append(closes[i]/entry-1-2*comm); cash = pos*closes[i]*(1-comm); pos = 0
            else:
                if pos == 0 and v < lower: pos = -cash/opens[i]*(1-comm); cash = 0; entry = opens[i]; trades += 1
                elif pos < 0 and v > upper: rets.append(entry/closes[i]-1-2*comm); cash = -pos*closes[i]*(1-comm); pos = 0
    if len(rets) < 3: return None
    final = (cash + pos*closes[-1]*(1-comm)) / cash0 - 1
    m = sum(rets)/len(rets); s = (sum((r-m)**2 for r in rets)/len(rets))**0.5
    sharpe = (m/(s+1e-10)) * (252**0.5)
    return (float(sharpe), float(max(final,-0.95)), len(rets), float(sum(1 for r in rets if r>0)/len(rets)))

def walkforward(df, coin, tf_min, train, test, step):
    n = len(df)
    n_win = max(1, (n - train - test) // step + 1)
    print(f"  [{coin} {tf_min}m] {n} bars | {n_win} windows")
    results = {}

    for ind_name, (param_defs, fn) in INDICATORS.items():
        combos = make_combos(param_defs, max_c=30)
        best_s = -999; best = None

        for params in combos:
            try:
                iv = fn(df, params)
                iarr = iv.values if hasattr(iv, 'values') else np.array(iv)
                if np.all(np.isnan(iarr)): continue
            except:
                continue
            oa = df.open.values; ca = df.close.values

            for model in ('meanrev', 'momentum'):
                for direction, upper, lower in THRESHOLDS:
                    ue = 50 if model == 'meanrev' else upper
                    le = 50 if model == 'meanrev' else lower
                    ws = []
                    for w in range(n_win):
                        ts = train + w*step; te = ts + test
                        if te > n: break
                        r = bt(oa[ts:te], ca[ts:te], iarr[ts:te], ue, le, direction, model)
                        if r: ws.append(r[0])
                    if len(ws) >= 3:
                        avg_s = float(np.mean(ws)); std_s = float(np.std(ws))
                        wr = sum(1. for s in ws if s > 0) / len(ws)
                        if avg_s > best_s and wr >= 0.40:
                            best_s = avg_s
                            best = {'indicator': ind_name, 'direction': direction, 'strategy': model,
                                    'params': params, 'avg_sharpe': round(avg_s, 3), 'std_sharpe': round(std_s, 3),
                                    'windows': len(ws), 'win_rate': round(float(wr), 3)}

        results[ind_name] = best
        if best:
            o = best
            print(f"    {ind_name:<14} [{o['strategy'][:4]}] {o['direction']:<5} Sharpe={o['avg_sharpe']:>7.3f}  WR={o['win_rate']:.0%}  n={o['windows']}  {o['params']}")
        sys.stdout.flush()
    return results

# Test just BTC 18m
with open(f'{DATA_DIR}/btcusdt-90d-1m.json') as f:
    raw = json.load(f)
print(f"BTC: {len(raw)} raw candles")

candles = resample(raw, 18*60_000)
dff = pd.DataFrame(candles)
dff['datetime'] = pd.to_datetime(dff['timestamp'], unit='ms', utc=True)
dff = dff[['datetime','open','high','low','close','volume']].set_index('datetime')
print(f"18m: {len(dff)} bars")

t0 = time.time()
results = walkforward(dff, 'BTC', 18, 150, 80, 40)
print(f"\nDone in {time.time()-t0:.1f}s")

# Save
with open('/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/test_btc18m.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)
print("Saved test_btc18m.json")
