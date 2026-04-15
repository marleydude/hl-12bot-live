#!/usr/bin/env python3
"""WaveTrend 1m-only walkforward sweep"""
import sys, json, time, itertools, random, math, os
import numpy as np, pandas as pd

DATA_DIR = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'
OUT_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/wavetrend_1m_results.json'

def _ema(s, p): return s.ewm(span=p, adjust=False).mean()

def _wavetrend(h, l, c, ap, chlen):
    src = (h + l + c) / 3.0
    esa = _ema(src, int(ap))
    d = _ema((src - esa).abs(), int(ap))
    ci = (src - esa) / (0.015 * d + 1e-10)
    tci = _ema(ci, int(chlen))
    wt = tci - _ema(tci, 4)
    return wt

def bt(opens, closes, ind, upper, lower, direction, model='momentum',
       trade_size=10.0, leverage=3, comm=0.0004):
    n = len(opens)
    if n < 5: return None
    notional = trade_size * leverage
    pos, pnl_total, rets = 0.0, 0.0, []
    for i in range(1, n):
        v = ind[i-1]
        if np.isnan(v): continue
        if model == 'meanrev':
            if direction == 'long':
                if pos == 0 and v < lower:
                    pos = notional / opens[i] * (1 - comm)
                elif pos > 0 and v > upper:
                    pnl = pos * closes[i] * (1 - comm) - notional
                    pnl_total += pnl; rets.append(pnl / trade_size); pos = 0
            else:
                if pos == 0 and v > upper:
                    pos = -notional / opens[i] * (1 - comm)
                elif pos < 0 and v < lower:
                    pnl = abs(pos) * closes[i] * (1 - comm) - notional
                    pnl_total += pnl; rets.append(pnl / trade_size); pos = 0
        else:  # momentum
            if direction == 'long':
                if pos == 0 and v > upper:
                    pos = notional / opens[i] * (1 - comm)
                elif pos > 0 and v < lower:
                    pnl = pos * closes[i] * (1 - comm) - notional
                    pnl_total += pnl; rets.append(pnl / trade_size); pos = 0
            else:
                if pos == 0 and v < lower:
                    pos = -notional / opens[i] * (1 - comm)
                elif pos < 0 and v > upper:
                    pnl = abs(pos) * closes[i] * (1 - comm) - notional
                    pnl_total += pnl; rets.append(pnl / trade_size); pos = 0
    # Close remaining
    if pos != 0 and n > 1:
        exit_val = abs(pos) * closes[-1] * (1 - comm)
        pnl_total += exit_val - notional
        rets.append(pnl_total / trade_size)
    if len(rets) < 3: return None
    m = sum(rets) / len(rets); s = (sum((r - m) ** 2 for r in rets) / len(rets)) ** 0.5
    sharpe = (m / (s + 1e-10)) * 16.16  # sqrt(252*1440) for 1m annualization
    return (float(sharpe), float(max(pnl_total / (trade_size * len(rets)), -0.95)), len(rets), float(sum(1 for r in rets if r > 0) / len(rets)), len(rets))

def walkforward_wave(df, coin):
    """WaveTrend only walkforward optimizer on 1m data."""
    n = len(df)
    train = 5000; test = 2500; step = 1000
    n_win = max(1, (n - train - test) // step + 1)
    if n_win < 2:
        print(f"  [{coin} 1m] {n} bars | insufficient for WF (need >{train+test})")
        return {}
    
    print(f"  [{coin} 1m] {n} bars | {n_win} windows")
    
    # Param combos
    param_space = {'ap': (3, 25, 2), 'ch': (3, 21, 3)}
    keys = list(param_space.keys())
    starts = [int(v[0]) for v in param_space.values()]; ends = [int(v[1]) for v in param_space.values()]; steps = [int(v[2]) for v in param_space.values()]
    prod = [list(range(s, e+1, st)) for s, e, st in zip(starts, ends, steps)]
    combos = [dict(zip(keys, v)) for v in itertools.product(*prod)]
    random.shuffle(combos)
    
    # Thresholds
    THRESHOLDS = [
        ('long',  50, 30), ('long',  55, 25), ('long',  60, 20), ('long',  70, 10),
        ('short', 30, 50), ('short', 25, 55), ('short', 20, 60), ('short', 10, 70),
    ]
    
    best_overall = -999; best_row = None
    
    for params in combos:
        try: iv = _wavetrend(df.high, df.low, df.close, params['ap'], params['ch'])
        except: continue
        
        iarr = iv.values
        if np.all(np.isnan(iarr)): continue
        
        for model in ('meanrev', 'momentum'):
            for direction, upper, lower in THRESHOLDS:
                ws = []
                for w in range(n_win):
                    ts = train + w * step; te = ts + test
                    if te > n: break
                    r = bt(df.open.iloc[ts:te].values, df.close.iloc[ts:te].values,
                           iarr[ts:te], upper, lower, direction, model)
                    if r: ws.append(r)
                
                if len(ws) >= 3:
                    avg_s = float(np.mean([x[0] for x in ws]))
                    total_trades = sum(x[4] for x in ws)
                    if avg_s > best_overall and total_trades >= 30:
                        best_overall = avg_s
                        best_row = {
                            'params': params, 'model': model, 'direction': direction,
                            'avg_sharpe': round(avg_s, 3), 'std_sharpe': round(float(np.std([x[0] for x in ws])), 3),
                            'windows': len(ws), 'total_trades': total_trades,
                            'win_rate': round(float(sum(x[4]*x[3] for x in ws) / total_trades), 3)
                        }
    
    if best_row:
        print(f"    {best_row['model'][:4]:<5} {best_row['direction']:<5} Sharpe={best_row['avg_sharpe']:>7.3f}  WR={best_row['win_rate']:.0%}  Trades={best_row['total_trades']:>5}  n_win={best_row['windows']}  {best_row['params']}")
    else:
        print(f"    (no qualifying configs)")
    return {coin: best_row}

# ── MAIN ─────────────────────────────────────────────────────────────────────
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
    coin_files = find_coins()
    TOP20 = ["BTC", "ETH", "SOL", "TAO", "XRP", "ZEC", "SUI", "WLD", "BNB", "DOGE", "ENA", "AVAX"]
    coins = [(c, coin_files[c]) for c in TOP20 if c in coin_files]
    
    print(f"WaveTrend 1m WF sweep: {len(coins)} coins")
    print(f"Train=5000 | Test=2500 | Step=1000 | Min trades=30")
    
    all_results = {}; t0 = time.time()
    
    for coin, fname in coins:
        path = os.path.join(DATA_DIR, fname)
        with open(path) as f: raw = json.load(f)
        df = pd.DataFrame(raw)
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
        df = df[['datetime','open','high','low','close','volume']].set_index('datetime')
        
        r = walkforward_wave(df, coin)
        all_results.update(r)
        
        with open(OUT_FILE, 'w') as f: json.dump(all_results, f, indent=2, default=str)
    
    with open(OUT_FILE, 'w') as f: json.dump(all_results, f, indent=2, default=str)
    
    print(f"\n{'='*80}")
    print("WAVETREND 1M — RANKED (min 30 trades)")
    print(f"{'='*80}")
    rows = [(k, v) for k, v in all_results.items() if v]
    rows.sort(key=lambda x: x[1]['avg_sharpe'], reverse=True)
    for i, (coin, r) in enumerate(rows, 1):
        print(f"{i:<4} {coin:<6} {r['model'][:6]:<7} {r['direction']:<6} Sharpe={r['avg_sharpe']:>7.3f}  WR={r['win_rate']:.0%}  Trades={r['total_trades']:>5}  {r['params']}")
    
    print(f"\nSaved → {OUT_FILE}  |  {time.time()-t0:.0f}s")
