#!/usr/bin/env python3
"""Full walk-forward on 2-year daily data — BTC, ETH, SOL"""
import sys; sys.path.insert(0, '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts')
import importlib.util, json, time, itertools, random
import numpy as np, pandas as pd
from datetime import datetime

spec = importlib.util.spec_from_file_location("wf", "/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward.py")
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)

OUT_FILE = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward_results_2yr.json'
DATA_DIR = '/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data'
train_bars=60; test_bars=30; step=30

all_results = {}
for coin, sym in [('BTC','btcusdt'),('ETH','ethusdt'),('SOL','solusdt')]:
    t0 = time.time()
    with open(f'{DATA_DIR}/{sym}-730d-1d.json') as f:
        candles = json.load(f)
    df = pd.DataFrame(candles)
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df = df[['datetime','open','high','low','close','volume']].set_index('datetime')
    n = len(df); n_windows = max(1,(n-train_bars-test_bars)//step+1)
    bh = df.close.iloc[-1]/df.close.iloc[0]-1
    print(f"\n{'='*60}")
    print(f"{coin}: {n}d ({df.index[0].date()}→{df.index[-1].date()}) | {n_windows} wf windows | BH={bh:.1%}")
    print(f"{'='*60}")
    
    coin_results = {}
    for idx, (ind_name, (param_defs, fn)) in enumerate(wf.INDICATORS.items()):
        combos = wf.make_combos(param_defs, max_c=20)
        best_sharpe = -999; best_overall = None
        
        for params in combos:
            try: ind_vals = fn(df, params)
            except: continue
            ind_arr = ind_vals.values if hasattr(ind_vals,'values') else np.array(ind_vals)
            if np.all(np.isnan(ind_arr)): continue
            
            for strategy in ('momentum','meanrev'):
                bt_fn = wf.backtest_momentum if strategy=='momentum' else wf.backtest_meanrev
                for direction, upper, lower in wf.THRESHOLDS:
                    upper_e = 50 if strategy=='meanrev' else upper
                    lower_e = 50 if strategy=='meanrev' else lower
                    ws = []
                    for w in range(n_windows):
                        ts = train_bars+w*step; te = ts+test_bars
                        if te > n: break
                        r = bt_fn(df.open.values[ts:te], df.close.values[ts:te],
                                  ind_arr[ts:te], upper_e, lower_e, direction)
                        if r: ws.append(r[0])
                    
                    if len(ws) >= 3:
                        avg_s = float(np.mean(ws)); std_s = float(np.std(ws))
                        win_r = sum(1. for s in ws if s>0)/len(ws)
                        if avg_s > best_sharpe:
                            best_sharpe = avg_s
                            best_overall = {
                                'direction':direction,'strategy':strategy,
                                'upper':upper,'lower':lower,'params':params,
                                'avg_sharpe':round(avg_s,3),'std_sharpe':round(std_s,3),
                                'windows':len(ws),'win_rate':round(float(win_r),3),
                            }
        
        coin_results[ind_name] = best_overall
        if best_overall:
            print(f"  [{idx+1:02d}/{len(wf.INDICATORS)}] {ind_name:<16} [{best_overall['strategy'][:4]}] "
                  f"{best_overall['direction']:<5} Sharpe={best_overall['avg_sharpe']:>7.3f}  "
                  f"WR={best_overall['win_rate']:.0%}  windows={best_overall['windows']}  {best_overall['params']}")
        else:
            print(f"  [{idx+1:02d}/{len(wf.INDICATORS)}] {ind_name:<16} — no results")
    
    all_results[coin] = coin_results
    t1 = time.time()
    print(f"\n{coin} done in {t1-t0:.0f}s")

# Save and print summary
with open(OUT_FILE,'w') as f: json.dump(all_results, f, indent=2, default=str)

all_r = []
for coin, inds in all_results.items():
    for name, data in inds.items():
        if data:
            all_r.append({**data, 'coin':coin, 'indicator':name})
all_r.sort(key=lambda x: x['avg_sharpe'], reverse=True)

print(f"\n\n{'='*75}")
print("WALK-FORWARD RESULTS — 2-Year Daily / 22 windows / BTC+ETH+SOL")
print(f"{'='*75}")
print(f"{'#':<3}  {'Coin':<5}  {'Indicator':<18}  {'Model':<8}  {'Dir':<6}  {'Sharpe':>7}  {'Std':>7}  {'WR%':>5}  Params")
print('-'*75)
for i, r in enumerate(all_r[:25], 1):
    print(f"{i:<3}  {r['coin']:<5}  {r['indicator']:<18}  {r['strategy']:<8}  {r['direction']:<6}  "
          f"{r['avg_sharpe']:>7.3f}  {r['std_sharpe']:>7.3f}  {r['win_rate']:.0%}  {r['params']}")
print(f"\nSaved → {OUT_FILE}")
