import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts')
import importlib.util
spec = importlib.util.spec_from_file_location("wf", "/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/walkforward.py")
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)

with open('/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data/btcusdt-90d-1m.json') as f: raw = json.load(f)
candles = wf.resample(raw, 5*60_000)
df = pd.DataFrame(candles)
df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
df = df[['datetime','open','high','low','close','volume']].set_index('datetime')

wf.INDICATORS = {'RSI': wf.INDICATORS['RSI']}
result = wf.walkforward_coin('BTC', df)
print(f"Result: {result}")
with open('walkforward_results.json') as f:
    saved = json.load(f)
print(f"Saved: {saved}")
