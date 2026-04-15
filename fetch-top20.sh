#!/bin/bash
# Fetch 90 days of 1m klines from Binance for top 20 Hyperliquid perps
DATA_DIR="/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data"
SYMBOLS=("btcusdt" "ethusdt" "solusdt" "hypeusdt" "taousdt" "xrpusdt" "zecusdt" "fartcoinusdt" "litusdt" "xplusdt" "monusdt" "pumpinusdt" "kpepeusdt" "suiusdt" "paxgusdt" "wldusdt" "bnbusdt" "dogeusdt" "enausdt" "avaxusdt")

for sym in "${SYMBOLS[@]}"; do
  outfile="${DATA_DIR}/${sym}-90d-1m.json"
  if [ -f "$outfile" ] && [ "$(stat -c%s "$outfile")" -gt 10000 ]; then
    echo "SKIP (exists): $sym ($(stat -c%s "$outfile") bytes)"
    continue
  fi
  echo "FETCH: $sym ..."
  # Binance klines: 90 days * 1440 candles/day = 129600 candles, use limit 1500 with pagination
  python3 -c "
import requests, json, time
sym = '${sym}'.upper()
out = '${outfile}'
all_klines = []
start_time = None
while True:
    url = 'https://api.binance.com/api/v3/klines'
    params = {'symbol': sym, 'interval': '1m', 'limit': 1000}
    if start_time:
        params['startTime'] = start_time
    r = requests.get(url, params=params, timeout=30)
    if r.status_code != 200:
        print(f'  Error {r.status_code}: {r.text[:200]}')
        break
    data = r.json()
    if not data:
        break
    for k in data:
        all_klines.append({
            'timestamp': k[0],
            'open': float(k[1]),
            'high': float(k[2]),
            'low': float(k[3]),
            'close': float(k[4]),
            'volume': float(k[5])
        })
    start_time = data[-1][6]  # close time
    # 90 days = ~129600 candles
    if len(all_klines) >= 130000:
        break
    time.sleep(0.3)

all_klines.sort(key=lambda x: x['timestamp'])
# Keep last 90 days worth
all_klines = all_klines[-130000:]
with open(out, 'w') as f:
    json.dump(all_klines, f)
print(f'  Fetched {len(all_klines)} candles ({len(all_klines)//1440} days)')
" &
  sleep 1
done

# Wait for all background jobs
wait
echo "ALL DONE"
