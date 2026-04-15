import sys, json, time, os
from hyperliquid.utils import constants
from hyperliquid.info import Info

def fetch_90d_1m(coin, info):
    print(f"Fetching {coin}...")
    outfile = f"/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data/{coin.lower()}-90d-1m.json"
    
    # Check if already fetched today (>10MB)
    if os.path.exists(outfile) and os.path.getsize(outfile) > 10_000_000:
        print(f"  SKIP: {coin} data exists.")
        return

    all_candles = []
    # 90 days = 129,600 minutes. HL returns max 5000 per request.
    # Gap between end and start is 5000 mins
    end_time = int(time.time() * 1000)
    
    # We want 130,000 candles to be safe
    needed = 130000
    while len(all_candles) < needed:
        # candleSnapshot(coin, interval, startTime, endTime)
        # startTime is inclusive, endTime is inclusive
        # Use a large window for startTime to get as many as possible (max 5000)
        start_time = end_time - (5000 * 60 * 1000)
        try:
            snapshot = info.candles_snapshot(coin, "1m", start_time, end_time)
            if not snapshot or len(snapshot) == 0:
                print(f"  Finished or failed at {len(all_candles)} candles.")
                break
            
            # Format: {t, o, h, l, c, v}
            for c in snapshot:
                all_candles.append({
                    'timestamp': c['t'],
                    'open': float(c['o']),
                    'high': float(c['h']),
                    'low': float(c['l']),
                    'close': float(c['c']),
                    'volume': float(c['v'])
                })
            
            # Sort and remove duplicates
            all_candles.sort(key=lambda x: x['timestamp'], reverse=True)
            unique = []
            seen = set()
            for c in all_candles:
                if c['timestamp'] not in seen:
                    unique.append(c)
                    seen.add(c['timestamp'])
            all_candles = unique
            
            # Update end_time to the oldest candle timestamp - 1
            end_time = all_candles[-1]['timestamp'] - 60000
            print(f"  Got {len(all_candles)} candles...")
            time.sleep(0.5) # Rate limit safety
            
        except Exception as e:
            print(f"  Error fetching {coin}: {e}")
            break

    # Final sort (oldest first) and save
    all_candles.sort(key=lambda x: x['timestamp'])
    with open(outfile, 'w') as f:
        json.dump(all_candles, f)
    print(f"  Saved {len(all_candles)} candles to {outfile}")

if __name__ == "__main__":
    info = Info(constants.MAINNET_API_URL, skip_ws=True)
    # Get top 20 by volume from earlier list
    top20 = ["BTC", "ETH", "SOL", "HYPE", "TAO", "XRP", "ZEC", "FARTCOIN", "LIT", "XPL", "MON", "PUMP", "kPEPE", "SUI", "PAXG", "WLD", "BNB", "DOGE", "ENA", "AVAX"]
    
    for coin in top20:
        fetch_90d_1m(coin, info)
