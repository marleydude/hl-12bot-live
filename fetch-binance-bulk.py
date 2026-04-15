import ccxt, json, os, time

def fetch_binance(symbol, timeframe='1m', days=90):
    exchange = ccxt.binance()
    print(f"Fetching {symbol} from Binance...")
    outfile_name = symbol.lower().replace('/', '')
    outfile = f"/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data/{outfile_name}-90d-1m.json"
    
    since = exchange.milliseconds() - days * 24 * 60 * 60 * 1000
    all_ohlcv = []
    
    while since < exchange.milliseconds():
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since, limit=1000)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            since = ohlcv[-1][0] + 60000
            print(f"  {symbol}: {len(all_ohlcv)} candles...")
            time.sleep(0.1)
        except Exception as e:
            print(f"  Error: {e}")
            break
            
    # Format: {timestamp, open, high, low, close, volume}
    formatted = []
    for k in all_ohlcv:
        formatted.append({
            'timestamp': k[0],
            'open': float(k[1]),
            'high': float(k[2]),
            'low': float(k[3]),
            'close': float(k[4]),
            'volume': float(k[5])
        })
        
    with open(outfile, 'w') as f:
        json.dump(formatted, f)
    print(f"  Saved {len(formatted)} candles to {outfile}")

if __name__ == "__main__":
    # Top coins on HL that are on Binance
    symbols = [
        "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "TAO/USDT", 
        "ZEC/USDT", "SUI/USDT", "WLD/USDT", "BNB/USDT", "DOGE/USDT", 
        "ENA/USDT", "AVAX/USDT", "LIT/USDT", "HYPE/USDT"
    ]
    # Filter for what we need (skip exists > 10MB)
    for s in symbols:
        name = s.replace('/', '').lower()
        path = f"/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/data/{name}-90d-1m.json"
        if os.path.exists(path) and os.path.getsize(path) > 10_000_000:
            print(f"SKIP {s}")
            continue
        fetch_binance(s)
