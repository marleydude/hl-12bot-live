#!/usr/bin/env node
/**
 * Update the latest candle for BTC, ETH, SOL every minute.
 * Run via cron: * * * * * cd /path/to/scripts && node update-candles.mjs >> data/update.log 2>&1
 */
import { readFileSync, writeFileSync, existsSync } from 'fs';

const DATA_DIR = './data';
const COINS = [
  { symbol: 'BTCUSDT', file: 'btcusdt-90d-1m' },
  { symbol: 'ETHUSDT', file: 'ethusdt-90d-1m' },
  { symbol: 'SOLUSDT', file: 'solusdt-90d-1m' },
];

function fetchKlines(symbol, limit = 3) {
  const url = `https://api.binance.com/api/v3/klines?symbol=${symbol}&interval=1m&limit=${limit}`;
  return fetch(url, { headers: { 'User-Agent': 'curl/7.68.0' } })
    .then(r => r.json())
    .catch(() => []);
}

async function updateCoin(coin) {
  const jsonFile = `${DATA_DIR}/${coin.file}.json`;
  if (!existsSync(jsonFile)) {
    console.log(`${coin.symbol}: no data file, skipping`);
    return;
  }

  const candles = JSON.parse(readFileSync(jsonFile, 'utf8'));
  const lastTs = candles[candles.length - 1].timestamp;

  // Fetch latest 3 candles
  const latest = await fetchKlines(coin.symbol, 3);
  if (!latest || latest.length === 0) return;

  // Find new candles
  let newCandles = 0;
  for (const c of latest) {
    const ts = parseInt(c[0]);
    if (ts > lastTs) {
      candles.push({
        timestamp: ts,
        open: parseFloat(c[1]),
        high: parseFloat(c[2]),
        low: parseFloat(c[3]),
        close: parseFloat(c[4]),
        volume: parseFloat(c[5]),
      });
      newCandles++;
    }
  }

  if (newCandles > 0) {
    // Trim to 90 days max (keep last 129600)
    const cutoff = Date.now() - 90 * 24 * 60 * 60 * 1000;
    while (candles.length > 0 && candles[0].timestamp < cutoff) {
      candles.shift();
    }
    writeFileSync(jsonFile, JSON.stringify(candles));
    console.log(`${coin.symbol}: +${newCandles} new candles, total ${candles.length}`);
  } else {
    // Just update the last candle's close (minute not closed yet)
    const lastBinance = latest[latest.length - 1];
    const lastTs = candles[candles.length - 1].timestamp;
    if (parseInt(lastBinance[0]) === lastTs) {
      candles[candles.length - 1] = {
        timestamp: parseInt(lastBinance[0]),
        open: parseFloat(lastBinance[1]),
        high: parseFloat(lastBinance[2]),
        low: parseFloat(lastBinance[3]),
        close: parseFloat(lastBinance[4]),
        volume: parseFloat(lastBinance[5]),
      };
      writeFileSync(jsonFile, JSON.stringify(candles));
      console.log(`${coin.symbol}: updated last close=${lastBinance[4]}`);
    }
  }
}

async function main() {
  for (const coin of COINS) {
    await updateCoin(coin).catch(e => console.error(`${coin.symbol}: ${e.message}`));
  }
}

main();
