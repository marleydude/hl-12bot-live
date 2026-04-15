#!/usr/bin/env node
/**
 * Fetch 90 days of 1-minute Binance candles for backtesting.
 * Saves to CSV and JSON for use with backtrader / other tools.
 */
import { writeFileSync, mkdirSync } from 'fs';

const SYMBOL = process.argv[2] || 'BTCUSDT';
const DAYS = parseInt(process.argv[3]) || 90;
const OUTPUT_DIR = './data';

mkdirSync(OUTPUT_DIR, { recursive: true });

function fetchKlines(startTime, endTime, limit = 1000) {
  const url = `https://api.binance.com/api/v3/klines?symbol=${SYMBOL}&interval=1m&startTime=${startTime}&endTime=${endTime}&limit=${limit}`;
  return fetch(url, { headers: { 'User-Agent': 'curl/7.68.0' } })
    .then(r => r.json())
    .catch(() => []);
}

async function fetchAllCandles(symbol, days) {
  const endTime = Date.now();
  const startTime = endTime - days * 24 * 60 * 60 * 1000;
  
  let currentStart = startTime;
  const allCandles = [];
  let iterations = 0;
  const maxIterations = Math.ceil((days * 24 * 60) / 1000);

  process.stdout.write(`Fetching ${DAYS} days of 1m ${SYMBOL} from Binance...\n`);
  
  while (currentStart < endTime && iterations < maxIterations) {
    const batch = await fetchKlines(currentStart, endTime, 1000);
    if (batch.length === 0) break;
    
    for (const c of batch) {
      allCandles.push({
        timestamp: parseInt(c[0]),
        open: parseFloat(c[1]),
        high: parseFloat(c[2]),
        low: parseFloat(c[3]),
        close: parseFloat(c[4]),
        volume: parseFloat(c[5]),
      });
    }
    
    currentStart = parseInt(batch[batch.length - 1][0]) + 60000;
    iterations++;
    process.stdout.write(`\r  ${allCandles.length} candles collected...`);
  }
  
  console.log(`\nDone: ${allCandles.length} candles`);
  return allCandles;
}

async function main() {
  const candles = await fetchAllCandles(SYMBOL, DAYS);
  
  if (candles.length === 0) {
    console.error('No data fetched');
    process.exit(1);
  }

  const filename = `${OUTPUT_DIR}/${SYMBOL.toLowerCase()}-${DAYS}d-1m.json`;
  writeFileSync(filename, JSON.stringify(candles));
  console.log(`Saved to ${filename}`);
  
  // Also save as CSV for backtrader
  const csv = ['timestamp,open,high,low,close,volume'].concat(
    candles.map(c => `${c.timestamp},${c.open},${c.high},${c.low},${c.close},${c.volume}`)
  ).join('\n');
  const csvFile = `${OUTPUT_DIR}/${SYMBOL.toLowerCase()}-${DAYS}d-1m.csv`;
  writeFileSync(csvFile, csv);
  console.log(`Saved CSV to ${csvFile}`);
  
  console.log(`Oldest: ${new Date(candles[0].timestamp).toISOString()}`);
  console.log(`Newest: ${new Date(candles[candles.length-1].timestamp).toISOString()}`);
}

main();
