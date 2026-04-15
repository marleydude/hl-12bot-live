#!/bin/bash
cd /home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts
rm -f optimizer.log optimization_results.json
exec python3 -u indicator-optimizer.py >> optimizer.log 2>&1
