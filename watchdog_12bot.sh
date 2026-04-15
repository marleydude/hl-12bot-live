#!/bin/bash
# Watchdog: ensures 12-bot is always running
BOT_SCRIPT="/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/hl-12bot-live.py"
LOG_FILE="/home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts/12bot_live.log"
PID_FILE="/tmp/12bot.pid"

if ! pgrep -f "$BOT_SCRIPT" > /dev/null 2>&1; then
    echo "[$(date '+%m-%d %H:%M:%S')] BOT DOWN - restarting..." >> "$LOG_FILE"
    cd /home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts
    rm -f 12bot_state.json
    python3 "$BOT_SCRIPT" >> "$LOG_FILE" 2>&1 &
    echo $! > "$PID_FILE"
    echo "[$(date '+%m-%d %H:%M:%S')] BOT RESTARTED - PID $!" >> "$LOG_FILE"
else
    # Check if process is actually alive (not zombie)
    PID=$(pgrep -f "$BOT_SCRIPT" | head -1)
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "[$(date '+%m-%d %H:%M:%S')] BOT ZOMBIE - killing and restarting..." >> "$LOG_FILE"
        pkill -f "$BOT_SCRIPT" 2>/dev/null
        sleep 1
        cd /home/fucktard/.openclaw/workspace/skills/hyperliquid-trading/scripts
        rm -f 12bot_state.json
        python3 "$BOT_SCRIPT" >> "$LOG_FILE" 2>&1 &
        echo $! > "$PID_FILE"
        echo "[$(date '+%m-%d %H:%M:%S')] BOT RESTARTED" >> "$LOG_FILE"
    fi
fi
