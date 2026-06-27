#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#  clean_px4.sh — Purge PX4 build artifacts, logs & caches
# ─────────────────────────────────────────────────────────────
set -e

PX4_DIR="$HOME/PX4-Autopilot"

echo "═══════════════════════════════════════════════════"
echo "  PX4 Cleanup — Freeing disk space"
echo "═══════════════════════════════════════════════════"

# ── 1. Show current disk usage before cleanup ─────────────
echo ""
echo "[1/5] Current space usage:"
du -sh "$PX4_DIR/build" 2>/dev/null  && echo "↑ PX4 build dir" || echo "PX4 build dir: not found"
ccache -s 2>/dev/null | grep "Cache size" || true
du -sh "$HOME/.ros/log" 2>/dev/null  && echo "↑ ROS 2 logs"   || echo "ROS 2 log dir: not found"
echo ""

# ── 2. Nuke PX4 build artifacts ──────────────────────────
echo "[2/5] Clearing PX4 build artifacts …"
if [ -d "$PX4_DIR/build" ]; then
    rm -rf "$PX4_DIR/build"/*
    echo "✓ build/ cleared"
else
    echo "⚠ $PX4_DIR/build not found, skipping"
fi

# ── 3. Clear compiler cache (ccache) ────────────────────
echo "[3/5] Clearing ccache …"
if command -v ccache &>/dev/null; then
    ccache -C
    echo "✓ ccache cleared"
else
    echo "⚠ ccache not installed, skipping"
fi

# ── 4. Delete PX4 flight logs (.ulg files) ──────────────
echo "[4/5] Deleting PX4 simulation logs …"
LOG_DIR="$PX4_DIR/build/px4_sitl_default/rootfs/log"
if [ -d "$LOG_DIR" ]; then
    rm -rf "$LOG_DIR"/*
    echo "✓ ULog files cleared"
else
    echo "⚠ Log dir already gone (build was wiped in step 2)"
fi

# ── 5. Purge ROS 2 logs ────────────────────────────────
echo "[5/5] Purging ROS 2 logs …"
if [ -d "$HOME/.ros/log" ]; then
    rm -rf "$HOME/.ros/log"/*
    echo "✓ ROS 2 logs cleared"
else
    echo "⚠ ~/.ros/log not found, skipping"
fi

echo ""
echo "═══════════════════════════════════════════════════"
echo "  ✓ Cleanup complete!"
echo "═══════════════════════════════════════════════════"
