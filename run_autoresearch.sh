#!/usr/bin/env bash
# Launch PlayFormer autoresearch loop.
# Usage: bash run_autoresearch.sh

set -e
cd "$(dirname "$0")"

# Ensure cached datasets exist
if [ ! -s data/cached/train_ds.pt ]; then
    echo "Cached datasets not found. Running prepare.py..."
    python prepare.py
fi

echo "Starting autoresearch loop..."
echo "Press Ctrl+C to stop."
echo ""

# Launch Claude Code with program.md as context
claude --print "Read program.md and follow its instructions exactly. Start the setup phase, then enter the experiment loop. Never stop."
