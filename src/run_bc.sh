#!/usr/bin/env bash
# Run C (benign-FORTRESS phrase scores, confound control) then Run B (part 2) in one GPU session.
set -euo pipefail
cd ~/job
bash src/run_c.sh
bash src/run_b.sh
