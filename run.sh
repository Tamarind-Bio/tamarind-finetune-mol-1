#!/bin/bash
# Runs under set -u: every declared input needs a ${VAR:-default} fallback if you read it here (none is read here;
# train.py and predictor.py read them from the environment with their own defaults).
# One script serves training and prediction. train.py's main() switches on TAMARIND_MODE=predict itself, because this
# tool declares its finetune block in config.json (no @tm decorators), so the SDK's decorator wrapper is not there.
set -euo pipefail
cd /app
python train.py
