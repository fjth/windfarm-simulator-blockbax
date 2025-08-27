# Windfarm Simulator → Blockbax

Simulates N wind turbines and posts 15-minute measurements to a Blockbax inbound connector.

## Quick start

1) Create `.env` from the example.
2) `source .venv/bin/activate`
3) `python -m src.windfarm_sim.app --once` (one shot) or use cron for every 15 minutes.
