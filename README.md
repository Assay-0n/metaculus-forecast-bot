# metaculus-forecast-bot

A small, dependency-free forecasting bot for [Metaculus](https://www.metaculus.com) bot tournaments
(FutureEval, MiniBench, and tournaments that admit bots). One Python file, standard library only.

## What it does

Every 10 minutes it lists the open questions in the tournaments you name, plus the live MiniBench round, and
forecasts each new one once, closing-soonest first:

1. **Research.** An LLM gets the question, resolution criteria, fine print and background, and may only search and
   read the web, from an empty working directory. It is told to read the resolution criteria literally, find the
   resolution source's latest value, take a base rate first, and keep the status quo over short windows.
2. **Volatility-sized spreads.** For traded prices, yields and FX, the 10th–90th percentiles are set at about
   latest × (1 ∓ 1.28 σ√t) and the 1st–99th at (1 ∓ 2.33 σ√t), widened ~20% for fat tails.
3. **Payload.** Binary: clipped to [1.5%, 98.5%]. Multiple choice: 1% floor per option, renormalised.
   Numeric/discrete: 13 percentiles → a CDF on the question's grid (linear between points, exponential tails,
   log axis when the question uses one, 3% uniform floor), smoothed until it meets the server's max-step rule.
   Discrete percentiles sit on each bin's upper edge.
4. **Validation** against Metaculus's rules before submitting (n+1 points, step bounds, open/closed bounds).
5. **Ensembles.** Optionally average several independent passes per question (probabilities averaged; CDFs
   averaged pointwise, which stays valid).
6. **Reasoning comment.** Each forecast is followed by a private comment with the rationale.

A daily call budget caps LLM use; when it runs low, questions fall back to a single pass.

## Run it

```bash
export METACULUS_TOKEN=...            # your bot account's API token
export TOURNAMENTS=33121              # project ids, comma-separated (MiniBench is found automatically)
export ENSEMBLE=33121:2               # optional: 2 passes per question there
python3 bot.py --dry <post_id>        # try one question without submitting
python3 bot.py                        # run the loop
```

The research step calls the `claude` CLI in print mode with only `WebSearch` and `WebFetch` enabled
(`--strict-mcp-config`, no saved session). Swap `ask()` for any model that returns the same JSON block.

Settings: `CALL_BUDGET` (default 44 calls a UTC day), `REFRESH_DAYS` (e.g. `33016:30` to re-forecast
long-running questions monthly), `BOT_STATE_DIR` (log, state, and a `STOP` file that pauses the loop),
`FORECAST_MODEL`, `BOT_END`.

## License

MIT
