# studies — the scripts the invariants were measured with

Every number in `CONTRACT.md` came from a script in here, not from the library
code. They are kept because an invariant whose measurement cannot be re-run is
an assertion, and because several of them record a wrong first attempt next to
the corrected one, which is usually the more useful artifact.

These are **scratch scripts, not library code**. They hardcode absolute paths,
assume a populated cache, and are not covered by the test suite. The reusable
results that came out of them were promoted into the package proper
(`core/barrier.py`, `signal/basis.py:persistence_gate`, `signal/monitor.py`) and
those are the parts with tests. Treat anything here as a record of what was run.

Each `.py` has a companion `.txt` holding the exact output it produced, and most
carry their reasoning and their caveats in the module docstring.

## What maps to what

| scripts | subject | invariant |
|---|---|---|
| `ko1.py` `ko2.py` `ko3.py` `ko_lib.py` | funded prop account as a knock-out call | CONTRACT 41 |
| `fund1.py` `fund2.py` `fund3.py` | funding after a cascade, on BTC | CONTRACT 42 |
| `alt1.py` `alt2.py` | alt funding fetch, trigger availability across 20 perps | CONTRACT 43 |
| `alt3.py` | alt spot fetch and the perp-vs-spot basis | CONTRACT 43 |
| `alt4.py` | what replaced the crowding: the two-sided perp | CONTRACT 43 |
| `alt5.py` `alt6.py` | the alt carry, and capacity vs edge | CONTRACT 43 |
| `alt7.py` `alt8.py` | the persistence gate, and its disjoint-split check | CONTRACT 44 |
| `opt1.py` | whether the BTC/ETH vol spread survives real bid-ask | CONTRACT 38 |
| `br_fetch.py` `br_an.py` | the reversal basket across 20 perps | CONTRACT 35 |
| `aave_an.py` `chains.py` `chains2.py` `chain_probe.py` | Aave liquidation economics, six chains | CONTRACT 26-31 |
| `dir1.py` `dir2.py` `dir3.py` | the directional trade | — |

The remaining scripts are earlier exploratory passes from the same session.
Their mapping to invariants was not recorded at the time and is deliberately
**not guessed at here** — read the docstring, which in every case states what the
script was testing.

## Three traps these scripts exist to document

1. **The ms/us timestamp switch.** Binance's archive files change unit
   mid-history. Converting via `to_datetime(...).astype("int64")` does not yield
   nanoseconds on pandas 3, it yields the inferred unit, which silently relabels
   whole years as 1970. Sniff per file and convert arithmetically.
   (`br_fetch.py`, `alt1.py`, `alt3.py`.)
2. **Bar-label vs bar-close alignment.** A 5m bar labelled `:00` closes at `:05`;
   a 1h bar labelled `:00` closes at `:60`. Joining on the label compares prices
   55 minutes apart — it inflated BTC's basis sigma from 6.2 to 62.8bps before a
   sanity check against the repo's own panel caught it. (`alt3.py`.)
3. **Funding is not always 8-hourly.** TIAUSDT settles every 4 hours for its
   whole history. `rate * 3 * 365` doubles it. This was a live bug in
   `data/panel.py`, now fixed with regression tests. (`alt1.py`, CONTRACT 43.)

## The intermediate data is gone; the scripts that rebuild it are not

These scripts wrote their fetched and derived data to a session scratch
directory that no longer exists -- it was cleared when the project moved here.
What survived is every script, every `.txt` output it produced, and the small
`.csv` summaries. What did not survive is the intermediate parquet, notably
`alt_funding.parquet` (130,091 funding settlements across 20 perps),
`alt_basis.parquet` (997,320 hourly perp-vs-spot basis rows), `br_panel.parquet`
(5-minute perp closes for 20 perps) and the Aave chain logs.

None of it is lost in the sense that matters, because the fetches are public and
keyless and the scripts that perform them are here:

| rebuild | with | roughly |
|---|---|---|
| `alt_funding.parquet` | `alt1.py` | 1,660 small requests, a few minutes |
| `alt_basis.parquet` | `alt3.py` (needs `br_panel.parquet` first) | 1,660 requests, ~100MB |
| `br_panel.parquet` | `br_fetch.py` | 1,660 requests, ~115MB |
| Aave chain logs | `chains.py`, then `aave_an.py` | thousands of RPC calls, slowest of the set |

Each caches per symbol-month and skips what it already has, so an interrupted
run resumes rather than restarting. The `store/` cache in the repo root is a
separate thing -- that is the library's own panel cache and it was kept.

## Reproducing

Scripts expect `PYTHONPATH` at the repo root and the project venv:

```bash
PYTHONPATH="$PWD" ./.venv/bin/python studies/alt2.py
```

Paths inside them point at the scratch directory they were written in and will
need repointing. The fetches are all public and keyless — data.binance.vision
archives, Deribit's public API, and public RPC endpoints for the Aave work.
`fapi.binance.com` is geo-blocked from some locations (HTTP 451), which is why
`signal/monitor.py` carries an archive fallback.
