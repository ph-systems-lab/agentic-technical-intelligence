# Synthetic operational dataset — v2.1.0

Eleven fictional customers and eleven investigation scenarios across the three investigation categories (API authentication, import failures, service incidents), with several months of background history. The scenarios are split into development and held-out cases; see [Evaluation splits](#evaluation-splits). They are used for development, regression testing, and comparing models and agent configurations. The suite is small and curated, so results must not be read as unbiased estimates of generalization to unseen investigations.

Version 2.0.0 added `CUST-2006` to `CUST-2011`, the scoped incident `INC-9301`, and eight scenarios to the v1 records, which are unchanged. Version 2.1.0 split the scenarios into development and held-out cases by customer, in `ground_truth/splits.json`; the operational records, scenarios, and expected outcomes are unchanged. The seeder `scripts/seed_synthetic.py` loads the operational fixtures into a local database. Both local launchers (`scripts/run_local.sh` and `scripts/run_local_mac.sh`) run it at every start, after the demo seed scripts, and it can also be run on its own; see [Synthetic operational dataset](../../docs/local-development.md#synthetic-operational-dataset). `scripts/evaluate_investigations.py` assigns splits, validates the scenarios, and creates the Phoenix datasets; see [Evaluate investigations](../../docs/phoenix.md#evaluate-investigations).

## Files

- `customers.json`: customer records and additive demo-engineer access grants.
- `api_authentication.json`: API key metadata and failed requests.
- `import_diagnostics.json`: integrations, successful/failed/partial import jobs.
- `service_incidents.json`: customer-scoped and global incidents with updates.
- `ground_truth/scenarios.json`: engineer prompts, expected diagnoses, and stable supporting-record references. **Do not expose this file to the agent or seed it into diagnostic tables.**
- `ground_truth/splits.json`: each scenario customer's evaluation split, and the seed and ratio that assign new customers; see [Evaluation splits](#evaluation-splits).

## Integration contract

The seeder follows these rules; keep them when changing the fixtures or the seeder. `tests/test_seed_synthetic.py` checks the fixtures' consistency, and `tests/integration/test_seed_synthetic.py` and `tests/integration/test_synthetic_scenarios.py` check seeding and that the MCP tools expose each scenario's evidence.

- The seeder is small, explicit, and local-only: it runs only through the local launchers or by hand, never in a deployment. No schema migrations or generic generation framework.
- Resolve `customer_reference` and `integration_slug` / `key_slug` to IDs; `affected_customer_references` maps only scoped incidents to customer links. Use deterministic UUIDv5 IDs namespaced separately from the existing demo seeds.
- All `*_ago` and `duration` objects are relative durations (`days`, `hours`, `minutes`, `seconds`). Use a **single DB-clock anchor per seeding transaction**; use it consistently to calculate dates and preserve event order. Reseeding intentionally moves the simulated timeline forward relative to current time, as existing seeds do.
- An import job's `created_at` precedes `started_at` (e.g. +5 seconds) and `finished_at` (started + duration); all jobs in this dataset are finished. For partially succeeded imports, `rows.total = rows.imported + rows.rejected`. Jobs that failed before reading the source (schema, source, timeout, and file failures) have no `rows`.
- An API key's `environment` is only for constructing a non-secret display prefix, as in existing seed scripts. Never store API key values, credentials, connection strings or raw imported data.
- `additive_engineer_access` must only insert assignments; the existing demo seeder replaces its managed engineers' assignments, so run this seeder **after** the normal demo seeder when both are used, as the launchers do.
- Do not overwrite or delete unrelated records. Enforce local database safety and ensure repeatable upserts.
- Current MCP lookbacks are seven days, but the operational dataset includes older failures and incidents intentionally. Do not truncate the fixtures or extend lookbacks just to fit the scenarios.
- The agent should only see records returned by its permitted MCP tools; it must not read `ground_truth`.
- A scenario's `supporting_records` must be visible to the agent through its tools: failures and failed imports within the seven-day lookbacks, incidents that affect the customer and are ongoing or recently resolved, and a successful import only as its integration's latest success by finish time (`last_succeeded_at`; successful jobs are listed only when requested by ID), all within the tools' result limits. Deliberately hidden records, such as old failures, long-resolved incidents, and other customers' incidents, may appear only in `contradicting_or_distracting_records`. Expected outcomes state only what the scenario customer's tool responses can establish. `tests/integration/test_synthetic_scenarios.py` checks the supporting and hidden records against the actual MCP responses.
- Keep evaluation ground truth independent of operational tables and do not pass expected answers to the LLM.

## Scenarios

1. `SYN-AUTH-001` — Northstar Commerce: revoked production export key causes recent 401s.
2. `SYN-IMPORT-001` — Lumenfield Retail: order import column mismatch following earlier successful jobs.
3. `SYN-INCIDENT-001` — Meridian Freight Analytics: scoped, ongoing dashboard/query-API timeout incident.
4. `SYN-AUTH-002` — Hearthstone Logistics: exports use an active key that lacks `exports:write`.
5. `SYN-AUTH-003` — Asterline Payments: mixed missing and unknown credentials; no single cause, no evidence of expiry.
6. `SYN-AUTH-004` — Pinebridge Health Analytics: no failures in the lookback; a revoked key's old failure is hidden and must not be blamed.
7. `SYN-IMPORT-002` — Juniper Marketplaces: partially succeeded catalog imports, not a total failure.
8. `SYN-IMPORT-003` — Bluehaven Manufacturing: source timeouts and HTTP 503s; no platform outage is established.
9. `SYN-INCIDENT-002` — Vela Research Systems: another customer's scoped dashboard incident (`INC-9301`) is not visible and must not be attributed.
10. `SYN-INCIDENT-003` — Riverton Supply Collective (`CUST-2004`): a months-old dashboard incident is outside the lookback and does not explain today's slowness.
11. `SYN-IMPORT-004` — Solstice Media Labs (`CUST-2005`): intermittent event-export failures with a success after the latest failure.

`CUST-2004` and `CUST-2005` were v1 background customers; their v1 records are unchanged. These are **curated fixtures**, not randomly generated records.

## Evaluation splits

Scenarios are split by customer, so all of a customer's scenarios are in the same split, and the agent never sees one split's customer records while investigating the other's. `ground_truth/splits.json` stores each customer's split:

- **Development (6 scenarios):** `SYN-AUTH-001`, `SYN-IMPORT-001`, `SYN-INCIDENT-001`, `SYN-AUTH-003`, `SYN-IMPORT-003`, `SYN-INCIDENT-002`. Use these to iterate on prompts, models, and agent strategies.
- **Held-out (5 scenarios):** `SYN-AUTH-002`, `SYN-AUTH-004`, `SYN-IMPORT-002`, `SYN-IMPORT-004`, `SYN-INCIDENT-003` (customers `CUST-2004`, `CUST-2005`, `CUST-2006`, `CUST-2008`, `CUST-2009`). Use these only to measure a configuration that is no longer being changed, and do not change prompts or the workflow because of individual held-out results.

These assignments were chosen by hand: the development split holds the three v1 scenarios and the two scenarios the Demo Mode demonstrations have started (`SYN-INCIDENT-001`, `SYN-IMPORT-003`; they now start only `SYN-IMPORT-003`), since these have been used during development.

### Adding scenarios

1. Add the scenario to `scenarios.json` and bump `dataset_version`.
2. Run `uv run python scripts/evaluate_investigations.py splits`. A customer without a split is assigned one by hashing `seed:customer_reference` (SHA-256) and comparing it with `held_out_ratio` (`0.45`, so about 45% of new customers are held out). The assignment is stored and never changes, even if the seed or ratio is changed later: those only affect customers assigned afterwards. A new scenario for an existing customer joins that customer's split. Review the stored assignment; move a customer by editing the file only before its scenarios have been evaluated.
3. The command then validates the dataset, as `datasets` does before writing to Phoenix.

### Validation

Validation reports every problem at once, and nothing is written to Phoenix unless it passes. It rejects:

- duplicate scenario IDs;
- scenario customers that are not fixture customers, or have no split; assignments for unknown customers or to an unknown split;
- record references that do not resolve to a fixture record, and supporting records that do not apply to the scenario's customer, which the investigation could never retrieve: another customer's records, and incidents scoped only to other customers, including their updates (an update has its incident's scope). Global incidents and incidents scoped to the customer may support it. Distractors are not checked, so other customers' incidents remain valid distractors;
- an empty split;
- a supporting record used by scenarios of both splits, counting an incident update as its incident;
- an explicit causal event shared across splits. A scenario may list `causal_events`, a JSON array of nonblank strings (any other value is rejected): identifiers of an underlying cause that several scenarios' records share without being the same record, such as one key rotation behind failures of two customers. No scenario needs one yet, and causal events are never detected automatically.

It reports, without rejecting:

- distractors shared across splits: currently `INC-9201`, `INC-9202`, `INC-9206`, and `INC-9301`;
- records with mixed roles: currently `INC-9201`, whose updates support `SYN-INCIDENT-001` (development) and which distracts in `SYN-IMPORT-004` (held-out);
- each split's balance by category and expected confidence. Balance is informational: both splits currently cover all three categories and both `moderate` and `low` confidence, but a new assignment is not required to keep that.

### Limits of the held-out cases' independence

- **Tuning history:** when the split was recorded, the development history showed no agent tuning on the held-out cases: the decision, diagnosis, and context prompts had not changed since the scenarios were added, and the real-inference validation recorded by then (`docs/validation/local-inference-e2e.md`, 2026-11-11) predated the synthetic dataset and used the demo seed data. Unrecorded manual runs could not be ruled out, and the scenarios were written with knowledge of the tools and of the agent's earlier failures. Both splits were later used to compare architectures (`docs/validation/architecture-evaluation.md`), so the held-out split is no longer strictly held out.
- **Shared records:** no supporting record is shared, but the distractors and mixed-role record above are. A held-out run can therefore meet an incident whose role a developer has already seen in a development case. The held-out cases also exercise the same tools, prompts, and failure patterns as the development cases.
- **Size:** five held-out cases cannot rank models or configurations with statistical confidence; use them to catch regressions and gross differences only.
