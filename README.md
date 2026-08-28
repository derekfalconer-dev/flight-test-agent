# Flight Test Agent Prototype

## Advisory requirement-to-scenario generation

Requirement generation is advisory only. The LLM is used to interpret a natural-language requirement and propose a structured scenario, but it never executes a vehicle or simulator and never decides PASS/FAIL.

Flow:

```text
natural-language requirement
  -> ScenarioGenerator provider
  -> constrained structured model response
  -> deterministic local scenario validation
  -> .proposed.yaml file
  -> human review
  -> later separate explicit execution
```

The current generator only supports trusted GPS-loss scenario fields already accepted by the local validator. Unsupported requirements return an explicit unsupported result instead of inventing new vehicle commands, simulator parameters, code, or fault primitives.

Campaign planning is also advisory only. It may propose multiple verification and characterization cases, but local deterministic code computes `execution_status` and `missing_capabilities` only from structured trigger, fault, and acceptance fields. Titles, rationales, and descriptions are explanatory and never make a case executable. Unsupported structured concepts such as `flight_phase`, `waypoint_transition`, `between_waypoints`, `repeated_gps_loss`, or `degraded_gps_recovery` are kept in the proposal as BLOCKED capability backlog items until explicit handlers are implemented.

Example:

```bash
python src/requirement_generator.py --requirement-id REQ-NAV-002 --requirement-text "During an autonomous mission, a 5-second GPS loss shall not cause loss of the vehicle and the mission shall resume after GPS restoration." --output scenarios/generated/req_nav_002.proposed.yaml
```

Environment variables:

- `OPENAI_API_KEY`: required for the OpenAI provider.
- `OPENAI_MODEL`: optional model override. A CLI `--model` option is also available.

Generated files use `.proposed.yaml` terminology and are not overwritten unless `--overwrite` is supplied. Campaign proposal YAML is formatted as a human-review document with a campaign header, summary counts, test-card-style case entries, concise `status` / `blocked_by` fields, and a readable capability backlog. Human review is required before using any generated proposal with the separate mission execution path.

## Trusted trigger capabilities

Trusted GPS-loss scenarios may now use deterministic local trigger types:

- `mission_sequence`: fires when mission telemetry reaches or passes a concrete sequence.
- `flight_phase`: fires when local telemetry matches one of `takeoff`, `climb`, `cruise`, `descent`, `landing`, or `rtl`.
- `between_waypoints`: projects current lat/lon onto the trusted mission leg and fires when clamped along-track progress reaches the requested fraction.
- `waypoint_transition`: fires when mission telemetry advances into a requested sequence.

Flight phases are explicit predicates over observed mode, armed state, relative altitude, and climb rate; free-form LLM descriptions never decide live trigger timing. As these trigger capabilities become trusted, campaign cases using them can become `EXECUTABLE`, while unsupported fault concepts such as repeated GPS loss or degraded GPS recovery remain `BLOCKED`.

Live SITL examples are intentionally manual and require an explicit execution flag:

```bash
python src/mission_runner.py --execute-scenario --scenario scenarios/req_nav_001.yaml
python src/campaign.py --requirement-id REQ-NAV-001 --requirement-text "During an autonomous mission, a 5-second GPS loss shall not cause loss of the vehicle and the mission shall resume after GPS restoration." --output scenarios/generated/req_nav_001_campaign.proposed.yaml --overwrite
```
