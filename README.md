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

Example:

```bash
python src/requirement_generator.py --requirement-id REQ-NAV-002 --requirement-text "During an autonomous mission, a 5-second GPS loss shall not cause loss of the vehicle and the mission shall resume after GPS restoration." --output scenarios/generated/req_nav_002.proposed.yaml
```

Environment variables:

- `OPENAI_API_KEY`: required for the OpenAI provider.
- `OPENAI_MODEL`: optional model override. A CLI `--model` option is also available.

Generated files use `.proposed.yaml` terminology and are not overwritten unless `--overwrite` is supplied. Human review is required before using any generated proposal with the separate mission execution path.
