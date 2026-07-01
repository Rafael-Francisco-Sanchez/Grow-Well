# GrowWell SKILL.md

## Purpose
This file tells an AI assistant (Claude, Gemini, or any ADK-based agent) everything
it needs to know to work safely and effectively on the GrowWell codebase.

---

## What GrowWell is

A **multi-agent nutrition assistant** for parents of children aged **2–10 years**.

Given a natural-language meal description and the child's age, GrowWell:
1. Parses the meal into structured food items (LLM)
2. Converts portions to grams (USDA MCP + LLM fallback)
3. Looks up nutrient densities from USDA FoodData Central (MCP, no LLM)
4. Compares totals to age-appropriate DRI targets (deterministic)
5. Generates prioritised food suggestions for gaps (LLM, constrained)
6. Rewrites those suggestions in parent-friendly language (LLM, creative)

---

## Architecture at a glance

```
User input (NL meal + child age)
        │
        ▼
   Orchestrator  ←──── DailySession (multi-meal accumulation)
        │
   ┌────┴──────────────────────────────────────────────┐
   │  1. MealParserAgent         (LLM, extraction)     │
   │  2. PortionConverterAgent   (MCP → LLM fallback)  │
   │  3. NutritionCalculatorAgent (MCP only, no LLM)   │
   │  4. RDAComparatorAgent      (deterministic)        │
   │  5. RecommendationAgent     (LLM, constrained)     │
   │  6. ExplanationAgent        (LLM, creative)        │
   └───────────────────────────────────────────────────┘
        │
   GrowWellResponse  →  FastAPI  →  UI / console
```

Security layer wraps the entire pipeline:
- `security/guardrails.py` — input sanitisation, injection detection, output filtering
- `security/kill_switch.py` — circuit breaker and feature flags

---

## File map (what each file owns)

| File / Directory | Owns |
|---|---|
| `schemas.py` | All Pydantic inter-agent contracts. Add new nutrient fields here first. |
| `data/rda_table.py` | NIH 2020 DRI constants. `AGE_MIN=2`, `AGE_MAX=10` live here. |
| `orchestrator.py` | Pipeline sequencing, session management, short-circuits. |
| `config.py` | All settings and env vars. No agent reads `os.environ` directly. |
| `agents/base.py` | `AgentSkill` protocol, `SkillDefinition`, `BaseAgent` ABC. |
| `agents/_llm_client.py` | Shared `call_llm()` helper — single patch point for tests. Uses `google.genai`. |
| `agents/meal_parser.py` | Stage 1 — NL → `list[ParsedItem]`. System prompt lives here. |
| `agents/portion_converter.py` | Stage 2 — `ParsedItem` → grams. 4-step resolution ladder. |
| `agents/nutrition_calculator.py` | Stage 3 — grams → `NutrientTotals`. No LLM. |
| `agents/rda_comparator.py` | Stage 4 — `NutrientTotals` → `list[GapResult]`. No LLM. |
| `agents/recommendation_agent.py` | Stage 5 — gaps → food suggestions. Constrained LLM. |
| `agents/explanation_agent.py` | Stage 6 — suggestions → parent prose. Creative LLM. |
| `mcp_servers/usda_fooddata/server.py` | USDA REST API wrapper. Two tools: nutrients + portions. |
| `mcp_servers/usda_fooddata/portion_table.json` | Offline cache of 84 common foods. |
| `tools/usda_tools.py` | ADK `FunctionTool` wrappers around the MCP server functions. |
| `tools/registry.py` | `ToolRegistry` — maps tool names to callables for the Orchestrator. |
| `security/guardrails.py` | Input sanitisation, injection detection, output filtering. |
| `security/kill_switch.py` | Circuit breaker and emergency shutdown flags. |
| `tests/` | pytest suite — 271 tests, 100% production coverage. Run with `pytest`. |

---

## Hard constraints — never violate these

### SDK: google.genai (not google.generativeai)
GrowWell uses the current `google.genai` SDK (`google-genai` package).
The older `google.generativeai` package is **officially deprecated** and must not be added to new code.
All LLM calls go through `agents._llm_client.call_llm()`.
When writing tests, patch at the agent module level: `patch("agents.meal_parser.call_llm", ...)`.

### Age range
- Supported: **2–10 years inclusive**.
- Constants: `AGE_MIN = 2`, `AGE_MAX = 10` in `data/rda_table.py`.
- Both Pydantic schemas (`schemas.py`) and the orchestrator validate this.
- Do **not** add age bands outside this range without updating all three.

### LLM roles — what each agent is and is not allowed to do

| Agent | LLM? | May LLM recall nutrient values? | May LLM invent food names? |
|---|---|---|---|
| MealParserAgent | ✅ | ✗ | ✗ — extract only |
| PortionConverterAgent | ✅ fallback only | ✗ — gram estimate only | ✗ |
| NutritionCalculatorAgent | ✗ | — | — |
| RDAComparatorAgent | ✗ | — | — |
| RecommendationAgent | ✅ | ✗ — gap % only | ✗ — food suggestions only |
| ExplanationAgent | ✅ | ✗ — paraphrase only | ✗ |

### Data grounding
- Nutrient densities **must** come from USDA FoodData Central, never from LLM recall.
- RDA targets **must** come from `data/rda_table.py`, never from LLM recall.
- If the USDA API is unavailable, the item is excluded with a warning — not estimated.

### Medical safety
- GrowWell **must never** suggest supplements, medications, or vitamins.
- GrowWell **must never** diagnose deficiencies or recommend seeing a doctor.
- GrowWell **must never** make statements like "your child has an iron deficiency".
- All of these are enforced by `security/guardrails.py` on LLM output.

---

## How to extend GrowWell

### Add a new nutrient (e.g. zinc)
1. `schemas.py` → add `zinc_mg: float = Field(default=0.0, ge=0.0)` to `NutrientTotals`
2. `mcp_servers/usda_fooddata/server.py` → add USDA nutrient ID to `_NUTRIENT_ID_MAP`
3. `data/rda_table.py` → add `"zinc_mg": float` to `DRIEntry` and values to `RDA_TABLE`
4. `agents/rda_comparator.py` → add `"zinc_mg": ("zinc", "mg")` to `_NUTRIENT_MAP`
5. `agents/recommendation_agent.py` → add zinc food sources to the prompt
6. Add tests in `tests/test_rda_comparator.py` and `tests/test_daily_session.py`

### Add a new agent
1. Create `agents/my_agent.py` inheriting from `BaseAgent`
2. Define `SKILL = SkillDefinition(...)` at module level
3. Implement `async def run(self, ...) -> MyOutputSchema:`
4. Register in `orchestrator.py` between the appropriate pipeline stages
5. Add Pydantic input/output models to `schemas.py`
6. Write tests in `tests/test_my_agent.py`

### Change the supported age range
1. `data/rda_table.py` → update `AGE_MIN`, `AGE_MAX`, `resolve_age_band()`, `RDA_TABLE`
2. `schemas.py` → update `ge=` and `le=` on all `child_age_years` fields
3. `orchestrator.py` → update validation bounds
4. `main.py` → update Pydantic field and argparse help
5. `agents/explanation_agent.py` → update tone boundary and descriptors
6. `tests/test_rda_comparator.py` → update band resolution tests
7. `tests/test_orchestrator.py` → update invalid age tests
8. `tests/test_explanation_agent.py` → update tone boundary tests
9. `tests/fixtures.py` → update demo meal ages
10. `README.md` → update DRI table and age references

---

## Running the project

```bash
# Install
pip install -r requirements.txt

# Configure
cp .env.example .env   # set GOOGLE_API_KEY and USDA_API_KEY

# Test (no API keys needed)
pytest                           # 271 tests, ~0.7s
pytest --cov --cov-report=term   # with coverage — all production modules at 100%

# Console demo
python main.py "half a cup of oatmeal, a banana, and a glass of milk" --age 5

# Multi-meal session (accumulate breakfast + lunch)
python main.py "oatmeal and banana" --age 5
# → prints session_id: abc123
python main.py "cheese sandwich and apple" --age 5 --session abc123

# API server
uvicorn main:app --reload
# → POST /analyse, GET /session/{id}, GET /session/{id}/gaps, GET /health
```

---

## Test files

| File | What it covers |
|---|---|
| `test_rda_comparator.py` | Age-band resolution, status thresholds, 5-nutrient output |
| `test_nutrition_calculator.py` | Gram scaling, USDA misses, exception resilience |
| `test_portion_converter.py` | 4-step resolution ladder, multi-item behaviour |
| `test_meal_parser.py` | Schema validation, malformed LLM output |
| `test_orchestrator.py` | Happy path, 3 short-circuits, input validation, session management, security integration |
| `test_daily_session.py` | `NutrientTotals.add()`, `DailySession` accumulation |
| `test_explanation_agent.py` | Tone calibration, safe fallback, LLM response validation |
| `test_recommendation_agent.py` | Gap filtering, prompt structure, priority sorting |
| `test_guardrails.py` | Input guardrail (injection, length, control chars), output guardrail (medical, supplements, HTML) |
| `test_kill_switch.py` | Kill switch toggle, LLM disable, circuit breaker, session limits |
| `test_tools.py` | ToolRegistry (register, override, health), usda_tools wrappers |
| `test_mcp_server.py` | Portion table, API key, retry logic, nutrient parsing, portion matching |
| `test_llm_call_bodies.py` | `_llm_client.call_llm` directly; all 4 agents' `_call_llm` via per-agent patches |
| `test_config.py` | ModelConfig override, JSON logging, get_api_keys, _require_env |

## Testing conventions

- All tests live in `tests/`. No test file imports from another test file.
- `conftest.py` sets `GOOGLE_API_KEY=test-google-key` and `USDA_API_KEY=test-usda-key`.
- All LLM and HTTP calls are mocked — tests never hit real APIs.
- `pytest.ini` sets `asyncio_mode = auto` — no `@pytest.mark.asyncio` decorators needed.
- Coverage goal: 90 %+ across `agents/`, `data/`, `orchestrator.py`, `schemas.py`.

---

## Security model

### Input guardrails (applied before any LLM call)
- Max input length: 500 characters
- Strip non-printable and control characters
- Detect and reject prompt-injection patterns
- Detect and reject jailbreak attempts

### Output guardrails (applied to every LLM response)
- Strip HTML/script tags
- Detect and reject medical claims ("deficiency", "diagnose", "prescribe")
- Detect and reject supplement recommendations
- Enforce max output lengths per agent

### Kill switch
- `GROWWELL_KILL_SWITCH=true` in env → all pipeline runs return a safe error immediately
- `GROWWELL_DISABLE_LLM=true` → LLM agents return empty output (deterministic agents still run)
- Circuit breaker: after 5 consecutive LLM failures, auto-disables for 60 seconds

### Session security
- Max 20 meals per session (prevents abuse of the daily accumulation endpoint)
- Session IDs are UUIDs (not guessable)
- No PII is stored in sessions (only meal descriptions and nutrients)
