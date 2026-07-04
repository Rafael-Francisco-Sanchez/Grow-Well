# 🌱 GrowWell

> **GrowWell helps busy parents understand whether their children receive balanced nutrition by combining natural language meal analysis, trusted nutrition data, and a multi-agent AI architecture.**

GrowWell is an AI-powered nutrition assistant for children aged **2–10 years**, built using **Google ADK, Gemini, MCP, FastAPI, and USDA FoodData Central**.

---
## Project Overview

GrowWell enables parents to describe meals in natural language and receive an age-specific nutritional analysis. The system retrieves trusted nutrient data from USDA FoodData Central, compares intake against recommended daily nutrient targets, and presents easy-to-understand dashboards and guidance.

---

## Why GrowWell?

Busy parents often struggle to know whether their children receive balanced nutrition throughout the day. GrowWell simplifies this process by analysing meals described in natural language, comparing nutrients against age-specific recommendations, and providing easy-to-understand nutrition insights.

## Key Features

- Natural language meal analysis
- Multi-agent AI architecture
- USDA FoodData Central integration through MCP
- Daily nutrient tracking
- Session-based meal history
- Age-specific nutrient comparison
- Parent-friendly nutrition guidance
- FastAPI web application
  
---

## Architecture

```
Parent input (NL)
       │
       ▼
┌─────────────────────────────────────────────────────┐
│                    Orchestrator                      │
│   session state · pipeline sequencing · errors      │
└──────┬───────────────────────────────────┬──────────┘
       │                                   │
  ┌────▼─────┐  ┌──────────────┐  ┌───────▼──────────┐
  │  Meal    │  │   Portion    │  │   Nutrition      │
  │  Parser  │→ │  Converter   │→ │   Calculator     │
  │  (LLM)   │  │ (MCP+LLM fb)│  │  (USDA MCP only) │
  └──────────┘  └──────────────┘  └──────────────────┘
                                          │
                                   ┌──────▼──────────┐
                                   │  RDA Comparator │
                                   │  (deterministic)│
                                   └──────┬──────────┘
                              ┌───────────┴───────────┐
                         ┌────▼─────┐         ┌───────▼──────┐
                         │  Recom-  │         │ Explanation  │
                         │ mendation│         │    Agent     │
                         │  (LLM)   │         │    (LLM)     │
                         └──────────┘         └──────────────┘
                                   │
                            GrowWellResponse → UI / console
```

**Grounding strategy** — hallucinations are prevented by architecture, not prompting:
- Nutrient values come exclusively from USDA FoodData Central (MCP). No LLM ever recalls a nutrient density.
- RDA targets are hardcoded from NIH 2020 DRI tables (`data/rda_table.py`). No LLM recalls a target.
- LLMs only receive derived facts (gap percentages, status labels) — never raw gram values.

---

## Security architecture

GrowWell has three independent protection layers:

**Input guardrails** (`security/guardrails.py`) — applied to every user message before any LLM call:
- Max 500 characters per meal description
- Strips non-printable and control characters
- Detects and blocks prompt-injection patterns (role-switching, delimiter injection, base64-encoded payloads)

**Output guardrails** (`security/guardrails.py`) — applied to every raw LLM response:
- Blocks medical claims ("deficiency", "diagnose", "disorder")
- Blocks supplement/medication recommendations
- Strips HTML and script tags
- Enforces max output length (2 000 characters)

**Kill switch + circuit breaker** (`security/kill_switch.py`):
- `GROWWELL_KILL_SWITCH=true` — blocks all pipeline runs immediately (env var or `POST /admin/kill-switch`)
- `GROWWELL_DISABLE_LLM=true` — skips all LLM calls; deterministic agents still run
- Circuit breaker — trips automatically after 5 consecutive LLM failures, resets after 60 seconds

---

       ## Quick start
       
       ### 1. Prerequisites
       
       - Python 3.11+
       - A [Google AI Studio API key](https://aistudio.google.com/app/apikey) (Gemini)
       - A [USDA FoodData Central API key](https://fdc.nal.usda.gov/api-key-signup.html) (free)
       
       ### 2. Install
       
       ```bash
       git clone https://github.com/Rafael-Francisco-Sanchez/Grow-Well.git
       cd Grow-Well
       pip install -r requirements.txt
       ```
       
       For a fully reproducible install (exact versions used during development):
       
       ```bash
       pip install -r requirements-lock.txt
       ```
       
       ### 3. Configure
       
       ```bash
       cp .env.example .env
       # Edit .env and set GOOGLE_API_KEY and USDA_API_KEY
       ```
       
       ### 4. Run tests (no API keys needed)
       
       ```bash
       pytest
       ```
       
       Expected output: **273 passed**.
       
       ### 5. Run the console demo
       
       ```bash
       # Meal 1 — iron-poor toddler breakfast
       python main.py "half a cup of oatmeal with milk, a banana, and a glass of orange juice" --age 3
       
       # Meal 2 — calcium-poor school lunch
       python main.py "two slices of whole wheat bread with peanut butter, an apple, and apple juice" --age 8
       
       # Meal 3 — well-balanced dinner
       python main.py "a cup of brown rice, grilled chicken breast, steamed broccoli, and a glass of milk" --age 9
       
       # Run all three reference meals in sequence
       python -m tests.fixtures
       ```
       
       ### 6. Run the API server

       ```bash
       uvicorn main:app --reload
        ```

        **Web Application**

        http://127.0.0.1:8000

        **API Documentation**

        http://127.0.0.1:8000/docs ```
       
       | Endpoint | Method | Purpose |
       |---|---|---|
       | `/analyse` | POST | Analyse a meal, optionally within a session |
       | `/session/{id}` | GET | Full daily session with running totals |
       | `/session/{id}/gaps` | GET | Daily gap analysis across all logged meals |
       | `/health` | GET | Pipeline status, circuit breaker state, tool registry |
       | `/admin/kill-switch` | POST | Engage/disengage the hard kill switch |
       | `/admin/reset-breaker` | POST | Manually reset the circuit breaker |
       
       POST `/analyse` — analyse a single meal:
       ```json
       {
         "meal_description": "half a cup of oatmeal and a banana",
         "child_age_years": 5,
         "session_id": null
       }
       ```
       
       Pass the returned `session_id` on subsequent calls to accumulate meals across a day:
       
       ```bash
       # Log breakfast
       curl -X POST /analyse -d '{"meal_description":"oatmeal and banana","child_age_years":5}'
       # → {"session_id": "abc123", "meal_id": "d4e5f6", ...}
       
       # Log lunch — pass session_id to accumulate
       curl -X POST /analyse -d '{"meal_description":"cheese sandwich","child_age_years":5,"session_id":"abc123"}'
       
       # Get daily gap analysis across all logged meals
       curl /session/abc123/gaps
       ```
       
       ---
       
       ## Developer tools
       
       **`tools/usda_tools.py`** — ADK `FunctionTool` wrappers for both USDA endpoints. Import `build_adk_tools()` when building an `LlmAgent` that needs direct USDA access.
       
       **`tools/registry.py`** — `ToolRegistry` maps tool names to callables. Use `ToolRegistry.override(name, mock_fn)` in tests to inject mocks without touching import paths.
       
       **`SKILL.md`** — AI assistant onboarding document. Contains the complete file map, hard constraints (age range, LLM roles, data grounding rules), extension guides, and the security model. Any AI coding assistant working on this codebase should read this file first.

---

## Project structure

```
growwell/
├── agents/
│   ├── base.py                  # AgentSkill protocol + BaseAgent ABC
│   ├── meal_parser.py           # NL → ParsedItem list  (LLM)
│   ├── portion_converter.py     # ParsedItem → NormalizedItem  (MCP + LLM fb)
│   ├── nutrition_calculator.py  # NormalizedItem → NutrientTotals  (MCP only)
│   ├── rda_comparator.py        # NutrientTotals → GapResult list  (deterministic)
│   ├── recommendation_agent.py  # GapResult → Recommendation list  (LLM)
│   └── explanation_agent.py     # Recommendation → parent prose  (LLM)
├── mcp_servers/
│   └── usda_fooddata/
│       ├── server.py            # USDA FoodData Central REST wrapper
│       └── portion_table.json   # Offline cache — 56 common foods
├── data/
│   └── rda_table.py             # NIH 2020 DRI constants + age-band resolver
├── tests/
│   ├── conftest.py              # Shared fixtures, sys.path, API key stubs
│   ├── fixtures.py              # Three reference demo meals
│   ├── test_meal_parser.py
│   ├── test_nutrition_calculator.py
│   ├── test_orchestrator.py     # Integration tests — full pipeline mocked
│   ├── test_portion_converter.py
│   └── test_rda_comparator.py
├── schemas.py                   # All Pydantic inter-agent contracts
├── orchestrator.py              # Pipeline runner + session management
├── config.py                    # Settings singleton, per-agent model IDs
├── main.py                      # FastAPI app + console demo entry point
├── conftest.py                  # Project-root pytest config
└── pytest.ini                   # asyncio_mode=auto + test paths
```

---

## Configuration reference

All settings live in `.env` (copy from `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | *(required)* | Gemini API access |
| `USDA_API_KEY` | *(required)* | USDA FoodData Central |
| `GROWWELL_MODEL_OVERRIDE` | unset | Force all agents to one model |
| `GROWWELL_MODEL_PARSER` | `gemini-2.5-flash` | Meal Parser model |
| `GROWWELL_MODEL_CONVERTER` | `gemini-2.5-flash` | Portion Converter fallback model |
| `GROWWELL_MODEL_RECOMMENDATION` | `gemini-2.5-pro` | Recommendation Agent model |
| `GROWWELL_MODEL_EXPLANATION` | `gemini-2.5-pro` | Explanation Agent model |
| `GROWWELL_MIN_CONFIDENCE` | `0.4` | Drop parsed items below this confidence |
| `GROWWELL_USDA_TIMEOUT` | `5.0` | USDA API request timeout (seconds) |
| `GROWWELL_LOG_LEVEL` | `INFO` | Python logging level |

---

## Pipeline short-circuits

The Orchestrator exits early in three scenarios, skipping all downstream LLM calls:

| Condition | Response |
|---|---|
| Meal Parser returns no items | `error: "Could not identify any foods"` |
| Portion Converter resolves nothing | `error: "None of the foods could be converted"` |
| All nutrients meet RDA (≥ 80%) | Positive summary, no recommendations generated |

---

## Nutrient targets (NIH 2020 DRI)

| Age band | Protein (g/day) | Iron (mg/day) | Calcium (mg/day) | Vitamin D (mcg/day) | Fiber (g/day) |
|---|---|---|---|---|---|
| 2–4 years | 13 | 7 | 700 | 15 | 19 |
| 5–10 years | 19 | 10 | 1 000 | 15 | 25 |

Source: National Academies of Sciences, Engineering, and Medicine — DRI 2020.
Note: GrowWell supports children aged **2–10 years only**. The 2–4 band uses NIH 1–3 DRI values; the 5–10 band uses NIH 4–8 DRI values (conservative for 9–10 year olds).

---

## Extending GrowWell

**Add a nutrient** (e.g. zinc):
1. Add `zinc_mg: float` to `NutrientTotals` in `schemas.py`
2. Add USDA nutrient ID → field mapping in `mcp_servers/usda_fooddata/server.py` (`_NUTRIENT_ID_MAP`)
3. Add RDA values to `data/rda_table.py` (`RDA_TABLE` + `DRIEntry`)
4. Add `"zinc_mg": ("zinc", "mg")` to `_NUTRIENT_MAP` in `agents/rda_comparator.py`

**Swap the LLM provider**: Each agent's `_call_llm` method is self-contained. Replace the `google.generativeai` calls with any provider SDK — the agent contracts (Pydantic in/out) don't change.

**Add a UI**: `main.py` already exposes a FastAPI `POST /analyse` endpoint that returns `GrowWellResponse` as JSON. Point any frontend at it.

---

## Future Roadmap

We envision GrowWell evolving into a comprehensive AI-powered nutrition companion for families. Planned enhancements include:

- 📱 Native Android and iOS applications
- 🎤 Voice-based meal logging
- 📷 AI-powered meal image recognition
- 📦 Barcode scanning for packaged foods
- 🥗 Personalized meal planning based on nutrient gaps
- ⚠️ Allergy-aware and dietary preference recommendations
- 🌍 Multi-language support
- ☁️ Cloud deployment with secure user accounts
- 📈 Long-term nutrition tracking and progress reports
- ⌚ Integration with wearable devices and pediatric health platforms
  
---

## Team

**GrowWell**

- Sowmya Ravendran
- Rafael Francisco Sanchez
---

## Acknowledgements

Developed as part of the Google Agents Intensive Capstone under the Agent for Good track.

---

## Data sources

- **Nutrient data**: [USDA FoodData Central](https://fdc.nal.usda.gov/) — Foundation Foods dataset
- **RDA targets**: [NIH Dietary Reference Intakes](https://www.ncbi.nlm.nih.gov/books/NBK56068/) — 2020 edition
- **LLM**: Google Gemini 2.5 Flash / Pro via [Google AI Studio](https://aistudio.google.com/)
