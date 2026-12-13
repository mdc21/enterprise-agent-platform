# Agent Onboarding Guide: Integrating Your Agentic Solution with `eval_framework`

> **Who This Is For:** Any engineering team building an enterprise AI agent—using plain Python (`asyncio` + Pydantic v2), **LangGraph**, **PydanticAI**, **CrewAI**, **Google ADK**, or an external microservice—who wants production safety gates, post-event auditing, variance-aware benchmarking, and automated self-healing without rebuilding governance infrastructure.

---

## 1. Framework-Agnostic Design ("Bring Your Own Agent Runtime")

`packages/eval_framework/` has **zero dependencies** on any orchestration framework or domain backend. It treats your agent as a black-box async function that accepts an input (plus optional revision feedback) and returns a standardized **`ExecutionBundle`**.

| Your Agent's Runtime | Integration Mode | Supported Today? |
|---|---|---|
| **Native Python `asyncio` + Pydantic v2** *(Default)* | Direct `async def` turn callback + `OnlineGateMiddleware` | **Yes (Reference Impls #1 & #2)** |
| **LangGraph** | Call `graph.ainvoke(...)` inside `run_agent` callback; invoke `gate.check_pre_action()` inside your tool-execution node *(dedicated LangGraph helper planned in Phase 4)* | **Yes (via callback contract)** |
| **PydanticAI / CrewAI / Google ADK** | Invoke your runner inside `run_agent` and map trajectory/tool calls to `ExecutionBundle` | **Yes (via callback contract)** |
| **External HTTP / Non-Python Agent** | Thin Python adapter calling your agent's REST/gRPC endpoint and wrapping response into `ExecutionBundle` | **Yes (via callback contract)** |

---

## 2. Responsibility Split: What You Build vs. What the Platform Gives You

| Your Team Provides (Domain-Specific) | Platform Provides Out of the Box (`packages/eval_framework/`) |
|---|---|
| 1. **Versioned `AgentBundle`** (`manifest.yaml`, `prompts/`, `domain_config.yaml`, `verifiers.yaml`) | Immutable version loading/saving, YAML/Pydantic validation, single-source-of-truth model routing |
| 2. **Agent Turn Adapter** returning `ExecutionBundle` (task, trajectory, tool calls, output, `domain_artifacts`) | **Hook 1 Pre-Action Gate** (RBAC, required params, policy limits, HITL escalation) & **Hook 2 Pre-Delivery Gate** (blocking checks, retry loop, timeout fail-safe, safe fallback) |
| 3. **Domain `Verifier` classes** (`should_run()` + `evaluate()`) | Async execution, **Cross-Model Isolation enforcement**, weighted reward math $\frac{\sum W_i S_i}{\sum W_i}$, `verifier_timeout` alerts |
| 4. **Offline `EnvironmentAdapter`** (`setup`, `get_tools`, `capture_state`) + **70/30 `train.jsonl` / `val.jsonl`** | **$N=3$ Variance Benchmark Runner** (mean, min, variance, latency, cost), **PII Redaction**, **SQLite + JSONL TraceStore**, **Regression Queue**, **Human Calibration Queue** + MAE tracking |
| 5. *(Optional)* **Domain Fixer Plugin** (e.g., `update_retrieval_config`, `update_retry_policy`) | **Core Fixer Tools** (`edit_prompt_section` w/ token cap, `add_few_shot_example`, `update_tool_description`), **Six-Step Fixer Loop**, **3-Condition Promotion Gate**, **Git diff & `audit_report.md`** |

---

## 3. Progressive Adoption Path (Start Small, Scale Safely)

Teams do **not** need to adopt every feature on Day 1. Adopt in four incremental levels:

1. **Level 1 — Shadow Post-Event Auditing (Non-Blocking for Caller):**
   - Emit an `ExecutionBundle` after your existing agent replies and call `gate.run_async_post_grading(bundle, agent_bundle)`.
   - *Immediate benefit:* 100% automated cross-model grading, PII-redacted audit ledger, Regression Candidate capture (`reward < 0.70`), configurable Human Calibration sampling, and Trace Viewer UI (`interface/`) without blocking the caller response (runs on in-process `asyncio` tasks today; move to out-of-process Redis/Celery workers in Phase 4 to isolate process CPU).
2. **Level 2 — Real-Time Safety & Quality Gates (Production Protection):**
   - Route mutating/high-risk tool calls through `gate.check_pre_action(bundle, tool_call, agent_bundle)` (Hook 1 HITL & RBAC enforcement).
   - Route user-facing replies through `gate.execute_with_gates(...)` (Hook 2 blocking checks + self-correction retry + safe fallback).
3. **Level 3 — Offline $N=3$ Variance Benchmarking (Pre-Release CI):**
   - Implement `EnvironmentAdapter` (`setup`, `get_tools`, `capture_state`) and a 70/30 Golden Seed benchmark (`train.jsonl` / `val.jsonl`) to catch regressions and variance before every deployment.
4. **Level 4 — Automated Self-Healing Fixer Loop:**
   - Externalize modular prompts (`prompts/system.md`) and tunable knobs (`domain_config.yaml`), register an optional domain `FixerToolSpec`, and run `FixerOptimizationLoop` to generate Promotion-Gated, diff-audited `vN+1` upgrades.

---

## 4. Concrete 4-Step Integration Blueprint

### Step 1: Create Your Versioned `AgentBundle` Directory

```text
agents/<your_agent>/
├── versions/v1/
│   ├── manifest.yaml         # agent_id, execution_profile, model_routing, tool_schemas (RBAC & policy_limits)
│   ├── prompts/
│   │   ├── system.md         # Organized with ## Section headings so Fixer can edit targeted sections
│   │   └── few_shots.json    # Curated examples
│   ├── domain_config.yaml    # Your tunable domain knobs (validated by your Pydantic model)
│   └── verifiers.yaml        # Verifier IDs, mode (pre_action/pre_delivery/async_post), weights & floors
├── verifiers/                # Your Verifier subclasses
├── fixer_plugins/            # Optional domain FixerToolSpec
└── datasets/                 # train.jsonl (70%) + val.jsonl (30%)
```

### Step 2: Emit `ExecutionBundle` & Wrap with `OnlineGateMiddleware`

#### Option A — Default Native Python (`asyncio` + Pydantic v2)

```python
from eval_framework.online_gate import OnlineGateMiddleware
from eval_framework.schemas import AgentBundle, ExecutionBundle, UserContext

async def run_my_agent(task_input: str, revision_feedback: str | None, attempt: int) -> ExecutionBundle:
    # 1. Run your agent logic (inject revision_feedback when attempt > 0)
    # 2. For any mutating tool call, check Hook 1 first:
    #    decision = await gate.check_pre_action(exec_bundle, tool_record, agent_bundle)
    #    if not decision.allowed: handle decision.action ("self_correct" or "hitl_escalate")
    return ExecutionBundle(
        agent_id=agent_bundle.manifest.agent_id,
        agent_version=agent_bundle.manifest.version,
        environment="production",
        task_input=task_input,
        user_context=UserContext(user_id="u123", roles=["internal"]),
        output=final_answer,
        domain_artifacts={"sources": retrieved_docs},  # Any domain data your verifiers inspect
        latency_ms=elapsed_ms,
        token_usage={"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280},
        cost_usd=0.0001,
    )

outcome = await gate.execute_with_gates(
    task_input=user_message,
    agent_bundle=agent_bundle,
    run_agent=run_my_agent,
    schedule_async_grading=True,
)
```

#### Option B — Plugging In a LangGraph Agent (Same `eval_framework`, Zero Core Changes)

```python
async def run_langgraph_agent(task_input: str, revision_feedback: str | None, attempt: int) -> ExecutionBundle:
    # Pass OnlineGateMiddleware into your LangGraph tool node so mutating tools call gate.check_pre_action()
    state_in = {
        "messages": [("user", task_input)],
        "revision_feedback": revision_feedback,
        "user_roles": user_context.roles,
    }
    final_state = await compiled_langgraph.ainvoke(state_in)
    return ExecutionBundle(
        agent_id=agent_bundle.manifest.agent_id,
        agent_version=agent_bundle.manifest.version,
        environment="production",
        task_input=task_input,
        user_context=user_context,
        output=final_state["final_answer"],
        trajectory=final_state["trajectory_steps"],
        tool_calls=final_state["tool_call_records"],
        domain_artifacts=final_state.get("domain_artifacts", {}),
        hitl_escalated=final_state.get("hitl_escalated", False),
    )
```

### Step 3: Implement & Register Your Domain Verifiers

```python
from eval_framework.schemas import ExecutionBundle, VerifierResult, VerifierSpec
from eval_framework.verifier_engine import Verifier, VerifierRegistry

class PolicyComplianceVerifier(Verifier):
    verifier_id = "policy_compliance"
    kind = "deterministic"  # or "fast_llm" / "cross_model_llm"

    def should_run(self, bundle: ExecutionBundle) -> bool:
        return bool(bundle.output.strip())

    async def evaluate(self, bundle: ExecutionBundle, spec: VerifierSpec) -> VerifierResult:
        score = 1.0  # Compute normalized [0.0, 1.0] score
        return VerifierResult(
            verifier_id=self.verifier_id,
            score=score,
            passed=score >= spec.threshold,
            explanation="Clear, actionable explanation (also fed back to agent on Hook 2 retries).",
        )
```

### Step 4: Implement `EnvironmentAdapter` for Isolated Offline Testing & Fixer Loop

```python
from eval_framework.adapters.base import EnvironmentAdapter

class MyMockAdapter(EnvironmentAdapter):
    def setup(self, task_seed: dict) -> None:
        ...  # Seed deterministic snapshot / mock API / ephemeral DB

    def get_tools(self) -> dict:
        return {"my_tool": self._my_tool_fn}

    def capture_state(self) -> dict:
        state = {"mutations": list(self._mutations)}
        self.teardown()
        return state
```

Once those 4 pieces are in place, your agent immediately works with:
- `OnlineGateMiddleware` (Hook 1 + Hook 2 + Stage 2 Async Grading + Regression Queue)
- `SQLiteTraceStore` + `PIIRedactor` + `interface/api.py` Trace Viewer
- `VarianceBenchmarkRunner` ($N=3$ trials) and `FixerOptimizationLoop` (Six-Step Fixer + Promotion Gate + `audit_report.md`)

---

## 5. Governance Requirements Every Onboarded Agent Must Meet

1. **Cross-Model Judge Isolation:** Any `fast_llm` or `cross_model_llm` verifier must use a different model family from `generator_model` in `manifest.yaml` (enforced automatically by `VerifierEngine`).
2. **Precision/Recall Verifier Pairing:** Pair every safety/precision check with a completeness/utility check so the Fixer cannot game rewards by making the agent over-refuse.
3. **Verified RBAC Role Propagation:** Populate `ExecutionBundle.user_context.roles` exclusively from a cryptographically verified auth token (never trust raw JSON body roles or bare headers; enforced in the platform gateway in Phase 3.5 Wave 1).
4. **Strict 70/30 Dataset Split:** Keep `val.jsonl` strictly hidden from the Fixer and calibrate judge accuracy periodically via `TraceStore.list_calibration_items()` against a 1-page domain rubric.
