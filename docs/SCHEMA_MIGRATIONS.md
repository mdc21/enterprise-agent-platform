# Schema Versioning & Migration Policy (`eval-framework`)

`eval-framework` follows **Semantic Versioning (`MAJOR.MINOR.PATCH`)** starting at `0.4.0` (Phase 4 Wave A) toward `1.0.0`.

## Versioned Artifacts

Both core persisted/tracked schemas carry an explicit `schema_version` field:

| Schema | Location | Current Version | Compatibility Guarantee |
| :--- | :--- | :---: | :--- |
| `AgentManifest` | `agents/<id>/versions/vN/manifest.yaml` | `"1.0"` | Minor additions are additive with defaults; breaking changes bump major (`"2.0"`) and ship a migration helper. |
| `ExecutionBundle` | `SQLiteTraceStore.trace_revisions` / OTLP exports | `"1.0"` | Backward-compatible readers accept pre-1.0 traces via `migrate_execution_bundle_dict()`. |
| `AuditEvidencePack` | Signed evidence bundles (`pack_schema_version`) | `"1.0"` | Schema changes bump `pack_schema_version` with migration notes here. |

## Migration Notes

### Upgrading from Pre-Phase-4 (`0.1.x` – `0.3.5`) → `0.4.0` (`schema_version: "1.0"`)

1. **`manifest.yaml`:** `AgentBundle.from_dir()` automatically invokes `migrate_manifest_dict()`, defaulting missing `schema_version` fields to `"1.0"`. New or regenerated bundles explicitly stamp `schema_version: "1.0"`.
2. **Legacy SQLite `.eval_store/eval_platform.db`:** `SQLiteTraceStore` automatically upgrades pre-Wave-3 `audit_events` tables into hash-chained `audit_events` (`seq`, `prev_hash`, `hash`) while archiving legacy tables/logs (`audit_events_legacy_v0`, `audit_trail.legacy_v0.jsonl`) and copying legacy `traces` rows into immutable `trace_revisions` (`revision=1`).
3. **Custom `EnvironmentAdapter` implementations:** Remove any `self.teardown()` call from inside `capture_state()`. The framework now calls `acapture_state()` followed by explicit `ateardown()` in a `finally:` block. Synchronous adapters continue working automatically through `EnvironmentAdapter`'s built-in async shim.

## Level 1 Shadow Auditing (External Repos)

External teams can adopt `eval-framework` incrementally without pulling `chromadb` or `fastapi`:

```bash
pip install eval-framework           # Core only (pydantic, PyYAML, httpx, cryptography)
pip install "eval-framework[gemini]" # Optional Gemini SDK extra
```

```python
from eval_framework.shadow import ShadowAuditor

auditor = ShadowAuditor(agent_id="my_billing_agent", store_dir=".eval_store")
trace, evaluation = await auditor.record_and_audit(
    task_input=user_query,
    output=agent_answer,
    user_id=verified_sub,
    roles=verified_roles,
)
```
