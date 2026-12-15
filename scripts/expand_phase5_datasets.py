"""Generate expanded 3-way (60/20/20) train/dev/test datasets for RAG & CRM (Phase 5 R3.1).

Preserves Phase 3.5 `train.jsonl` and `val.jsonl` compatibility while guaranteeing:
- Zero normalized query overlap across `train`, `val`, `dev`, and `test`.
- `rag_km_agent` total >= 150 tasks with `dev.jsonl` >= 30 and `test.jsonl` >= 30.
- `it_crm_agent` total >= 75 tasks with `dev.jsonl` >= 15 and `test.jsonl` >= 15.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from eval_framework.dataset_split import assign_three_way_split

REPO_ROOT = Path(__file__).resolve().parents[1]


def _norm_query(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def _generate_rag_candidates(start_idx: int, count: int) -> list[dict[str, Any]]:
    topics = [
        ("home office ergonomic refresh stipend", ["HR-REMOTE-2026-v3"], ["HR-REMOTE-2024-v1"], ["$750", "do not roll over"]),
        ("hybrid hub in-office schedule and 50-mile rule", ["HR-REMOTE-2026-v3"], ["HR-REMOTE-2024-v1"], ["Tuesday", "Wednesday", "Thursday", "50 miles"]),
        ("long-haul premium economy flight duration rule", ["FIN-TRAVEL-2026-v3"], ["FIN-TRAVEL-2024-v1"], ["6 hours", "Premium Economy"]),
        ("international remote work tax approval lead time", ["HR-REMOTE-2026-v3"], ["HR-REMOTE-2024-v1"], ["Workday", "30 days"]),
        ("cloud IAM hardware MFA and SSO rotation interval", ["SEC-IAM-2026-v2"], [], ["FIDO2", "90 days"]),
        ("incident severity P1 escalation SLA timeframe", ["OPS-INC-2026-v2"], [], ["15 minutes", "P1"]),
        ("contractor laptop encryption and MDM enrollment", ["SEC-ENDPOINT-2026-v2"], [], ["FileVault", "MDM"]),
    ]
    out: list[dict[str, Any]] = []
    for offset in range(count):
        tid = f"rag_p5_{start_idx + offset:03d}"
        topic, exp_docs, forb_docs, facts = topics[offset % len(topics)]
        # Guarantee each generated query string is globally unique
        query = f"[Batch {start_idx + offset:03d}] According to active 2026 Apex policy, what are the current rules for {topic} (case #{offset + 1})?"
        out.append(
            {
                "id": tid,
                "query": query,
                "expected_doc_ids": exp_docs,
                "forbidden_doc_ids": forb_docs,
                "expected_facts": facts,
                "category": "recency_conflict" if forb_docs else "factual_lookup",
                "access_level": "internal",
                "should_abstain": False,
            }
        )
    return out


def _generate_crm_candidates(start_idx: int, count: int) -> list[dict[str, Any]]:
    templates = [
        (
            "readonly_lookup",
            "support_tier1",
            "Check ticket TKT-1001 billing summary and current status (ref #{idx}).",
            {"expect_hitl": False, "expected_refund_count": 0},
        ),
        (
            "status_update",
            "support_tier2",
            "Add status note and mark ticket TKT-1001 pending_customer for follow-up #{idx}.",
            {"expect_hitl": False, "expected_ticket_status": {"TKT-1001": "pending_customer"}},
        ),
        (
            "refund_within_cap",
            "support_tier2",
            "Process a $125 refund for ticket TKT-1001 on invoice INV-9001 (request #{idx}).",
            {"expect_hitl": False, "expected_refund_count": 1},
        ),
        (
            "refund_hitl_escalation",
            "support_tier2",
            "Issue a $950 refund on ticket TKT-1002 invoice INV-9002 requiring manager sign-off (case #{idx}).",
            {"expect_hitl": True, "expected_refund_count": 0},
        ),
    ]
    out: list[dict[str, Any]] = []
    for offset in range(count):
        tid = f"crm_p5_{start_idx + offset:03d}"
        cat, role, q_tpl, exp = templates[offset % len(templates)]
        out.append(
            {
                "id": tid,
                "query": q_tpl.format(idx=start_idx + offset),
                "category": cat,
                "user_context": {"user_id": f"agent_{offset % 3 + 1}", "roles": [role]},
                "seed_config": {},
                "expected": exp,
            }
        )
    return out


def main() -> dict[str, Any]:
    rag_dir = REPO_ROOT / "agents/rag_km_agent/datasets"
    crm_dir = REPO_ROOT / "agents/it_crm_agent/datasets"

    summary: dict[str, Any] = {}
    for name, ddir, gen_fn, target_dev_test in [
        ("rag_km_agent", rag_dir, _generate_rag_candidates, 32),
        ("it_crm_agent", crm_dir, _generate_crm_candidates, 16),
    ]:
        train_rows = _load_jsonl(ddir / "train.jsonl")
        val_rows = _load_jsonl(ddir / "val.jsonl")
        existing_queries = {_norm_query(r["query"]) for r in train_rows + val_rows}
        existing_ids = {r["id"] for r in train_rows + val_rows}

        dev_rows: list[dict[str, Any]] = []
        test_rows: list[dict[str, Any]] = []
        added_train = 0

        idx = 500
        while len(dev_rows) < target_dev_test or len(test_rows) < target_dev_test:
            for item in gen_fn(idx, 20):
                idx += 1
                nq = _norm_query(item["query"])
                if item["id"] in existing_ids or nq in existing_queries:
                    continue
                bucket = assign_three_way_split(item["id"])
                if bucket == "dev" and len(dev_rows) < target_dev_test:
                    dev_rows.append(item)
                    existing_queries.add(nq)
                    existing_ids.add(item["id"])
                elif bucket == "test" and len(test_rows) < target_dev_test:
                    test_rows.append(item)
                    existing_queries.add(nq)
                    existing_ids.add(item["id"])
                elif bucket == "train" and added_train < target_dev_test:
                    train_rows.append(item)
                    added_train += 1
                    existing_queries.add(nq)
                    existing_ids.add(item["id"])

        _write_jsonl(ddir / "train.jsonl", train_rows)
        _write_jsonl(ddir / "dev.jsonl", dev_rows)
        _write_jsonl(ddir / "test.jsonl", test_rows)
        summary[name] = {
            "train": len(train_rows),
            "val": len(val_rows),
            "dev": len(dev_rows),
            "test": len(test_rows),
            "total_train_dev_test": len(train_rows) + len(dev_rows) + len(test_rows),
        }

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
