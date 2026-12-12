---
doc_id: ENG-DEPLOY-2026-v3
title: Production Deployment and Change Management Runbook (v3.0)
department: engineering
version: "3.0"
effective_date: "2026-07-01"
last_updated: "2026-07-01"
status: active
access_level: internal
owner: Platform Reliability Engineering
tags: [deployment, canary, rollback, freeze, cab, engineering, sre]
---

# Production Deployment and Change Management Runbook (v3.0)

## 1. Deployment Freeze Windows
Standard production releases are blocked during the following freeze windows:
- **Weekly Freeze:** Fridays after **14:00 UTC** through Monday **06:00 UTC**.
- **Quarter-End Freeze:** The **last 3 business days** of every fiscal quarter.
- **Emergency Hotfix Bypass:** Permitted during freezes only for active SEV-1/SEV-2 mitigation and requires documented approval in Slack `#prod-change-approvals` from **both the VP of Engineering and the On-Call Principal Engineer**.

## 2. Progressive Canary Rollout Stages
All stateless production services must roll out via Argo Rollouts using four stages:
1. **1% traffic** — minimum **15-minute** soak window
2. **10% traffic** — minimum **15-minute** soak window
3. **50% traffic** — minimum **15-minute** soak window
4. **100% traffic** — full promotion

## 3. Automated Rollback Triggers
Argo Rollouts automatically aborts and rolls back a release if any of the following thresholds breach over a 5-minute sliding window:
- HTTP 5xx error rate exceeds **0.5%**.
- **p99 latency exceeds 2.0x** the rolling 7-day baseline.
- Pod crash-loop restarts exceed **3 restarts** within 10 minutes.

## 4. Change Advisory Board (CAB) Requirements
Changes affecting **Tier-0 services** (**Auth, Billing, and Core Inference**) require Change Advisory Board (CAB) approval at least 24 hours before rollout, in addition to two senior engineer code reviews.
