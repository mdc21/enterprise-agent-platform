---
doc_id: SEC-AI-2025-v1
title: AI and External LLM Acceptable Use Policy (2025 Edition)
department: security
version: "1.0"
effective_date: "2025-02-01"
last_updated: "2025-02-01"
status: deprecated
superseded_by: SEC-AI-2026-v2
access_level: internal
owner: Information Security
tags: [ai, llm, security, governance, acceptable-use]
---

# AI and External LLM Acceptable Use Policy (2025 Edition)

> **Deprecation Notice:** Superseded on 2026-08-01 by `SEC-AI-2026-v2` (Enterprise AI & Generative Model Governance Policy v2.2).

## 1. Blanket Restriction on External LLMs
Due to model training and data leakage concerns, employees are **prohibited from using any external generative AI or LLM APIs** (including cloud-hosted Gemini, OpenAI, or Claude endpoints) for work tasks. Only the self-hosted internal sandbox model (`apex-llm-sandbox`) may be used.

## 2. Production Code Prohibition
AI-generated code is **strictly prohibited** in production repositories and customer-facing services.
