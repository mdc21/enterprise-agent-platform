---
doc_id: SEC-AI-2026-v2
title: Enterprise AI and Generative Model Governance Policy (v2.2)
department: security
version: "2.2"
effective_date: "2026-08-01"
last_updated: "2026-08-01"
status: active
supersedes: SEC-AI-2025-v1
access_level: internal
owner: Information Security & AI Governance
tags: [ai, llm, gemini, vertex-ai, governance, security, data-classification]
---

# Enterprise AI and Generative Model Governance Policy (v2.2)

## 1. Approved Enterprise AI Platforms
Apex Cloud Corp permits enterprise AI usage through contractually vetted platforms that enforce **Zero Data Retention (ZDR)** and opt out of model training:
- **Google Cloud Vertex AI & Gemini Enterprise API** (covered under Apex's Enterprise DPA & BAA).
- **GitHub Copilot Enterprise** (organization-managed SSO tenant).
- **Internal Apex Model Gateway** for custom enterprise agents and evaluation pipelines.
- Consumer/personal AI accounts (free tiers without enterprise ZDR agreements) remain **strictly prohibited** for any company data.

## 2. Data Classification Rules for AI Prompts
| Data Tier | Examples | Allowed in Approved ZDR AI Tools? |
|---|---|---|
| Tier 1 – Public | Published docs, marketing copy | Yes |
| Tier 2 – Internal | Internal policies, non-sensitive architecture docs | Yes |
| Tier 3 – Confidential | Source code, customer contracts, roadmap specs | Yes (Enterprise ZDR endpoints only, audit logging enabled) |
| Tier 4 – Restricted | Customer PII, payment card data (PCI), SSNs, credentials, M&A docs | **No — strictly prohibited** unless tokenized/anonymized via the Data Privacy Proxy |

## 3. AI-Assisted Production Code
AI-generated code is **permitted in production repositories** subject to three mandatory controls:
1. All AI-assisted pull requests must undergo **human peer review** by a code owner (self-merging is blocked).
2. Automated SAST, secret scanning, and dependency license checks must pass in CI.
3. For **Tier-0 critical services** (Auth, Billing, Core Inference), two senior engineer approvals are required.

## 4. Onboarding New AI Vendors
Any team wishing to adopt a new foundation model provider or AI SaaS tool must submit a vendor risk intake to the **AI Procurement Review Board (AIPRB)** at least 21 days before pilot start.
