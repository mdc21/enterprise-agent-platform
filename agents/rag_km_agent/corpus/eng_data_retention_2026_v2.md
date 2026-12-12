---
doc_id: ENG-DATA-2026-v2
title: Data Retention, Archival, and GDPR Erasure Standard (v2.0)
department: engineering
version: "2.0"
effective_date: "2026-06-01"
last_updated: "2026-06-01"
status: active
access_level: internal
owner: Data Platform & Privacy Engineering
tags: [data-retention, gdpr, erasure, logs, backups, privacy]
---

# Data Retention, Archival, and GDPR Erasure Standard (v2.0)

## 1. Standard Retention Windows
- **Security & Financial Audit Logs:** Retained in immutable WORM storage for **7 years**.
- **Application & Telemetry Logs:** Retained in hot storage for **90 days**, then purged.
- **Customer Database Backups:** Rolling encrypted snapshots retained for **35 days**.

## 2. GDPR Right-to-Erasure (DSAR) SLA
Verified customer deletion requests must complete across all primary databases, caches, and search indexes within **30 calendar days** via the automated `privacy-delete-pipeline`. Backup snapshots expire naturally on the 35-day rolling window and are tagged with a tombstone blocklist on restore.
