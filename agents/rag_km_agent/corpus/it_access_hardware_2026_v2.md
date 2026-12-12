---
doc_id: IT-ACCESS-2026-v2
title: IT Access Control, VPN, and Hardware Lifecycle Standard (v2.4)
department: it
version: "2.4"
effective_date: "2026-05-20"
last_updated: "2026-05-20"
status: active
access_level: internal
owner: Enterprise IT & Identity
tags: [it, mfa, fido2, vpn, laptop, offboarding, hardware, lost-device]
---

# IT Access Control, VPN, and Hardware Lifecycle Standard (v2.4)

## 1. Authentication & MFA Standards
- Single Sign-On (SSO) via **Okta** is mandatory for all corporate SaaS and internal applications.
- **FIDO2 hardware security keys** (e.g., YubiKey 5 Series or Touch ID WebAuthn platform authenticators) are **mandatory for all production infrastructure, cloud console, and admin access**.
- Legacy SMS and app-based TOTP MFA fallbacks are **deprecated and disabled for Engineering and IT Admin groups**.

## 2. Corporate VPN & Network Access
- Remote access to private VPCs, staging clusters, and internal admin dashboards uses **Tailscale Enterprise** integrated with Okta device posture checks (disk encryption + CrowdStrike EDR active).
- Split-tunneling is enabled for general internet traffic; all `*.internal.apexcloud.io` routes traverse the encrypted Tailscale mesh.

## 3. Laptop Refresh Lifecycle
- **Standard corporate laptops:** Refreshed every **36 months**.
- **Engineering & ML high-compute workstations:** Refreshed every **24 months**.
- Refresh requests open automatically in ServiceNow 60 days prior to eligibility.

## 4. Lost or Stolen Devices
- Any lost or stolen corporate laptop, phone, or hardware security key must be reported within **2 hours** to the IT Helpdesk via `#it-security-urgent` or the 24/7 hotline (`+1-800-555-0199`).
- IT initiates an immediate **remote wipe via Jamf/Intune** and revokes active Okta + Tailscale sessions.
- If the device held local credentials or unencrypted Tier-3/Tier-4 files, IT automatically escalates to SOC under `SEC-IR-2026-v2`.

## 5. Employee Offboarding Access Revocation
- **Involuntary termination:** All SSO, VPN, GitHub, and cloud credentials must be revoked within **15 minutes** of HR notification.
- **Voluntary departure:** Access is revoked at **17:00 local time on the employee's final working day**.
