# Launch checklist (before any real user sees the agent)

Each item is a blocker. Tick it with the date and the evidence.

## Correctness
- [ ] The refund rules are checked against an official Railway Board or IRCTC notice, and `RULES_2026.verified` is
      set to True with the source in `rules.py`. Until then the app must say the figures are an unofficial estimate.
- [ ] Every reply that states an amount comes from a tool result (the strict grader's `no_claim_before_result`).
- [ ] The app shows "unofficial, not affiliated with Indian Railways or IRCTC" on every screen.

## Users and data (India's DPDP Act and Rules)
- [ ] 18+ confirmation at sign-up (users under 18 would need verifiable parental consent).
- [ ] An itemized consent notice in plain language, naming each model provider and that processing may happen
      outside India.
- [ ] Using conversations for evaluation or training is a separate opt-in, off by default.
- [ ] PII is redacted before anything is logged or stored (phone numbers, emails, PNR, Aadhaar-like numbers).
- [ ] Self-serve deletion and consent withdrawal work end to end.
- [ ] A grievance contact and a breach-response note (the Board expects a report within 72 hours).
- [ ] The workflow never asks for a PNR, payment details or an identity number.

## Cost and abuse
- [ ] Hard spend limits at every provider; a daily spend cap in the app; a kill switch.
- [ ] Per-user daily message quotas and invite codes.
- [ ] Model API keys only on the server.

## Operations
- [ ] An uptime check, and the health endpoint wired to it.
- [ ] A release is blocked unless the frozen eval set passes the CI gate.
- [ ] Latency p50/p95 and cost per conversation are visible on the metrics endpoint.
