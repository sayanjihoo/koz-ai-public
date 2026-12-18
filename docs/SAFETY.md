# Safety and data handling

## Intended use
Offline research evaluation on authorized data; no clinical decision-making.
No patient-facing diagnosis, recommendation, or interpretation of risk.
The software must not be used to exclude a lesion or decide whether a procedure is necessary.

## Risks to track
Missed findings; false highlights; poor visibility; domain shift; wrong video type; timing/coordinate mismatch; data leakage; overreliance; unauthorized disclosure.

## Controls
- Keep raw predictions available and mark uncertainty.
- Record input type, preprocessing, model version, threshold and evaluation provenance.
- Evaluate by independent patient/procedure groups, report denominators and uncertainty.
- Require human review of all research outputs.
- Use only authorized, appropriately governed data. A private Git repo is not a medical-data store.
- Never include patient data in logs, test fixtures, Git, or external AI services.
- Verify legal and ethical requirements before any hospital study or data transfer.
- Do not imply that research-only labeling is a regulatory exemption.
