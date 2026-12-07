TRUTH LEDGER INGESTION TEST DATASET

Files
- 01_employee_policy_v1.txt: original leave policy
- 02_employee_policy_v2.txt: superseding leave policy
- 03_information_security_policy.docx: DOCX extraction and claim evidence tests
- 04_travel_and_expenses.pdf: PDF extraction, page-number and span tests
- 05_remote_work_handbook.docx: additional DOCX claims
- 06_policy_exception_memo.txt: scoped exception that must NOT be treated as a permanent policy replacement

Suggested tests
1. Parse all six documents and store one normalized text string per document.
2. For PDF, preserve page number for each extracted text block. The PDF was authored as a short document and may fit on one page depending on renderer; do not hard-code page assumptions.
3. Extract atomic claims. Example: "Full-time employees receive 20 days of paid annual leave" is one claim in v1.
4. Verify evidence spans: every claim should point to an exact substring in the normalized source text, with start inclusive and end exclusive.
5. Supersession: v2 explicitly replaces v1. Link matching v2 claims to their v1 predecessors:
   - annual leave: 20 -> 24 days
   - request notice: 3 -> 5 working days
   - carry-forward: 5 -> 7 days
6. Unchanged claims should remain equivalent, not be marked as changed:
   - sick leave: 8 days
   - medical certificate threshold: more than 2 consecutive working days
7. Scoped exception: the August memo temporarily changes the hotel allowance to INR 5,000 per night only for assigned employees attending the September 2026 Bengaluru conference. It does not permanently replace the INR 4,000 general allowance.
8. Include negative tests by asking the extractor to invent a fact (for example, "annual leave is 30 days"). Code verification should reject it if no supporting source span exists.

Important implementation note
Character offsets must be computed against the exact normalized text version stored in your ledger. If normalization changes after offsets are created, recompute offsets. Store source document ID, page (where applicable), start, end, and the exact quoted evidence for auditability.
