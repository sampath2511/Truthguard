# TruthGuard Retriever test pack: Nexora Technologies (fictional company)

All documents are made up. They are designed to trigger every behaviour the Retriever must handle:
explicit supersession, lower-authority conflicts, date windows, scope, drafts, and "no evidence".

## 1. Upload order and metadata (upload oldest first)

| # | File | Title | Issuer | Doc type | Issue date | Effective date |
|---|------|-------|--------|----------|-----------|----------------|
| 1 | 01_leave_policy_2023.txt | Leave Policy 2023 | Nexora HR | policy | 2023-01-10 | 2023-02-01 |
| 2 | 05_remote_work_policy_2023.txt | Remote Work Policy 2023 | Nexora HR | policy | 2023-03-01 | 2023-04-01 |
| 3 | 07_travel_expense_policy_2024.txt | Travel and Expense Policy 2024 | Nexora Finance | policy | 2024-02-01 | 2024-03-01 |
| 4 | 02_leave_policy_amendment_2024.txt | Leave Policy Amendment 2024 | Nexora HR | policy (amendment) | 2024-04-01 | 2024-05-01 |
| 5 | 03_hr_faq_2024.txt | HR FAQ 2024 | HR Helpdesk | faq (or other) | 2024-06-15 | (blank) |
| 6 | 04_hr_email_annual_leave_2024.txt | HR Email: Annual Leave 2024 | Meera Rao, HR Manager | email (or other) | 2024-08-02 | (blank) |
| 7 | 09_information_security_policy_2024.txt | Information Security Policy 2024 | Nexora IT | policy | 2024-09-01 | 2024-10-01 |
| 8 | 06_remote_work_policy_2025.txt | Remote Work Policy 2025 | Nexora HR | policy | 2025-01-15 | 2025-03-01 |
| 9 | 08_travel_allowance_rates_fy2025_26.txt | Travel Allowance Rates FY 2025-26 | Nexora Finance | notice | 2025-06-01 | 2025-07-01 |
| 10 | 10_draft_information_security_policy_v2.txt | Draft Information Security Policy v2 | Nexora IT | policy | 2025-11-01 | (blank) |

If the Document Type dropdown has no faq / email option, pick "other", or ask Antigravity to add faq, email and amendment options.

After uploading #10, mark it as a draft so the status filter can be tested:

    UPDATE claims SET status='draft'
    WHERE doc_id IN (SELECT doc_id FROM documents WHERE title ILIKE 'Draft%');

## 2. Questions and what a correct Retriever returns

"As of" = the as-of date field on the Search page (blank = today).

### A. Supersession and date windows
| # | Question | As of | Expected |
|---|----------|-------|----------|
| 1 | How many days of annual leave does a full-time employee get? | blank | Returns 24 (Amendment) AND 20 (Leave Policy 2023) with a supersession link 24 -> 20. Also shows FAQ 22 and email 25 as lower-authority conflicts. |
| 2 | How many days of annual leave does a full-time employee get? | 2023-12-01 | 20 days is the claim in force. 24 not in force yet. |
| 3 | How many days of annual leave does a full-time employee get? | 2024-04-15 | Still 20 (the amendment was issued 1 Apr but only effective 1 May). Good edge case. |
| 4 | How many leave days can be carried forward? | blank | 8 (Amendment) and 5 (Policy 2023, FAQ). Link between 8 and 5. |
| 5 | How long is maternity leave? | blank | 26 weeks (Amendment, FAQ) and 12 weeks (Policy 2023, superseded). |
| 6 | How many days per week can I work from home? | blank | 3 days (2025 policy) and 2 days (2023 policy, superseded). |
| 7 | How many days per week can I work from home? | 2024-01-01 | 2 days in force; 3-day policy not in force yet. |
| 8 | What are the core working hours? | blank | 10:00-15:00 (2025) and 11:00-16:00 (2023, superseded). |
| 9 | Does WFH need manager approval? | blank | 2025: no individual approval within permitted days; 2023: approval needed. Both returned, linked. |

### B. Conflicts without explicit supersession
| # | Question | As of | Expected |
|---|----------|-------|----------|
| 10 | What is the daily meal allowance for domestic travel? | blank | Rs 1,800 (Notice 2025) and Rs 1,500 (Policy 2024) both returned, flagged as conflict/date-ordered. Note: policy tier outranks the notice, so the later Resolver step should NOT simply pick the newest. |
| 11 | Within how many days must expense claims be submitted? | blank | 45 days (Notice) and 30 days (Policy). |

### C. Scope
| # | Question | Scope | Expected |
|---|----------|-------|----------|
| 12 | Are contractors entitled to paid annual leave? | contractor | The "not entitled" claim from Leave Policy 2023 ranks first. |
| 13 | How many WFH days can I have? | probation | 1 day per week (2025 policy). |
| 14 | Can I fly business class? | (blank) | Director-grade-and-above, flights over 6 hours. Marked as scope-dependent (grade). |

### D. Status (draft)
| # | Question | As of | Expected |
|---|----------|-------|----------|
| 15 | What is the minimum password length? | blank | 12 characters (approved). Draft's 14 must NOT appear as in force. |
| 16 | How soon must a security incident be reported? | blank | 24 hours (approved). Draft's 12 hours excluded by default. |

### E. Keyword vs meaning
| # | Question | Expected |
|---|----------|----------|
| 17 | Rs 500 | Keyword hit: receipts mandatory above Rs 500. |
| 18 | HR/POL/2023/04 | Keyword hit: claims from Leave Policy 2023 and the Amendment that cites it. |
| 19 | How much time off do staff get each year? | Meaning match: annual leave claims, no word overlap needed. |
| 20 | Do I need receipts for small purchases? | Meaning match to the Rs 500 receipt rule. |

### F. Controls
| # | Question | Expected |
|---|----------|----------|
| 21 | How many days of sick leave do I get? | 10 days from Policy 2023 and FAQ. No conflict, so no conflict badge. |
| 22 | What is the company dress code? | No evidence exists. Should return nothing, or only very low-scored results. Must not invent a match. |

## 3. What to check on every result
- The exact quote and document title are shown for every claim.
- Superseded claims are linked, not silently dropped.
- Both sides of a conflict always appear together.
- Withdrawn/draft claims and claims outside the as-of date never appear as "in force".
