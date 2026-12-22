import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright";

const BASE_URL = "http://localhost:3000";
const SCREENSHOTS_DIR = path.resolve("screenshots");
fs.mkdirSync(SCREENSHOTS_DIR, { recursive: true });

const consoleErrors = [];
const pageErrors = [];

const browser = await chromium.launch({ headless: true });
const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
const page = await context.newPage();

page.on("console", (msg) => {
  if (msg.type() === "error") {
    consoleErrors.push(msg.text());
  }
});
page.on("pageerror", (err) => pageErrors.push(err.message));

let mockMode = "resolved";
const askRequests = [];

const ALL_PASS_CHECKS = [
  { check: "LEDGER_PULL", label: "1. Ledger Pull", status: "pass", errors: 0, warnings: 0, infos: 0 },
  { check: "NLI", label: "2. NLI Check", status: "pass", errors: 0, warnings: 0, infos: 0 },
  { check: "NUMERIC_DATE", label: "3. Numeric & Date", status: "pass", errors: 0, warnings: 0, infos: 0 },
  { check: "CITATION", label: "4. Citation Check", status: "pass", errors: 0, warnings: 0, infos: 0 },
  { check: "UNSUPPORTED", label: "5. Unsupported Flag", status: "pass", errors: 0, warnings: 0, infos: 0 },
];

function makeCandidate({
  claim_id,
  value,
  unit = null,
  subject,
  attribute,
  scope = null,
  authority_tier = 2,
  effective_from = "2024-05-01",
  effective_to = null,
  status = "approved",
  doc_id = "doc-1",
  doc_title = "Policy Doc",
  quote,
}) {
  return {
    claim_id,
    claim_text: quote,
    subject,
    attribute,
    value,
    unit,
    scope,
    authority_tier,
    effective_from,
    effective_to,
    status,
    review_state: "auto_accepted",
    doc_id,
    doc_title,
    doc_type: authority_tier === 2 ? "policy" : authority_tier === 4 ? "faq" : "email",
    doc_effective_date: effective_from,
    doc_issue_date: effective_from,
    quote,
  };
}

function makeEvidence(c) {
  return {
    claim_id: c.claim_id,
    text: c.claim_text,
    subject: c.subject,
    attribute: c.attribute,
    value: c.value,
    unit: c.unit,
    scope: c.scope,
    doc_title: c.doc_title,
    page: 1,
    quote: c.quote,
    start_char: 0,
    end_char: c.quote.length,
    authority_tier: c.authority_tier,
    status: c.status,
    effective_from: c.effective_from,
    effective_to: c.effective_to,
    effective_window: `${c.effective_from || "—"} -> open`,
  };
}

await page.route("**/health", async (route) => {
  await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ status: "ok" }) });
});

await page.route("**/llm/status", async (route) => {
  await route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      provider_chain: ["gemini", "openrouter"],
      allow_free_fallback: true,
      circuit_breaker_seconds: 60,
      max_attempts_per_model: 3,
      models: [
        { provider: "gemini", model: "gemini-3.5-flash-lite", eligible: true, verified: true, disabled: false, circuit_open: false, open_remaining_seconds: 0 },
      ],
    }),
  });
});

await page.route("**/ledger/scopes", async (route) => {
  await route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify([
      { scope: "full-time", count: 8 },
      { scope: "probation", count: 2 },
      { scope: "metro cities", count: 2 },
      { scope: "other cities", count: 1 },
    ]),
  });
});

await page.route("**/ask", async (route) => {
  const body = JSON.parse(route.request().postData() || "{}");
  askRequests.push(body);
  const nowIso = "2026-12-08T18:55:00Z";

  if (mockMode === "resolved") {
    const win24 = makeCandidate({
      claim_id: "c-24-id-aaaa",
      value: "24",
      unit: "days",
      subject: "full-time employee",
      attribute: "annual_leave",
      scope: "full-time",
      authority_tier: 2,
      effective_from: "2024-05-01",
      doc_id: "doc-amend-2024",
      doc_title: "Leave Policy Amendment 2024",
      quote: "Every full-time employee is entitled to 24 days of paid annual leave per calendar year.",
    });
    const faq22 = makeCandidate({
      claim_id: "c-22-id-bbbb",
      value: "22",
      unit: "days",
      subject: "full-time employee",
      attribute: "annual_leave",
      scope: "full-time",
      authority_tier: 4,
      effective_from: null,
      doc_id: "doc-faq-2024",
      doc_title: "HR FAQ 2024",
      quote: "Full-time employees get 22 days of paid annual leave.",
    });
    const email25 = makeCandidate({
      claim_id: "c-25-id-cccc",
      value: "25",
      unit: "days",
      subject: "full-time employee",
      attribute: "annual_leave",
      scope: "full-time",
      authority_tier: 5,
      effective_from: null,
      doc_id: "doc-email-2024",
      doc_title: "HR Email: Annual Leave 2024",
      quote: "Updated annual leave is 25 days this year.",
    });
    const explanation =
      "Leave Policy Amendment 2024 supersedes Leave Policy 2023 (explicit link). policy/amendment (tier 2) (Leave Policy Amendment 2024) outranks FAQ (tier 4) HR FAQ 2024, email (tier 5) HR Email: Annual Leave 2024.";

    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        run_id: "run-resolved-1",
        question: body.question,
        as_of: "2026-12-08",
        asker_scope: body.asker_scope || null,
        status: "CLEAN",
        per_claim_status: { a1: "VERIFIED" },
        conflict_set: [],
        borderline_cases: [],
        unresolved_findings: [],
        removed_claims: [],
        query_plan_keys: [["full-time employee", "annual_leave"]],
        stats: { nli_pairs: 2, borderline_pairs: 0, llm_calls: 0, llm_calls_by_purpose: {}, cache_hits: 0, duration_ms: { total: 40 } },
        llm_info: { primary_provider: "gemini", used_provider: "gemini", used_model: "gemini-3.5-flash-lite", fallback_used: false, attempts: [], is_free_model: false },
        rounds: [
          {
            round: 1,
            draft: {
              question: body.question,
              as_of: "2026-12-08",
              asker_scope: body.asker_scope || null,
              round: 1,
              status: "DRAFT",
              claims: [
                {
                  answer_claim_id: "a1",
                  statement: "Full-time employees receive 24 days of paid annual leave.",
                  ledger_key: ["full-time employee", "annual_leave"],
                  value: "24",
                  unit: "days",
                  kind: "fact",
                  source_ids: [win24.claim_id],
                },
              ],
              abstain_reason: null,
              dropped: [],
              evidence: { [win24.claim_id]: makeEvidence(win24) },
              model: "gemini-3.5-flash-lite",
              provider: "gemini",
              created_at: nowIso,
            },
            report: {
              round: 1,
              passed: true,
              findings: [],
              per_claim_status: { a1: "VERIFIED" },
              checks: ALL_PASS_CHECKS,
              conflict_set: [],
              unsupported_claims: [],
              borderline_cases: [],
              stats: { nli_pairs: 2, borderline_pairs: 0, llm_calls: 0, llm_calls_by_purpose: {}, cache_hits: 0, duration_ms: { total: 40 } },
            },
          },
        ],
        final_draft: {
          question: body.question,
          as_of: "2026-12-08",
          asker_scope: body.asker_scope || null,
          round: 1,
          status: "DRAFT",
          claims: [
            {
              answer_claim_id: "a1",
              statement: "Full-time employees receive 24 days of paid annual leave.",
              ledger_key: ["full-time employee", "annual_leave"],
              value: "24",
              unit: "days",
              kind: "fact",
              source_ids: [win24.claim_id],
            },
          ],
          abstain_reason: null,
          dropped: [],
          evidence: { [win24.claim_id]: makeEvidence(win24) },
          model: "gemini-3.5-flash-lite",
          provider: "gemini",
          created_at: nowIso,
        },
        resolution: {
          run_id: "res-1",
          question: body.question,
          as_of: "2026-12-08",
          asker_scope: body.asker_scope || null,
          overall_status: "RESOLVED",
          checked_answer_status: "CLEAN",
          critic_unresolved_findings: [],
          unresolved_keys: [],
          timings: { STATUS: 0.1, DATE: 0.1, SCOPE: 0.1, SUPERSESSION: 0.2, AUTHORITY: 0.2, RECENCY: 0.1, total_ms: 4.5 },
          created_at: nowIso,
          final_claims: [
            {
              ledger_key: ["full-time employee", "annual_leave"],
              statement: win24.claim_text,
              value: "24",
              unit: "days",
              source_claim_id: win24.claim_id,
              doc_id: win24.doc_id,
              doc_title: win24.doc_title,
              authority_tier: 2,
              scope: "full-time",
              explanation,
            },
          ],
          resolutions: [
            {
              ledger_key: ["full-time employee", "annual_leave"],
              outcome: "RESOLVED",
              winner: win24,
              corroborating: [],
              remaining_candidates: [win24],
              scope_options: [],
              eliminated: [
                {
                  claim_id: "c-20-id-dddd",
                  value: "20",
                  unit: "days",
                  doc_title: "Leave Policy 2023",
                  authority_tier: 2,
                  reason_code: "SUPERSEDED",
                  rule: "SUPERSESSION",
                  message: "Leave Policy Amendment 2024 supersedes Leave Policy 2023 (explicit link).",
                  beaten_by: win24.claim_id,
                  beaten_by_doc_title: "Leave Policy Amendment 2024",
                },
                {
                  claim_id: faq22.claim_id,
                  value: "22",
                  unit: "days",
                  doc_title: faq22.doc_title,
                  authority_tier: 4,
                  reason_code: "LOWER_AUTHORITY",
                  rule: "AUTHORITY",
                  message: "policy/amendment (tier 2) (Leave Policy Amendment 2024) outranks FAQ (tier 4) (HR FAQ 2024).",
                  beaten_by: win24.claim_id,
                  beaten_by_doc_title: "Leave Policy Amendment 2024",
                },
                {
                  claim_id: email25.claim_id,
                  value: "25",
                  unit: "days",
                  doc_title: email25.doc_title,
                  authority_tier: 5,
                  reason_code: "LOWER_AUTHORITY",
                  rule: "AUTHORITY",
                  message: "policy/amendment (tier 2) (Leave Policy Amendment 2024) outranks email (tier 5) (HR Email: Annual Leave 2024).",
                  beaten_by: win24.claim_id,
                  beaten_by_doc_title: "Leave Policy Amendment 2024",
                },
              ],
              disagreeing_lower_tier: [
                {
                  candidate: faq22,
                  reason: "Disagrees with the official source (FAQ: HR FAQ 2024 states 22 days)",
                },
                {
                  candidate: email25,
                  reason: "Disagrees with the official source (email: HR Email: Annual Leave 2024 states 25 days)",
                },
              ],
              rule_trail: [
                { rule: "STATUS", candidates_before: 4, candidates_after: 4, eliminated_count: 0, note: "All candidates are approved and accepted." },
                { rule: "DATE", candidates_before: 4, candidates_after: 4, eliminated_count: 0, note: "All 4 candidate(s) are in force on 2026-12-08." },
                { rule: "SCOPE", candidates_before: 4, candidates_after: 4, eliminated_count: 0, note: "All candidates share scope 'full-time'." },
                { rule: "SUPERSESSION", candidates_before: 4, candidates_after: 3, eliminated_count: 1, note: "Leave Policy Amendment 2024 supersedes Leave Policy 2023 (explicit link)." },
                { rule: "AUTHORITY", candidates_before: 3, candidates_after: 1, eliminated_count: 2, note: "Kept 1 candidate(s) at best policy/amendment (tier 2); eliminated 2 lower-tier claim(s)." },
                { rule: "RECENCY", candidates_before: 1, candidates_after: 1, eliminated_count: 0, note: "Single or zero candidate remaining." },
              ],
              explanation,
              needs_review_reason: null,
            },
          ],
        },
        created_at: nowIso,
      }),
    });
    return;
  }

  if (mockMode === "needs_review") {
    const tieA = makeCandidate({
      claim_id: "tie-a",
      value: "5",
      unit: "days",
      subject: "reimbursement approval",
      attribute: "sla_days",
      authority_tier: 2,
      effective_from: "2024-06-01",
      doc_title: "Ops Handbook A",
      quote: "Reimbursement approvals must complete within 5 days.",
    });
    const tieB = makeCandidate({
      claim_id: "tie-b",
      value: "10",
      unit: "days",
      subject: "reimbursement approval",
      attribute: "sla_days",
      authority_tier: 2,
      effective_from: "2024-06-01",
      doc_title: "Ops Handbook B",
      quote: "Reimbursement approvals take up to 10 days.",
    });
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        run_id: "run-tie",
        question: body.question,
        as_of: "2026-12-08",
        asker_scope: null,
        status: "WARNINGS",
        per_claim_status: {},
        conflict_set: [],
        borderline_cases: [],
        unresolved_findings: [],
        removed_claims: [],
        query_plan_keys: [["reimbursement approval", "sla_days"]],
        stats: { nli_pairs: 1, borderline_pairs: 0, llm_calls: 0, llm_calls_by_purpose: {}, cache_hits: 0, duration_ms: { total: 20 } },
        rounds: [],
        final_draft: {
          question: body.question,
          as_of: "2026-12-08",
          asker_scope: null,
          round: 1,
          status: "DRAFT",
          claims: [],
          abstain_reason: null,
          dropped: [],
          evidence: {},
          model: "gemini-3.5-flash-lite",
          provider: "gemini",
          created_at: nowIso,
        },
        resolution: {
          run_id: "res-tie",
          question: body.question,
          as_of: "2026-12-08",
          asker_scope: null,
          overall_status: "NEEDS_REVIEW",
          checked_answer_status: "WARNINGS",
          critic_unresolved_findings: [],
          unresolved_keys: [["reimbursement approval", "sla_days"]],
          timings: { total_ms: 2.3 },
          created_at: nowIso,
          final_claims: [],
          resolutions: [
            {
              ledger_key: ["reimbursement approval", "sla_days"],
              outcome: "NEEDS_REVIEW",
              winner: null,
              corroborating: [],
              remaining_candidates: [tieA, tieB],
              scope_options: [],
              eliminated: [],
              disagreeing_lower_tier: [],
              rule_trail: [
                { rule: "RECENCY", candidates_before: 2, candidates_after: 2, eliminated_count: 0, note: "Latest date 2024-06-01 is shared by competing claims with different values; refusing to guess." },
              ],
              explanation: "Cannot resolve (reimbursement approval, sla_days) deterministically; competing same-authority claims remain: Ops Handbook A (policy/amendment (tier 2): 5 days); Ops Handbook B (policy/amendment (tier 2): 10 days).",
              needs_review_reason: "SAME_TIER_SAME_DATE_CONFLICT",
            },
          ],
        },
        created_at: nowIso,
      }),
    });
    return;
  }

  if (mockMode === "scope_flow") {
    const hMetro = makeCandidate({
      claim_id: "hotel-metro",
      value: "6000",
      unit: "Rs",
      subject: "hotel limit",
      attribute: "hotel",
      scope: "metro cities",
      authority_tier: 2,
      effective_from: "2024-03-01",
      doc_title: "Travel and Expense Policy 2024",
      quote: "Hotel lodging limit in metro cities is Rs 6,000 per night.",
    });
    const hOther = makeCandidate({
      claim_id: "hotel-other",
      value: "4000",
      unit: "Rs",
      subject: "hotel limit",
      attribute: "hotel",
      scope: "other cities",
      authority_tier: 2,
      effective_from: "2024-03-01",
      doc_title: "Travel and Expense Policy 2024",
      quote: "Hotel lodging limit in other cities is Rs 4,000 per night.",
    });

    if (body.asker_scope === "metro cities") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          run_id: "run-hotel-metro",
          question: body.question,
          as_of: "2026-12-08",
          asker_scope: "metro cities",
          status: "CLEAN",
          per_claim_status: {},
          conflict_set: [],
          borderline_cases: [],
          unresolved_findings: [],
          removed_claims: [],
          query_plan_keys: [["hotel limit", "hotel"]],
          stats: { nli_pairs: 1, borderline_pairs: 0, llm_calls: 0, llm_calls_by_purpose: {}, cache_hits: 0, duration_ms: { total: 15 } },
          rounds: [],
          final_draft: {
            question: body.question,
            as_of: "2026-12-08",
            asker_scope: "metro cities",
            round: 1,
            status: "DRAFT",
            claims: [],
            abstain_reason: null,
            dropped: [],
            evidence: {},
            model: "gemini-3.5-flash-lite",
            provider: "gemini",
            created_at: nowIso,
          },
          resolution: {
            run_id: "res-hotel-metro",
            question: body.question,
            as_of: "2026-12-08",
            asker_scope: "metro cities",
            overall_status: "RESOLVED",
            checked_answer_status: "CLEAN",
            critic_unresolved_findings: [],
            unresolved_keys: [],
            timings: { total_ms: 1.9 },
            created_at: nowIso,
            final_claims: [
              {
                ledger_key: ["hotel limit", "hotel"],
                statement: hMetro.claim_text,
                value: "6000",
                unit: "Rs",
                source_claim_id: hMetro.claim_id,
                doc_id: hMetro.doc_id,
                doc_title: hMetro.doc_title,
                authority_tier: 2,
                scope: "metro cities",
                explanation: "Resolved to policy/amendment (tier 2) Travel and Expense Policy 2024, effective 2024-03-01.",
              },
            ],
            resolutions: [
              {
                ledger_key: ["hotel limit", "hotel"],
                outcome: "RESOLVED",
                winner: hMetro,
                corroborating: [],
                remaining_candidates: [hMetro],
                scope_options: [],
                eliminated: [
                  {
                    claim_id: hOther.claim_id,
                    value: "4000",
                    unit: "Rs",
                    doc_title: hOther.doc_title,
                    authority_tier: 2,
                    reason_code: "SCOPE_MISMATCH",
                    rule: "SCOPE",
                    message: "Claim applies to scope 'other cities', which does not match asker scope 'metro cities'.",
                    beaten_by: null,
                    beaten_by_doc_title: null,
                  },
                ],
                disagreeing_lower_tier: [],
                rule_trail: [
                  { rule: "SCOPE", candidates_before: 2, candidates_after: 1, eliminated_count: 1, note: "Removed 1 claim(s) outside scope 'metro cities'." },
                ],
                explanation: "Resolved to policy/amendment (tier 2) Travel and Expense Policy 2024, effective 2024-03-01.",
                needs_review_reason: null,
              },
            ],
          },
          created_at: nowIso,
        }),
      });
      return;
    }

    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        run_id: "run-hotel-unscoped",
        question: body.question,
        as_of: "2026-12-08",
        asker_scope: null,
        status: "CLEAN",
        per_claim_status: {},
        conflict_set: [],
        borderline_cases: [],
        unresolved_findings: [],
        removed_claims: [],
        query_plan_keys: [["hotel limit", "hotel"]],
        stats: { nli_pairs: 1, borderline_pairs: 0, llm_calls: 0, llm_calls_by_purpose: {}, cache_hits: 0, duration_ms: { total: 15 } },
        rounds: [],
        final_draft: {
          question: body.question,
          as_of: "2026-12-08",
          asker_scope: null,
          round: 1,
          status: "DRAFT",
          claims: [],
          abstain_reason: null,
          dropped: [],
          evidence: {},
          model: "gemini-3.5-flash-lite",
          provider: "gemini",
          created_at: nowIso,
        },
        resolution: {
          run_id: "res-hotel-unscoped",
          question: body.question,
          as_of: "2026-12-08",
          asker_scope: null,
          overall_status: "NEEDS_REVIEW",
          checked_answer_status: "CLEAN",
          critic_unresolved_findings: [],
          unresolved_keys: [["hotel limit", "hotel"]],
          timings: { total_ms: 2.1 },
          created_at: nowIso,
          final_claims: [],
          resolutions: [
            {
              ledger_key: ["hotel limit", "hotel"],
              outcome: "SCOPE_UNRESOLVED",
              winner: null,
              corroborating: [],
              remaining_candidates: [hMetro, hOther],
              scope_options: ["metro cities", "other cities"],
              eliminated: [],
              disagreeing_lower_tier: [],
              rule_trail: [
                { rule: "SCOPE", candidates_before: 2, candidates_after: 2, eliminated_count: 0, note: "Ambiguous without asker_scope: multiple applicable scopes." },
              ],
              explanation: "Asker scope not specified for (hotel limit, hotel); claims apply to different scopes: metro cities (6000 Rs); other cities (4000 Rs).",
              needs_review_reason: null,
            },
          ],
        },
        created_at: nowIso,
      }),
    });
    return;
  }

  // NO_EVIDENCE
  await route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      run_id: "run-noev",
      question: body.question,
      as_of: "2026-12-08",
      asker_scope: null,
      status: "NO_EVIDENCE",
      per_claim_status: {},
      conflict_set: [],
      borderline_cases: [],
      unresolved_findings: [],
      removed_claims: [],
      query_plan_keys: [],
      stats: { nli_pairs: 0, borderline_pairs: 0, llm_calls: 0, llm_calls_by_purpose: {}, cache_hits: 0, duration_ms: { total: 5 } },
      rounds: [],
      final_draft: {
        question: body.question,
        as_of: "2026-12-08",
        asker_scope: null,
        round: 1,
        status: "NO_EVIDENCE",
        claims: [],
        abstain_reason: "No relevant evidence in ledger.",
        dropped: [],
        evidence: {},
        model: "gemini-3.5-flash-lite",
        provider: "gemini",
        created_at: nowIso,
      },
      resolution: {
        run_id: "res-noev",
        question: body.question,
        as_of: "2026-12-08",
        asker_scope: null,
        overall_status: "NO_EVIDENCE",
        checked_answer_status: "NO_EVIDENCE",
        critic_unresolved_findings: [],
        unresolved_keys: [],
        timings: { total_ms: 0.4 },
        created_at: nowIso,
        final_claims: [],
        resolutions: [],
      },
      created_at: nowIso,
    }),
  });
});

function assertCondition(cond, msg) {
  if (!cond) {
    throw new Error(`E2E Assertion Failed: ${msg}`);
  }
}

try {
  await page.goto(`${BASE_URL}/search`, { waitUntil: "networkidle" });

  // 1. RESOLVED flow
  mockMode = "resolved";
  await page.fill("#search-question", "annual leave days");
  await page.click('button:has-text("Ask")');
  await page.waitForSelector('[data-testid="resolution-panel"]', { timeout: 10000 });

const bodyText1 = await page.textContent("body");
assertCondition(
  !bodyText1.includes("Not yet resolved by the Resolver"),
  "Old draft-only banner text must be completely gone"
);
for (const forbidden of ["gemini", "openrouter", "anthropic", "nemotron", "answered by:", "free backup model", "provider chain:"]) {
  assertCondition(
    !bodyText1.toLowerCase().includes(forbidden),
    `Ask UI must not expose model/provider text (${forbidden})`
  );
}
assertCondition(
  (await page.locator('[data-testid="llm-status-indicator"]').count()) === 0,
  "Header LLM status pill must not render"
);
assertCondition(
  (await page.locator('[data-testid="answered-by-indicator"]').count()) === 0,
  "Answered-by indicator must not render"
);
const headerTextOnly = await page.locator("header.app-header").innerText();
assertCondition(headerTextOnly.includes("Backend connected"), "Backend connected pill must remain in header");
await page.locator("header.app-header").screenshot({ path: path.join(SCREENSHOTS_DIR, "ui_header_no_llm.png") });
const finalCardsCount = await page.locator('[data-testid="final-answer-card"]').count();
assertCondition(finalCardsCount === 1, `Expected 1 final answer card, got ${finalCardsCount}`);
const banner1 = await page.textContent('[data-testid="resolution-status-banner"]');
assertCondition(banner1.includes("Resolved by Authority Calculus"), `Unexpected banner: ${banner1}`);
const disText = await page.textContent('[data-testid="disagreeing-lower-tier"]');
assertCondition(disText.includes("HR FAQ 2024") && disText.includes("HR Email: Annual Leave 2024"), "Expected FAQ & Email in disagreeing section");
await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "resolver_01_resolved.png"), fullPage: true });
await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "ui_ask_no_llm.png"), fullPage: true });

// Expand How it was decided trail
await page.click('[data-testid="how-it-was-decided"] summary');
await page.waitForSelector('[data-testid="rule-step-AUTHORITY"]');
const trailText = await page.textContent('[data-testid="how-it-was-decided"]');
assertCondition(trailText.includes("SUPERSESSION") && trailText.includes("Leave Policy 2023"), "Rule trail must show SUPERSESSION & eliminated 2023 claim");
await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "resolver_02_rule_trail_expanded.png"), fullPage: true });

// 2. NEEDS_REVIEW tie flow
mockMode = "needs_review";
await page.fill("#search-question", "reimbursement sla");
await page.click('button:has-text("Ask")');
await page.waitForSelector('[data-testid="needs-review-card"]');
const banner2 = await page.textContent('[data-testid="resolution-status-banner"]');
assertCondition(banner2.includes("Needs Human Review"), `Expected Needs Human Review banner, got ${banner2}`);
const compareCards = await page.locator('[data-testid="candidates-side-by-side"] .candidate-compare-card').count();
assertCondition(compareCards === 2, `Expected 2 side-by-side candidate cards, got ${compareCards}`);
await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "resolver_03_needs_review.png"), fullPage: true });

// 3. SCOPE_UNRESOLVED -> click "Resolve as metro cities" -> RESOLVED
mockMode = "scope_flow";
await page.fill("#search-question", "hotel limit");
await page.click('button:has-text("Ask")');
await page.waitForSelector('[data-testid="scope-unresolved-card"]');
await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "resolver_04_scope_unresolved.png"), fullPage: true });

await page.click('[data-testid="resolve-as-scope-btn"]:has-text("Resolve as metro cities")');
await page.waitForSelector('[data-testid="final-answer-card"]');
const banner3 = await page.textContent('[data-testid="resolution-status-banner"]');
assertCondition(banner3.includes("Resolved by Authority Calculus"), `Expected RESOLVED after clicking scope button, got ${banner3}`);
const finalCardMetro = await page.textContent('[data-testid="final-answer-card"]');
assertCondition(finalCardMetro.includes("6000 Rs"), `Expected 6000 Rs after clicking metro cities, got ${finalCardMetro}`);
const selectedScope = await page.$eval("#search-scope", (el) => el.value);
assertCondition(selectedScope === "metro cities", `Expected #search-scope to update to metro cities, got ${selectedScope}`);
await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "resolver_05_scope_resolved_after_click.png"), fullPage: true });

// 4. NO_EVIDENCE flow
mockMode = "no_evidence";
await page.fill("#search-question", "What is the company dress code?");
await page.selectOption("#search-scope", "");
await page.click('button:has-text("Ask")');
await page.waitForSelector('[data-testid="resolution-no-evidence"]');
const banner4 = await page.textContent('[data-testid="resolution-status-banner"]');
assertCondition(banner4.includes("No Evidence in Ledger"), `Expected No Evidence banner, got ${banner4}`);
await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "resolver_06_no_evidence.png"), fullPage: true });

await browser.close();

assertCondition(consoleErrors.length === 0, `Console errors: ${consoleErrors.join("; ")}`);
assertCondition(pageErrors.length === 0, `Page errors: ${pageErrors.join("; ")}`);

console.log(
  JSON.stringify({
    ok: true,
    askRequestsCount: askRequests.length,
    lastAskScopeAfterClick: askRequests[3]?.asker_scope,
    screenshots: fs.readdirSync(SCREENSHOTS_DIR).filter((f) => f.startsWith("resolver_")),
  })
);
} catch (err) {
  const snippet = await page.innerText("body").catch(() => "");
  console.error("E2E FAILURE DIAGNOSTIC:", JSON.stringify({ consoleErrors, pageErrors, askRequests, snippet: snippet.slice(0, 800) }, null, 2));
  await browser.close().catch(() => {});
  throw err;
}
