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

let expectingSimulated503 = false;

page.on("console", (msg) => {
  if (msg.type() === "error") {
    const txt = msg.text();
    if (expectingSimulated503 && txt.includes("503")) {
      return;
    }
    consoleErrors.push(txt);
  }
});
page.on("pageerror", (err) => pageErrors.push(err.message));

let mode = "clean";

const EVIDENCE_24 = {
  claim_id: "cid-24",
  text: "Every full-time employee is entitled to 24 days of paid annual leave per calendar year.",
  subject: "full-time employee",
  attribute: "annual_leave",
  value: "24",
  unit: "days",
  scope: "full-time",
  doc_title: "Leave Policy Amendment 2024",
  page: 1,
  quote: "Every full-time employee is entitled to 24 days of paid annual leave per calendar year.",
  start_char: 100,
  end_char: 186,
  authority_tier: 2,
  status: "approved",
  effective_from: "2024-05-01",
  effective_to: null,
  effective_window: "2024-05-01 -> open",
};

const EVIDENCE_20 = {
  claim_id: "cid-20",
  text: "Every full-time employee is entitled to 20 days of paid annual leave per calendar year.",
  subject: "full-time employee",
  attribute: "annual_leave_entitlement",
  value: "20",
  unit: "days",
  scope: "full-time",
  doc_title: "Leave Policy 2023",
  page: 1,
  quote: "Every full-time employee is entitled to 20 days of paid annual leave per calendar year.",
  start_char: 120,
  end_char: 206,
  authority_tier: 2,
  status: "approved",
  effective_from: "2023-02-01",
  effective_to: null,
  effective_window: "2023-02-01 -> open",
};

const ALL_PASS_CHECKS = [
  { check: "LEDGER_PULL", label: "1. Ledger Pull", status: "pass", errors: 0, warnings: 0, infos: 0 },
  { check: "NLI", label: "2. NLI Check", status: "pass", errors: 0, warnings: 0, infos: 0 },
  { check: "NUMERIC_DATE", label: "3. Numeric & Date", status: "pass", errors: 0, warnings: 0, infos: 0 },
  { check: "CITATION", label: "4. Citation Check", status: "pass", errors: 0, warnings: 0, infos: 0 },
  { check: "UNSUPPORTED", label: "5. Unsupported Flag", status: "pass", errors: 0, warnings: 0, infos: 0 },
];

await page.route("**/llm/status", async (route) => {
  const isBackupOrBusy = mode === "backup" || mode === "busy_then_backup";
  await route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      provider_chain: ["gemini", "openrouter"],
      allow_free_fallback: true,
      circuit_breaker_seconds: 60,
      max_attempts_per_model: 3,
      openrouter_catalog_verified: true,
      openrouter_catalog_error: null,
      openrouter_suggested_replacements: [],
      models: [
        {
          provider: "gemini",
          model: "gemini-3.5-flash-lite",
          is_primary: true,
          key_configured: true,
          is_free_model: false,
          eligible: !isBackupOrBusy,
          skip_reason: null,
          circuit_open: isBackupOrBusy,
          open_remaining_seconds: isBackupOrBusy ? 52.0 : 0,
          last_error: isBackupOrBusy ? "HTTP 503 (APIError)" : null,
          last_success_at: null,
          catalog_available: null,
          catalog_is_free: null,
        },
        {
          provider: "openrouter",
          model: "nvidia/nemotron-3-ultra-550b-a55b:free",
          is_primary: false,
          key_configured: true,
          is_free_model: true,
          eligible: true,
          skip_reason: null,
          circuit_open: false,
          open_remaining_seconds: 0,
          last_error: null,
          last_success_at: null,
          catalog_available: true,
          catalog_is_free: true,
        },
      ],
    }),
  });
});

let askCallCount = 0;

await page.route("**/ask", async (route) => {
  askCallCount += 1;
  if (mode === "busy_then_backup") {
    mode = "backup";
    await route.fulfill({
      status: 503,
      contentType: "application/json",
      body: JSON.stringify({
        detail: "The AI provider is busy. Please try again in a minute.",
      }),
    });
    return;
  }

  if (mode === "backup") {
    const backupInfo = {
      provider: "openrouter",
      model: "nvidia/nemotron-3-ultra-550b-a55b:free",
      fallback_used: true,
      attempts: 4,
      latency_ms: 1420,
      primary_provider: "gemini",
      primary_model: "gemini-3.5-flash-lite",
    };
    const backupDraft = {
      question: "How many days of annual leave do full-time employees get?",
      as_of: "2026-12-08",
      asker_scope: "full-time",
      round: 1,
      status: "DRAFT",
      abstain_reason: null,
      model: backupInfo.model,
      provider: backupInfo.provider,
      llm_info: backupInfo,
      created_at: "2026-12-08T12:00:00Z",
      claims: [
        {
          answer_claim_id: "a1",
          statement: "Leave Policy Amendment 2024 entitles full-time employees to 24 days of paid annual leave per calendar year.",
          ledger_key: ["full-time employee", "annual_leave"],
          value: "24",
          unit: "days",
          kind: "fact",
          source_ids: ["cid-24"],
        },
      ],
      dropped: [],
      evidence: { "cid-24": EVIDENCE_24 },
    };
    const backupReport = {
      round: 1,
      passed: true,
      findings: [],
      per_claim_status: { a1: "verified" },
      checks: ALL_PASS_CHECKS,
      conflict_set: [],
      unsupported_claims: [],
      borderline_cases: [],
      stats: { nli_pairs: 1, borderline_pairs: 0, llm_calls: 1, llm_calls_by_purpose: { counter_query: 1 }, cache_hits: 0, duration_ms: { CITATION: 3.1, NLI: 21.5 } },
    };
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        run_id: "run-backup-1",
        question: backupDraft.question,
        as_of: backupDraft.as_of,
        asker_scope: backupDraft.asker_scope,
        final_draft: backupDraft,
        rounds: [{ round: 1, draft: backupDraft, report: backupReport }],
        unresolved_findings: [],
        removed_claims: [],
        status: "CLEAN",
        per_claim_status: { a1: "verified" },
        conflict_set: [],
        borderline_cases: [],
        stats: backupReport.stats,
        llm_info: backupInfo,
        created_at: "2026-12-08T12:00:00Z",
      }),
    });
    return;
  }

  if (mode === "clean") {
    const cleanInfo = {
      provider: "gemini",
      model: "gemini-3.5-flash-lite",
      fallback_used: false,
      attempts: 1,
      latency_ms: 420,
      primary_provider: "gemini",
      primary_model: "gemini-3.5-flash-lite",
    };
    const cleanDraft = {
      question: "How many days of annual leave do full-time employees get?",
      as_of: "2026-12-08",
      asker_scope: "full-time",
      round: 1,
      status: "DRAFT",
      abstain_reason: null,
      model: "gemini-3.5-flash-lite",
      provider: "gemini",
      llm_info: cleanInfo,
      created_at: "2026-12-08T12:00:00Z",
      claims: [
        {
          answer_claim_id: "a1",
          statement: "Leave Policy Amendment 2024 entitles full-time employees to 24 days of paid annual leave per calendar year.",
          ledger_key: ["full-time employee", "annual_leave"],
          value: "24",
          unit: "days",
          kind: "conflict_note",
          source_ids: ["cid-24"],
        },
        {
          answer_claim_id: "a2",
          statement: "Leave Policy 2023 entitles full-time employees to 20 days of paid annual leave per calendar year.",
          ledger_key: ["full-time employee", "annual_leave_entitlement"],
          value: "20",
          unit: "days",
          kind: "conflict_note",
          source_ids: ["cid-20"],
        },
      ],
      dropped: [],
      evidence: { "cid-24": EVIDENCE_24, "cid-20": EVIDENCE_20 },
    };
    const cleanReport = {
      round: 1,
      passed: true,
      findings: [],
      per_claim_status: { a1: "verified", a2: "verified" },
      checks: ALL_PASS_CHECKS,
      conflict_set: [],
      unsupported_claims: [],
      borderline_cases: [],
      stats: { nli_pairs: 2, borderline_pairs: 0, llm_calls: 0, llm_calls_by_purpose: {}, cache_hits: 0, duration_ms: { CITATION: 3.1, NLI: 21.5 } },
    };
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        run_id: "run-clean-1",
        question: cleanDraft.question,
        as_of: cleanDraft.as_of,
        asker_scope: cleanDraft.asker_scope,
        final_draft: cleanDraft,
        rounds: [{ round: 1, draft: cleanDraft, report: cleanReport }],
        unresolved_findings: [],
        removed_claims: [],
        status: "CLEAN",
        per_claim_status: { a1: "verified", a2: "verified" },
        conflict_set: [],
        borderline_cases: [],
        stats: cleanReport.stats,
        llm_info: cleanInfo,
        created_at: "2026-12-08T12:00:00Z",
      }),
    });
    return;
  }

  if (mode === "unresolved") {
    const r1Draft = {
      question: "How many days of annual leave?",
      as_of: "2026-12-08",
      asker_scope: null,
      round: 1,
      status: "DRAFT",
      abstain_reason: null,
      model: "gemini-3.5-flash-lite",
      provider: "gemini",
      created_at: "2026-12-08T12:01:00Z",
      claims: [
        {
          answer_claim_id: "a1",
          statement: "Leave Policy Amendment 2024 specifies 24 days of annual leave.",
          ledger_key: ["full-time employee", "annual_leave"],
          value: "24",
          unit: "days",
          kind: "fact",
          source_ids: ["cid-24"],
        },
        {
          answer_claim_id: "a2",
          statement: "Employees get 30 days of annual leave.",
          ledger_key: ["full-time employee", "annual_leave"],
          value: "30",
          unit: "days",
          kind: "fact",
          source_ids: ["cid-24"],
        },
      ],
      dropped: [],
      evidence: { "cid-24": EVIDENCE_24 },
    };
    const r1Report = {
      round: 1,
      passed: false,
      findings: [
        {
          check: "NUMERIC_DATE",
          finding_type: "NUMERIC_MISMATCH",
          severity: "ERROR",
          source: "code",
          answer_claim_id: "a2",
          ledger_claim_id: null,
          message: "Number(s) ['30'] not found in cited claim value or quote.",
          detail: { missing_numbers: ["30"], source_numbers: ["24"] },
        },
        {
          check: "LEDGER_PULL",
          finding_type: "MISSED_CONFLICT",
          severity: "ERROR",
          source: "code",
          answer_claim_id: null,
          ledger_claim_id: "cid-20",
          message: "Draft missed active ledger claim value='20' in 'Leave Policy 2023'.",
          detail: { claim_id: "cid-20", value: "20", doc_title: "Leave Policy 2023", authority_tier: 2 },
        },
      ],
      per_claim_status: { a1: "verified", a2: "failed" },
      checks: [
        { check: "LEDGER_PULL", label: "1. Ledger Pull", status: "fail", errors: 1, warnings: 0, infos: 0 },
        { check: "NLI", label: "2. NLI Check", status: "pass", errors: 0, warnings: 0, infos: 0 },
        { check: "NUMERIC_DATE", label: "3. Numeric & Date", status: "fail", errors: 1, warnings: 0, infos: 0 },
        { check: "CITATION", label: "4. Citation Check", status: "pass", errors: 0, warnings: 0, infos: 0 },
        { check: "UNSUPPORTED", label: "5. Unsupported Flag", status: "pass", errors: 0, warnings: 0, infos: 0 },
      ],
      conflict_set: [
        {
          claim_id: "cid-20",
          doc_id: "doc-2023",
          doc_title: "Leave Policy 2023",
          subject: "full-time employee",
          attribute: "annual_leave_entitlement",
          value: "20",
          unit: "days",
          scope: "full-time",
          status: "approved",
          authority_tier: 2,
          effective_from: "2023-02-01",
          effective_to: null,
          doc_issue_date: "2023-01-10",
          quote: EVIDENCE_20.quote,
          found_by: "ledger_pull",
          supersession_links: [],
          classification: "ERROR_CONFLICT",
          reason: "active conflicting value '20' not cited by draft",
        },
      ],
      unsupported_claims: [],
      borderline_cases: [],
      stats: { nli_pairs: 2, borderline_pairs: 0, llm_calls: 1, llm_calls_by_purpose: { counter_query: 1 }, cache_hits: 0, duration_ms: {} },
    };
    const r2Draft = {
      ...r1Draft,
      round: 2,
      claims: [
        {
          answer_claim_id: "a1",
          statement: "Leave Policy Amendment 2024 grants full-time employees generous annual leave benefits.",
          ledger_key: ["full-time employee", "annual_leave"],
          value: "24",
          unit: "days",
          kind: "fact",
          source_ids: ["cid-24"],
        },
      ],
    };
    const r2Findings = [
      {
        check: "NLI",
        finding_type: "NLI_BORDERLINE",
        severity: "WARNING",
        source: "llm_judge",
        answer_claim_id: "a1",
        ledger_claim_id: "cid-24",
        message: "NLI borderline: insufficient entailment evidence; claim unresolved.",
        detail: { entailment_score: 0.42, contradiction_score: 0.08, quote_verified: false },
      },
      r1Report.findings[1],
      {
        check: "LEDGER_PULL",
        finding_type: "OTHER",
        severity: "INFO",
        source: "code",
        answer_claim_id: null,
        ledger_claim_id: "cid-draft-28",
        message: "Uncited ledger claim '28' noted as INFO: claim status is 'draft'.",
        detail: { claim_id: "cid-draft-28", status: "draft" },
      },
    ];
    const r2Report = {
      round: 2,
      passed: false,
      findings: r2Findings,
      per_claim_status: { a1: "unresolved" },
      checks: [
        { check: "LEDGER_PULL", label: "1. Ledger Pull", status: "fail", errors: 1, warnings: 0, infos: 1 },
        { check: "NLI", label: "2. NLI Check", status: "warning", errors: 0, warnings: 1, infos: 0 },
        { check: "NUMERIC_DATE", label: "3. Numeric & Date", status: "pass", errors: 0, warnings: 0, infos: 0 },
        { check: "CITATION", label: "4. Citation Check", status: "pass", errors: 0, warnings: 0, infos: 0 },
        { check: "UNSUPPORTED", label: "5. Unsupported Flag", status: "pass", errors: 0, warnings: 0, infos: 0 },
      ],
      conflict_set: r1Report.conflict_set,
      unsupported_claims: [],
      borderline_cases: [],
      stats: { nli_pairs: 1, borderline_pairs: 1, llm_calls: 1, llm_calls_by_purpose: { nli_judge: 1 }, cache_hits: 0, duration_ms: {} },
    };
    const finalDraft = { ...r2Draft, claims: [r2Draft.claims[0]] };
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        run_id: "run-unres-2",
        question: r1Draft.question,
        as_of: r1Draft.as_of,
        asker_scope: null,
        final_draft: finalDraft,
        rounds: [
          { round: 1, draft: r1Draft, report: r1Report },
          { round: 2, draft: r2Draft, report: r2Report },
        ],
        unresolved_findings: r2Findings.slice(0, 2),
        removed_claims: [
          {
            claim: r1Draft.claims[1],
            reasons: ["Number(s) ['30'] not found in cited claim value or quote."],
            findings: [r1Report.findings[0]],
          },
        ],
        status: "UNRESOLVED",
        per_claim_status: { a1: "unresolved" },
        conflict_set: r1Report.conflict_set,
        borderline_cases: [],
        stats: { nli_pairs: 3, borderline_pairs: 1, llm_calls: 2, llm_calls_by_purpose: { counter_query: 1, nli_judge: 1 }, cache_hits: 0, duration_ms: {} },
        created_at: "2026-12-08T12:01:00Z",
      }),
    });
    return;
  }

  // NO_EVIDENCE
  const noEvDraft = {
    question: "What is the company dress code?",
    as_of: "2026-12-08",
    asker_scope: null,
    round: 1,
    status: "NO_EVIDENCE",
    abstain_reason: "No relevant verified claims found in the Truth Ledger.",
    claims: [],
    dropped: [],
    evidence: {},
    model: "gemini-3.5-flash-lite",
    provider: "gemini",
    created_at: "2026-12-08T12:02:00Z",
  };
  const noEvReport = {
    round: 1,
    passed: true,
    findings: [],
    per_claim_status: {},
    checks: ALL_PASS_CHECKS,
    conflict_set: [],
    unsupported_claims: [],
    borderline_cases: [],
    stats: { nli_pairs: 0, borderline_pairs: 0, llm_calls: 0, llm_calls_by_purpose: {}, cache_hits: 0, duration_ms: {} },
  };
  await route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify({
      run_id: "run-noev-3",
      question: noEvDraft.question,
      as_of: noEvDraft.as_of,
      asker_scope: null,
      final_draft: noEvDraft,
      rounds: [{ round: 1, draft: noEvDraft, report: noEvReport }],
      unresolved_findings: [],
      removed_claims: [],
      status: "NO_EVIDENCE",
      per_claim_status: {},
      conflict_set: [],
      borderline_cases: [],
      stats: noEvReport.stats,
      created_at: "2026-12-08T12:02:00Z",
    }),
  });
});

try {
  await page.goto(`${BASE_URL}/search`, { waitUntil: "networkidle" });

  // 1. CLEAN (LLM/provider hidden from UI)
  mode = "clean";
  await page.fill("#search-question", "How many days of annual leave do full-time employees get?");
  await page.click('button:has-text("Ask")');
  await page.waitForSelector('[data-testid="critic-review-panel"]');
  const cleanBanner = await page.locator('[data-testid="critic-status-banner"]').innerText();
  const cleanDraftHeader = await page.locator('[data-testid="draft-answer-panel"] .section-title-row').first().innerText();
  const checklistCount = await page.locator('[data-testid="critic-checklist"] .check-tile').count();
  const llmPillCountClean = await page.locator('[data-testid="llm-status-indicator"]').count();
  const answeredByCountClean = await page.locator('[data-testid="answered-by-indicator"]').count();
  const cleanPageText = (await page.locator("body").innerText()).toLowerCase();
  if (
    llmPillCountClean !== 0 ||
    answeredByCountClean !== 0 ||
    cleanPageText.includes("gemini") ||
    cleanPageText.includes("openrouter") ||
    cleanPageText.includes("answered by:")
  ) {
    throw new Error(`Expected no model/provider text on CLEAN Ask page, got header=${cleanDraftHeader}`);
  }
  await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "ask_clean.png"), fullPage: true });

  // 2. All providers busy (503) -> friendly message -> Retry recovers without exposing backup model info
  mode = "busy_then_backup";
  const callsBeforeRetry = askCallCount;
  expectingSimulated503 = true;
  await page.click('button:has-text("Ask")');
  await page.waitForSelector('[data-testid="ask-retry-btn"]');
  expectingSimulated503 = false;
  const busyErrorText = await page.locator('[data-testid="search-error-container"]').innerText();
  await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "ask_busy_503.png"), fullPage: true });

  await page.click('[data-testid="ask-retry-btn"]');
  await page.waitForSelector('[data-testid="draft-answer-panel"]');
  const callsAfterRetry = askCallCount;
  const backupHeaderText = await page.locator('[data-testid="draft-answer-panel"] .section-title-row').first().innerText();
  const freeBadgeCountBackup = await page.locator('[data-testid="free-backup-badge"]').count();
  const backupBodyLower = (await page.locator("body").innerText()).toLowerCase();
  const backupHidesModelInfo =
    freeBadgeCountBackup === 0 &&
    !backupBodyLower.includes("answered by:") &&
    !backupBodyLower.includes("nemotron") &&
    !backupBodyLower.includes("gemini");
  await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "ask_backup_openrouter.png"), fullPage: true });

  // 3. UNRESOLVED (with 2 rounds, removed claim, expandable finding, collapsed INFO, missed claim link)
  mode = "unresolved";
  await page.fill("#search-question", "How many days of annual leave?");
  await page.click('button:has-text("Ask")');
  await page.waitForSelector('[data-testid="removed-by-critic"]');
  const unresolvedBanner = await page.locator('[data-testid="critic-status-banner"]').innerText();
  const timelineRounds = await page.locator('[data-testid="critic-timeline"] li').count();
  const infoOpenAttr = await page.locator('[data-testid="critic-info-findings"]').getAttribute("open");
  // Expand finding and removed list to verify interactions & link
  await page.locator('[data-testid="removed-by-critic"] summary').click();
  await page.locator('[data-testid="critic-findings-list"] summary').nth(1).click();
  const missedLinkCount = await page.locator('[data-testid="missed-conflict-link"]').count();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "ask_unresolved.png"), fullPage: true });

  // 4. NO_EVIDENCE
  mode = "no_evidence";
  await page.fill("#search-question", "What is the company dress code?");
  await page.click('button:has-text("Ask")');
  await page.waitForSelector('[data-testid="draft-no-evidence"]');
  const noEvBanner = await page.locator('[data-testid="critic-status-banner"]').innerText();
  await page.screenshot({ path: path.join(SCREENSHOTS_DIR, "ask_no_evidence.png"), fullPage: true });

  if (consoleErrors.length > 0 || pageErrors.length > 0) {
    throw new Error(`Console/page errors: ${JSON.stringify({ consoleErrors, pageErrors })}`);
  }

  console.log(
    JSON.stringify(
      {
        status: "ok",
        cleanHasClean: cleanBanner.includes("CLEAN"),
        cleanDraftShowsRoundOnly: cleanDraftHeader.includes("Round 1") && !cleanDraftHeader.includes("gemini"),
        llmPillHidden: llmPillCountClean === 0,
        busyHasFriendly503: busyErrorText.includes("The AI provider is busy. Please try again in a minute."),
        retryCallDelta: callsAfterRetry - callsBeforeRetry,
        backupDraftShowsRoundOnly: backupHeaderText.includes("Round 1") && !backupHeaderText.includes("nemotron"),
        backupHidesModelInfo,
        checklistCount,
        unresolvedHasUnresolved: unresolvedBanner.includes("UNRESOLVED"),
        timelineRounds,
        infoCollapsedByDefault: infoOpenAttr === null,
        missedLinkCount,
        noEvHasNoEvidence: noEvBanner.includes("NO_EVIDENCE"),
        screenshots: [
          "screenshots/ask_clean.png",
          "screenshots/ask_busy_503.png",
          "screenshots/ask_backup_openrouter.png",
          "screenshots/ask_unresolved.png",
          "screenshots/ask_no_evidence.png",
        ],
      },
      null,
      2
    )
  );
} catch (err) {
  console.error(err);
  process.exitCode = 1;
} finally {
  await browser.close();
}
