import { Link } from "react-router-dom";
import { Badge } from "./Badge";
import type {
  CheckedAnswer,
  CheckedAnswerStatus,
  ClaimReviewStatus,
  ConflictClaimSummary,
  CriticDetailedFinding,
  FindingSeverity,
  FindingSourceTag,
} from "../types";

interface CriticReviewPanelProps {
  checkedAnswer: CheckedAnswer;
}

const STATUS_BANNER_CLASS: Record<CheckedAnswerStatus, string> = {
  CLEAN: "critic-banner critic-banner-clean",
  WARNINGS: "critic-banner critic-banner-warnings",
  UNRESOLVED: "critic-banner critic-banner-unresolved",
  NO_EVIDENCE: "critic-banner critic-banner-no-evidence",
};

const STATUS_BANNER_DESC: Record<CheckedAnswerStatus, string> = {
  CLEAN: "All 5 deck checks and deterministic rules passed with zero errors or unresolved claims.",
  WARNINGS: "Verified with warnings or informational notes. Review warnings before relying on the draft.",
  UNRESOLVED: "Unresolved errors or borderline NLI claims remain after Critic revision.",
  NO_EVIDENCE: "No verified evidence survived retrieval or Critic verification.",
};

const SEVERITY_BADGE: Record<FindingSeverity, "red" | "amber" | "neutral"> = {
  ERROR: "red",
  WARNING: "amber",
  INFO: "neutral",
};

function formatSourceTag(source: FindingSourceTag): "code" | "nli" | "llm" {
  if (source === "nli") return "nli";
  if (source === "llm_counter_query" || source === "llm_judge") return "llm";
  return "code";
}

export function claimStatusBadgeVariant(
  status: ClaimReviewStatus
): "green" | "amber" | "red" | "neutral" {
  if (status === "verified") return "green";
  if (status === "warning") return "amber";
  if (status === "unresolved") return "amber";
  return "red";
}

function FindingRow({
  finding,
  conflictById,
}: {
  finding: CriticDetailedFinding;
  conflictById: Map<string, ConflictClaimSummary>;
}) {
  const sourceTag = formatSourceTag(finding.source);
  const missedConflict =
    finding.finding_type === "MISSED_CONFLICT" && finding.ledger_claim_id
      ? conflictById.get(finding.ledger_claim_id) ?? null
      : null;

  const claimsLink =
    finding.finding_type === "MISSED_CONFLICT" && finding.ledger_claim_id
      ? missedConflict
        ? `/claims?doc_id=${encodeURIComponent(missedConflict.doc_id)}&claim_id=${encodeURIComponent(missedConflict.claim_id)}`
        : `/claims?claim_id=${encodeURIComponent(finding.ledger_claim_id)}`
      : null;

  const detailEntries = Object.entries(finding.detail || {}).filter(
    ([, val]) => val !== null && val !== undefined && val !== ""
  );

  return (
    <details className="finding-item" data-testid="critic-finding-item">
      <summary className="finding-summary">
        <div className="badge-group">
          <Badge label={finding.severity} variant={SEVERITY_BADGE[finding.severity]} />
          <Badge label={finding.finding_type} variant="neutral" />
          <Badge label={sourceTag} variant="blue" />
          {finding.answer_claim_id ? (
            <Badge label={finding.answer_claim_id} variant="neutral" />
          ) : null}
        </div>
        <span className="finding-msg">{finding.message}</span>
      </summary>

      <div className="finding-detail-body">
        {detailEntries.length > 0 ? (
          <dl className="finding-kv-list">
            {detailEntries.map(([key, val]) => (
              <div key={key} className="finding-kv-row">
                <dt>{key}</dt>
                <dd>
                  {typeof val === "string" || typeof val === "number" || typeof val === "boolean"
                    ? String(val)
                    : JSON.stringify(val)}
                </dd>
              </div>
            ))}
          </dl>
        ) : (
          <p className="muted">No extra detail metadata.</p>
        )}

        {claimsLink ? (
          <p className="missed-claim-link-wrap">
            <Link
              to={claimsLink}
              className="missed-claim-link"
              data-testid="missed-conflict-link"
            >
              Inspect missed claim in Ledger
              {missedConflict ? ` (${missedConflict.doc_title}: ${missedConflict.value})` : ""}
            </Link>
          </p>
        ) : null}
      </div>
    </details>
  );
}

export function CriticReviewPanel({ checkedAnswer }: CriticReviewPanelProps) {
  const latestRound =
    checkedAnswer.rounds.length > 0
      ? checkedAnswer.rounds[checkedAnswer.rounds.length - 1]
      : null;
  const latestReport = latestRound?.report ?? null;
  const allFindings = latestReport?.findings ?? [];

  const primaryFindings = allFindings.filter((f) => f.severity !== "INFO");
  const infoFindings = allFindings.filter((f) => f.severity === "INFO");

  const conflictById = new Map<string, ConflictClaimSummary>();
  for (const item of checkedAnswer.conflict_set) {
    conflictById.set(item.claim_id, item);
  }

  return (
    <div className="tg-card result-section critic-panel" data-testid="critic-review-panel">
      <div className="section-title-row">
        <h2>Critic review</h2>
        <span className="muted">Step 4 Red-Team Verification</span>
      </div>

      <div
        className={STATUS_BANNER_CLASS[checkedAnswer.status]}
        role="status"
        data-testid="critic-status-banner"
      >
        <div className="section-title-row">
          <strong>Status: {checkedAnswer.status}</strong>
          <span className="critic-efficiency" data-testid="critic-efficiency">
            Efficiency: NLI pairs: {checkedAnswer.stats.nli_pairs}, LLM calls:{" "}
            {checkedAnswer.stats.llm_calls}
          </span>
        </div>
        <p className="critic-banner-desc">{STATUS_BANNER_DESC[checkedAnswer.status]}</p>
      </div>

      {/* 5 Deck Checks Checklist */}
      {latestReport ? (
        <div className="critic-subblock" data-testid="critic-checklist">
          <h3>5-Check Verification Checklist</h3>
          <div className="checks-grid">
            {latestReport.checks.map((chk) => {
              const variant =
                chk.status === "pass"
                  ? "green"
                  : chk.status === "warning"
                    ? "amber"
                    : "red";
              return (
                <div key={chk.check} className="check-tile" data-testid={`check-tile-${chk.check}`}>
                  <div className="side-label-row">
                    <strong>{chk.label}</strong>
                    <Badge label={chk.status} variant={variant} />
                  </div>
                  <p className="muted check-counts">
                    {chk.errors} error(s) · {chk.warnings} warning(s) · {chk.infos} info(s)
                  </p>
                </div>
              );
            })}
          </div>
        </div>
      ) : null}

      {/* Round-by-round timeline */}
      {checkedAnswer.rounds.length > 0 ? (
        <div className="critic-subblock" data-testid="critic-timeline">
          <h3>Round-by-round timeline</h3>
          <ol className="timeline-list">
            {checkedAnswer.rounds.map((rnd) => {
              const errCount = rnd.report.findings.filter((f) => f.severity === "ERROR").length;
              const warnCount = rnd.report.findings.filter((f) => f.severity === "WARNING").length;
              return (
                <li key={rnd.round} className="timeline-item" data-testid={`timeline-round-${rnd.round}`}>
                  <div className="section-title-row">
                    <strong>
                      Round {rnd.round} ({rnd.draft.status})
                    </strong>
                    <div className="badge-group">
                      <Badge
                        label={rnd.report.passed ? "passed" : `${errCount} error(s)`}
                        variant={rnd.report.passed ? "green" : "red"}
                      />
                      {warnCount > 0 ? (
                        <Badge label={`${warnCount} warning(s)`} variant="amber" />
                      ) : null}
                      <Badge
                        label={`LLM calls: ${rnd.report.stats.llm_calls}`}
                        variant="neutral"
                      />
                    </div>
                  </div>
                  <p className="muted">
                    {rnd.draft.claims.length} proposed claim(s) ·{" "}
                    {rnd.report.stats.nli_pairs} NLI pair(s)
                  </p>
                </li>
              );
            })}
          </ol>
        </div>
      ) : null}

      {/* Removed claims (collapsed, struck through with reasons) */}
      {checkedAnswer.removed_claims.length > 0 ? (
        <details className="verification-log" data-testid="removed-by-critic">
          <summary>
            Removed by Critic ({checkedAnswer.removed_claims.length})
          </summary>
          <ul className="links-list">
            {checkedAnswer.removed_claims.map((rem) => (
              <li key={rem.claim.answer_claim_id} className="link-item">
                <p className="removed-claim-strike">
                  <s>{rem.claim.statement}</s>
                </p>
                <p className="muted">
                  Reasons: {rem.reasons.join("; ")}
                </p>
              </li>
            ))}
          </ul>
        </details>
      ) : null}

      {/* Expandable findings (ERROR & WARNING visible, INFO collapsed by default) */}
      <div className="critic-subblock" data-testid="critic-findings-list">
        <h3>Findings ({primaryFindings.length})</h3>
        {primaryFindings.length === 0 ? (
          <p className="muted">No errors or warnings reported by the Critic.</p>
        ) : (
          <div className="findings-stack">
            {primaryFindings.map((f, idx) => (
              <FindingRow
                key={`${f.check}-${f.finding_type}-${f.answer_claim_id ?? "overall"}-${idx}`}
                finding={f}
                conflictById={conflictById}
              />
            ))}
          </div>
        )}
      </div>

      {infoFindings.length > 0 ? (
        <details className="verification-log" data-testid="critic-info-findings">
          <summary>Informational notes ({infoFindings.length})</summary>
          <div className="findings-stack">
            {infoFindings.map((f, idx) => (
              <FindingRow
                key={`info-${f.check}-${f.ledger_claim_id ?? idx}-${idx}`}
                finding={f}
                conflictById={conflictById}
              />
            ))}
          </div>
        </details>
      ) : null}
    </div>
  );
}
