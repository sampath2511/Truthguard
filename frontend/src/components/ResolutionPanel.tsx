import { Link } from "react-router-dom";
import { Badge } from "./Badge";
import type {
  DisagreeingLowerTier,
  FinalResolvedClaim,
  OverallResolutionStatus,
  Resolution,
  ResolvedAnswer,
} from "../types";

interface ResolutionPanelProps {
  resolution: ResolvedAnswer;
  onResolveScope?: (scope: string) => void;
}

const OVERALL_BANNER_CLASS: Record<OverallResolutionStatus, string> = {
  RESOLVED: "critic-banner resolution-banner-resolved",
  PARTIAL: "critic-banner resolution-banner-partial",
  NEEDS_REVIEW: "critic-banner resolution-banner-needs-review",
  NO_EVIDENCE: "critic-banner resolution-banner-no-evidence",
};

const OVERALL_TITLE: Record<OverallResolutionStatus, string> = {
  RESOLVED: "Resolved by Authority Calculus",
  PARTIAL: "Partially Resolved (Review Needed)",
  NEEDS_REVIEW: "Needs Human Review",
  NO_EVIDENCE: "No Evidence in Ledger",
};

const OVERALL_DESC: Record<OverallResolutionStatus, string> = {
  RESOLVED:
    "Every relevant ledger key resolved deterministically to one in-force highest-authority claim.",
  PARTIAL:
    "At least one key resolved to a governing rule, while another key or Critic finding requires human review.",
  NEEDS_REVIEW:
    "No single in-force governing claim could be selected automatically. Inspect conflicting candidates or pick a scope below.",
  NO_EVIDENCE:
    "No relevant evidence in the Truth Ledger survived retrieval and Critic verification.",
};

const TIER_NAMES: Record<number, string> = {
  1: "statute",
  2: "policy/amendment",
  3: "manual",
  4: "FAQ",
  5: "email",
};

function formatTierBadge(tier: number | null): string {
  const effective = tier ?? 3;
  const label = TIER_NAMES[effective] ?? `tier ${effective}`;
  return `Tier ${effective}: ${label}`;
}

function formatEffectiveWindow(from: string | null, to: string | null): string {
  if (!from && !to) return "Open-ended";
  return `${from || "—"} -> ${to || "open"}`;
}

function keyEquals(a: [string, string], b: [string, string]): boolean {
  return (
    a[0].trim().toLowerCase() === b[0].trim().toLowerCase() &&
    a[1].trim().toLowerCase() === b[1].trim().toLowerCase()
  );
}

export function ResolutionPanel({ resolution, onResolveScope }: ResolutionPanelProps) {
  const totalKeys = resolution.resolutions.length;
  const resolvedCount = resolution.final_claims.length;

  const unresolvedResolutions = resolution.resolutions.filter(
    (r) => r.outcome !== "RESOLVED"
  );

  const allDisagreeing: Array<{ key: [string, string]; item: DisagreeingLowerTier }> = [];
  for (const res of resolution.resolutions) {
    for (const item of res.disagreeing_lower_tier) {
      allDisagreeing.push({ key: res.ledger_key, item });
    }
  }

  return (
    <div
      className="tg-card result-section resolution-panel"
      data-testid="resolution-panel"
    >
      <div className="section-title-row">
        <h2>Authoritative Resolution</h2>
        <div className="badge-group">
          <Badge
            label={resolution.overall_status}
            variant={
              resolution.overall_status === "RESOLVED"
                ? "green"
                : resolution.overall_status === "PARTIAL"
                  ? "amber"
                  : resolution.overall_status === "NEEDS_REVIEW"
                    ? "red"
                    : "neutral"
            }
          />
          {typeof resolution.timings.total_ms === "number" ? (
            <span className="muted">
              100% deterministic · {resolution.timings.total_ms.toFixed(1)} ms
            </span>
          ) : (
            <span className="muted">100% deterministic</span>
          )}
        </div>
      </div>

      {/* Status banner */}
      <div
        className={OVERALL_BANNER_CLASS[resolution.overall_status]}
        role="status"
        data-testid="resolution-status-banner"
      >
        <div className="section-title-row">
          <strong>{OVERALL_TITLE[resolution.overall_status]}</strong>
          <span className="critic-efficiency">
            {totalKeys > 0
              ? `${resolvedCount} / ${totalKeys} ledger key(s) resolved`
              : "0 ledger keys"}
            {resolution.asker_scope ? ` · Scope: ${resolution.asker_scope}` : ""}
            {` · As of: ${resolution.as_of}`}
          </span>
        </div>
        <p className="critic-banner-desc">{OVERALL_DESC[resolution.overall_status]}</p>
      </div>

      {resolution.overall_status === "NO_EVIDENCE" ? (
        <div className="tg-empty-state" data-testid="resolution-no-evidence">
          <p className="tg-empty-title">No authoritative answer in Ledger</p>
          <p className="tg-empty-desc">
            No applicable approved claims were found for this question as of {resolution.as_of}.
          </p>
        </div>
      ) : null}

      {/* Final answer cards */}
      {resolution.final_claims.length > 0 ? (
        <div className="critic-subblock" data-testid="final-answer-section">
          <h3>Final answer ({resolution.final_claims.length})</h3>
          <div className="final-answers-list">
            {resolution.final_claims.map((fc: FinalResolvedClaim, idx: number) => {
              const matchedRes = resolution.resolutions.find((r) =>
                keyEquals(r.ledger_key, fc.ledger_key)
              );
              const corrobCount = matchedRes?.corroborating.length ?? 0;
              return (
                <article
                  key={`${fc.source_claim_id}-${idx}`}
                  className="final-answer-card"
                  data-testid="final-answer-card"
                >
                  <div className="search-claim-top">
                    <div className="final-answer-main">
                      <div className="final-value-row">
                        <span className="final-value-pill">
                          {fc.value}
                          {fc.unit ? ` ${fc.unit}` : ""}
                        </span>
                        <Badge
                          label={`${fc.ledger_key[0]} / ${fc.ledger_key[1]}`}
                          variant="neutral"
                        />
                        {fc.scope ? (
                          <Badge label={`scope: ${fc.scope}`} variant="blue" />
                        ) : null}
                      </div>
                      <p className="final-statement">{fc.statement}</p>
                    </div>
                    <div className="badge-group">
                      <Badge label={formatTierBadge(fc.authority_tier)} variant="green" />
                      {corrobCount > 0 ? (
                        <Badge
                          label={`+${corrobCount} corroborating`}
                          variant="blue"
                        />
                      ) : null}
                    </div>
                  </div>

                  <div className="final-source-meta">
                    <span>
                      Official source: <strong>{fc.doc_title}</strong>
                    </span>
                    <Link
                      to={`/claims?doc_id=${encodeURIComponent(fc.doc_id)}`}
                      className="missed-claim-link"
                      data-testid="final-source-link"
                    >
                      Inspect source in Ledger
                    </Link>
                  </div>

                  <p className="final-explanation" data-testid="final-why-won">
                    <strong>Why this won:</strong> {fc.explanation}
                  </p>
                </article>
              );
            })}
          </div>
        </div>
      ) : null}

      {/* Unresolved / Scope ambiguity / No applicable claim cards */}
      {unresolvedResolutions.length > 0 ? (
        <div className="critic-subblock" data-testid="unresolved-resolutions-section">
          <h3>Unresolved or Ambiguous Keys ({unresolvedResolutions.length})</h3>
          <div className="unresolved-cards-list">
            {unresolvedResolutions.map((res: Resolution) => {
              const testId =
                res.outcome === "SCOPE_UNRESOLVED"
                  ? "scope-unresolved-card"
                  : res.outcome === "NO_APPLICABLE_CLAIM"
                    ? "no-applicable-claim-card"
                    : "needs-review-card";
              return (
                <article
                  key={`${res.ledger_key[0]}::${res.ledger_key[1]}`}
                  className="unresolved-resolution-card"
                  data-testid={testId}
                >
                  <div className="section-title-row">
                    <strong>
                      {res.ledger_key[0]} / {res.ledger_key[1]}
                    </strong>
                    <Badge
                      label={res.outcome}
                      variant={
                        res.outcome === "SCOPE_UNRESOLVED"
                          ? "amber"
                          : res.outcome === "NO_APPLICABLE_CLAIM"
                            ? "neutral"
                            : "red"
                      }
                    />
                  </div>
                  <p className="resolution-reason-text">
                    {res.needs_review_reason || res.explanation}
                  </p>

                  {res.scope_options.length > 0 ? (
                    <div className="scope-action-row" data-testid="scope-resolve-buttons">
                      <span className="muted">Pick a scope to resolve:</span>
                      {res.scope_options.map((sc) => (
                        <button
                          key={sc}
                          type="button"
                          className="btn-secondary scope-resolve-btn"
                          data-testid="resolve-as-scope-btn"
                          onClick={() => onResolveScope?.(sc)}
                          disabled={!onResolveScope}
                        >
                          Resolve as {sc}
                        </button>
                      ))}
                    </div>
                  ) : null}

                  {res.remaining_candidates.length > 0 ? (
                    <div
                      className="side-by-side-grid"
                      data-testid="candidates-side-by-side"
                    >
                      {res.remaining_candidates.map((cand) => (
                        <div key={cand.claim_id} className="candidate-compare-card">
                          <div className="section-title-row">
                            <span className="candidate-val">
                              {cand.value}
                              {cand.unit ? ` ${cand.unit}` : ""}
                            </span>
                            <Badge
                              label={formatTierBadge(cand.authority_tier)}
                              variant="blue"
                            />
                          </div>
                          <p className="muted">
                            <strong>{cand.doc_title}</strong>
                            {cand.scope ? ` · scope: ${cand.scope}` : " · general scope"}
                          </p>
                          <p className="muted">
                            Effective:{" "}
                            {formatEffectiveWindow(cand.effective_from, cand.effective_to)}
                          </p>
                          <blockquote className="candidate-quote">
                            &ldquo;{cand.quote}&rdquo;
                          </blockquote>
                        </div>
                      ))}
                    </div>
                  ) : null}
                </article>
              );
            })}
          </div>
        </div>
      ) : null}

      {/* Expandable rule trail per key */}
      {resolution.resolutions.length > 0 ? (
        <div className="critic-subblock" data-testid="rule-trails-section">
          {resolution.resolutions.map((res: Resolution) => (
            <details
              key={`trail-${res.ledger_key[0]}::${res.ledger_key[1]}`}
              className="verification-log rule-trail-details"
              data-testid="how-it-was-decided"
            >
              <summary>
                How it was decided — {res.ledger_key[0]} / {res.ledger_key[1]} ({res.outcome}
                {res.eliminated.length > 0
                  ? ` · ${res.eliminated.length} eliminated`
                  : ""}
                )
              </summary>

              <div className="rule-trail-body">
                <ol className="rule-trail-list">
                  {res.rule_trail.map((step) => (
                    <li
                      key={step.rule}
                      className="rule-step-row"
                      data-testid={`rule-step-${step.rule}`}
                    >
                      <div className="rule-step-header">
                        <Badge label={step.rule} variant="neutral" />
                        <span className="muted">
                          {step.candidates_before} -&gt; {step.candidates_after} candidate(s)
                          {step.eliminated_count > 0
                            ? ` (-${step.eliminated_count} eliminated)`
                            : ""}
                        </span>
                      </div>
                      {step.note ? <p className="rule-step-note">{step.note}</p> : null}
                    </li>
                  ))}
                </ol>

                {res.eliminated.length > 0 ? (
                  <div className="eliminated-block" data-testid="eliminated-claims-list">
                    <h4>Overridden / eliminated claims ({res.eliminated.length})</h4>
                    <ul className="links-list">
                      {res.eliminated.map((el) => (
                        <li key={`${el.claim_id}-${el.reason_code}`} className="link-item">
                          <div className="section-title-row">
                            <span>
                              <strong>
                                {el.value ?? "—"}
                                {el.unit ? ` ${el.unit}` : ""}
                              </strong>{" "}
                              from <em>{el.doc_title || el.claim_id}</em>{" "}
                              <span className="muted">
                                ({formatTierBadge(el.authority_tier)})
                              </span>
                            </span>
                            <div className="badge-group">
                              <Badge label={el.rule} variant="neutral" />
                              <Badge label={el.reason_code} variant="amber" />
                            </div>
                          </div>
                          <p className="eliminated-msg">{el.message}</p>
                          {el.beaten_by ? (
                            <p className="muted">
                              Beaten by: {el.beaten_by_doc_title || "winning claim"} (
                              <code>{el.beaten_by.slice(0, 8)}</code>)
                            </p>
                          ) : null}
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : null}
              </div>
            </details>
          ))}
        </div>
      ) : null}

      {/* Disagreeing lower-tier section */}
      {allDisagreeing.length > 0 ? (
        <div
          className="critic-subblock disagreeing-lower-tier-section"
          data-testid="disagreeing-lower-tier"
        >
          <h3>Disagrees with the official source ({allDisagreeing.length})</h3>
          <p className="muted">
            These lower-authority documents remain in force in their own tier, so you know
            what else appears in company communications, even though the official source
            governs.
          </p>
          <ul className="links-list">
            {allDisagreeing.map(({ key, item }, idx) => (
              <li
                key={`${item.candidate.claim_id}-${idx}`}
                className="link-item disagreeing-lower-tier-item"
              >
                <div className="section-title-row">
                  <span>
                    <strong>
                      {item.candidate.value}
                      {item.candidate.unit ? ` ${item.candidate.unit}` : ""}
                    </strong>{" "}
                    from <em>{item.candidate.doc_title}</em>{" "}
                    <span className="muted">
                      ({key[0]} / {key[1]})
                    </span>
                  </span>
                  <Badge
                    label={formatTierBadge(item.candidate.authority_tier)}
                    variant="amber"
                  />
                </div>
                <p className="eliminated-msg">{item.reason}</p>
                <blockquote className="candidate-quote">
                  &ldquo;{item.candidate.quote}&rdquo;
                </blockquote>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      {/* Critic unresolved findings carried through PARTIAL / NEEDS_REVIEW */}
      {resolution.critic_unresolved_findings.length > 0 ? (
        <div
          className="tg-notice-box tg-notice-warn"
          data-testid="resolver-critic-findings"
        >
          <strong>
            Critic unresolved issues ({resolution.critic_unresolved_findings.length}):
          </strong>
          <ul className="links-list">
            {resolution.critic_unresolved_findings.map((f, idx) => (
              <li key={`${f.finding_type}-${idx}`}>
                <code>{f.finding_type}</code>: {f.message}
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}
