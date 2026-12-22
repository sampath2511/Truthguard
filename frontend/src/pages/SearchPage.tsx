import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { askChecked, fetchLedgerScopes, retrieveTruth } from "../api";
import { Badge } from "../components/Badge";
import {
  CriticReviewPanel,
  claimStatusBadgeVariant,
} from "../components/CriticReviewPanel";
import { ResolutionPanel } from "../components/ResolutionPanel";
import { EmptyState } from "../components/EmptyState";
import { ErrorBox } from "../components/ErrorBox";
import { Spinner } from "../components/Spinner";
import type {
  CheckedAnswer,
  DraftAnswer,
  EvidenceRecord,
  LedgerScopeItem,
  RetrievalResult,
  RetrievedClaim,
  SupersessionLinkItem,
} from "../types";

const TIER_LABELS: Record<number, string> = {
  1: "Tier 1: Statute",
  2: "Tier 2: Policy",
  3: "Tier 3: Notice",
  4: "Tier 4: FAQ",
  5: "Tier 5: Email",
};

function formatEffectiveWindow(from: string | null, to: string | null): string {
  if (!from && !to) return "Open-ended";
  return `${from || "—"} → ${to || "open"}`;
}

function formatAuthorityBadge(tier: number | null): string {
  if (tier === null) return "Tier —";
  return TIER_LABELS[tier] || `Tier ${tier}`;
}

export function SearchPage() {
  const [question, setQuestion] = useState("");
  const [asOf, setAsOf] = useState("");
  const [askerScope, setAskerScope] = useState("");
  const [scopes, setScopes] = useState<LedgerScopeItem[]>([]);

  const [loading, setLoading] = useState(false);
  const [asking, setAsking] = useState(false);
  const [lastAction, setLastAction] = useState<"search" | "ask" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RetrievalResult | null>(null);
  const [checkedAnswer, setCheckedAnswer] = useState<CheckedAnswer | null>(null);
  const [draft, setDraft] = useState<DraftAnswer | null>(null);
  const [selectedEvidenceId, setSelectedEvidenceId] = useState<string | null>(null);
  const [expandedClaimId, setExpandedClaimId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchLedgerScopes(controller.signal)
      .then((data) => setScopes(data))
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
      });
    return () => {
      controller.abort();
      abortRef.current?.abort();
    };
  }, []);

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);

    if (!question.trim()) {
      setError("Please enter a question to search.");
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setAsking(false);
    setLastAction("search");
    setDraft(null);
    setCheckedAnswer(null);
    setExpandedClaimId(null);

    try {
      const data = await retrieveTruth(
        {
          question: question.trim(),
          as_of: asOf,
          asker_scope: askerScope,
          top_k: 10,
        },
        controller.signal
      );
      setResult(data);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setError(err instanceof Error ? err.message : "Failed to run retrieval.");
    } finally {
      if (!controller.signal.aborted) {
        setLoading(false);
      }
    }
  }

  async function handleAsk(scopeOverride?: string) {
    setError(null);

    if (!question.trim()) {
      setError("Please enter a question to ask.");
      return;
    }

    const effectiveScope =
      typeof scopeOverride === "string" ? scopeOverride : askerScope;
    if (typeof scopeOverride === "string") {
      setAskerScope(scopeOverride);
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setAsking(true);
    setLoading(false);
    setLastAction("ask");
    setSelectedEvidenceId(null);

    try {
      const checkedData = await askChecked(
        {
          question: question.trim(),
          as_of: asOf,
          asker_scope: effectiveScope,
          top_k: 10,
        },
        controller.signal
      );
      setCheckedAnswer(checkedData);
      setDraft(checkedData.final_draft);
      setResult(null);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setError(err instanceof Error ? err.message : "Failed to run Ask and Critic verification.");
    } finally {
      if (!controller.signal.aborted) {
        setAsking(false);
      }
    }
  }

  const selectedEvidence: EvidenceRecord | null =
    draft && selectedEvidenceId ? draft.evidence[selectedEvidenceId] ?? null : null;

  // Group all retrieved claims (active + same_key) by (subject, attribute)
  const groupedByKey = (() => {
    if (!result) return [];
    const combined: RetrievedClaim[] = [...result.claims, ...result.same_key_claims];
    const groups = new Map<string, { subject: string; attribute: string; claims: RetrievedClaim[] }>();
    for (const cl of combined) {
      const key = `${cl.subject}:::${cl.attribute}`;
      const existing = groups.get(key);
      if (existing) {
        existing.claims.push(cl);
      } else {
        groups.set(key, {
          subject: cl.subject,
          attribute: cl.attribute,
          claims: [cl],
        });
      }
    }
    return Array.from(groups.values());
  })();

  const linksByClaimId = (() => {
    const map = new Map<string, SupersessionLinkItem[]>();
    if (!result) return map;
    for (const lnk of result.supersession_links) {
      for (const cid of [lnk.new_claim_id, lnk.old_claim_id]) {
        const list = map.get(cid) || [];
        list.push(lnk);
        map.set(cid, list);
      }
    }
    return map;
  })();

  return (
    <section className="page-section">
      <div className="page-header">
        <h1>Truth Ledger Search</h1>
        <p className="page-subtitle">
          Hybrid keyword + vector retrieval over claims and chunks with date, scope,
          and supersession context.
        </p>
      </div>

      <form className="tg-card tg-form" onSubmit={handleSubmit} noValidate>
        <div className="form-field">
          <label htmlFor="search-question">Question *</label>
          <input
            id="search-question"
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="e.g. What is the attendance requirement?"
            required
          />
        </div>

        <div className="form-grid">
          <div className="form-field">
            <label htmlFor="search-as-of">As-Of Date (optional)</label>
            <input
              id="search-as-of"
              type="date"
              value={asOf}
              onChange={(e) => setAsOf(e.target.value)}
            />
          </div>

          <div className="form-field">
            <label htmlFor="search-scope">Asker Scope (optional)</label>
            <select
              id="search-scope"
              value={askerScope}
              onChange={(e) => setAskerScope(e.target.value)}
            >
              <option value="">Not specified</option>
              {askerScope && !scopes.some((item) => item.scope === askerScope) ? (
                <option value={askerScope}>{askerScope}</option>
              ) : null}
              {scopes.map((item) => (
                <option key={item.scope} value={item.scope}>
                  {item.scope}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="form-actions">
          <button type="submit" className="btn-primary" disabled={loading || asking}>
            {loading ? "Searching..." : "Search"}
          </button>
          <button
            type="button"
            className="btn-secondary"
            disabled={loading || asking}
            onClick={() => void handleAsk()}
          >
            {asking ? "Asking..." : "Ask"}
          </button>
          {loading ? <Spinner label="Running hybrid search..." /> : null}
          {asking ? <Spinner label="Drafting answer & running Red-Team Critic..." /> : null}
        </div>
      </form>

      {error ? (
        <div className="ask-error-wrap" data-testid="search-error-container">
          <ErrorBox message={error} />
          {lastAction === "ask" ? (
            <button
              type="button"
              className="btn-secondary"
              data-testid="ask-retry-btn"
              onClick={() => void handleAsk()}
              disabled={asking}
            >
              Retry
            </button>
          ) : null}
        </div>
      ) : null}

      {!asking && !error && checkedAnswer?.resolver_warning ? (
        <div className="tg-notice-box tg-notice-warn" role="status" data-testid="resolver-warning-banner">
          {checkedAnswer.resolver_warning}
        </div>
      ) : null}

      {!asking && !error && checkedAnswer?.resolution ? (
        <ResolutionPanel
          resolution={checkedAnswer.resolution}
          onResolveScope={(scope) => void handleAsk(scope)}
        />
      ) : null}

      {!asking && !error && draft ? (
        <div className="tg-card result-section draft-panel" data-testid="draft-answer-panel">
          <div className="section-title-row">
            <h2>Draft answer</h2>
            <div className="badge-group">
              <Badge
                label={draft.status}
                variant={draft.status === "DRAFT" ? "blue" : "amber"}
              />
              <span className="muted">Round {draft.round}</span>
            </div>
          </div>

          {draft.status === "NO_EVIDENCE" ? (
            <div className="tg-empty-state" data-testid="draft-no-evidence">
              <p className="tg-empty-title">No evidence available to answer</p>
              <p className="tg-empty-desc">
                {draft.abstain_reason || "No relevant verified claims found."}
              </p>
            </div>
          ) : (
            <div className="draft-claims-list">
              {draft.claims.map((ac) => {
                const kindVariant =
                  ac.kind === "conflict_note"
                    ? "amber"
                    : ac.kind === "scope_note"
                      ? "blue"
                      : "green";
                const claimReviewStatus = checkedAnswer
                  ? checkedAnswer.per_claim_status[ac.answer_claim_id]
                  : undefined;
                return (
                  <article
                    key={ac.answer_claim_id}
                    className="draft-claim-row"
                    data-testid="answer-claim-row"
                  >
                    <div className="search-claim-top">
                      <div>
                        <p className="search-claim-text">{ac.statement}</p>
                        <p className="muted">
                          <strong>
                            {ac.value}
                            {ac.unit ? ` ${ac.unit}` : ""}
                          </strong>
                          {ac.ledger_key
                            ? ` · Key: (${ac.ledger_key[0]}, ${ac.ledger_key[1]})`
                            : ""}
                        </p>
                      </div>
                      <div className="badge-group">
                        {claimReviewStatus ? (
                          <Badge
                            label={claimReviewStatus}
                            variant={claimStatusBadgeVariant(claimReviewStatus)}
                          />
                        ) : null}
                        <Badge label={ac.kind} variant={kindVariant} />
                      </div>
                    </div>

                    <div className="source-chips">
                      {ac.source_ids.map((cid) => {
                        const ev = draft.evidence[cid];
                        const label = ev ? `${ev.doc_title}, p${ev.page}` : cid;
                        const isActive = selectedEvidenceId === cid;
                        return (
                          <button
                            key={cid}
                            type="button"
                            className={`source-chip ${isActive ? "source-chip-active" : ""}`}
                            onClick={() =>
                              setSelectedEvidenceId((prev) => (prev === cid ? null : cid))
                            }
                          >
                            {label}
                          </button>
                        );
                      })}
                    </div>
                  </article>
                );
              })}
            </div>
          )}

          {selectedEvidence ? (
            <div className="claim-expand-box" data-testid="draft-quote-panel">
              <div className="side-panel-header">
                <span className="detail-label">
                  {selectedEvidence.doc_title} · Page {selectedEvidence.page} · chars{" "}
                  {selectedEvidence.start_char}–{selectedEvidence.end_char}
                </span>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => setSelectedEvidenceId(null)}
                >
                  Close
                </button>
              </div>
              <blockquote className="quote-box">{selectedEvidence.quote}</blockquote>
            </div>
          ) : null}

          <details className="verification-log" data-testid="verification-log">
            <summary>
              Verification log ({draft.dropped.length} dropped)
            </summary>
            {draft.dropped.length === 0 ? (
              <p className="muted">All proposed claims passed verification.</p>
            ) : (
              <ul className="links-list">
                {draft.dropped.map((d, idx) => (
                  <li key={`${d.reason}-${idx}`} className="link-item">
                    <div className="badge-group">
                      <Badge label={d.reason} variant="red" />
                      <span className="muted">{d.detail}</span>
                    </div>
                    <pre className="json-box">{JSON.stringify(d.raw_claim, null, 2)}</pre>
                  </li>
                ))}
              </ul>
            )}
          </details>
        </div>
      ) : null}

      {!asking && !error && checkedAnswer ? (
        <CriticReviewPanel checkedAnswer={checkedAnswer} />
      ) : null}

      {!loading && !asking && !error && !draft && result && result.no_relevant_evidence ? (
        <div data-testid="no-relevant-evidence">
          <EmptyState
            title="No relevant evidence found in the ledger"
            description="No active verified claims or chunks matched this question above the relevance threshold."
          />
        </div>
      ) : null}

      {!loading && !asking && !error && !draft && result && !result.no_relevant_evidence && !result.mapped_key_filtered_empty && result.scope_hidden_count === 0 && result.claims.length === 0 && result.chunks.length === 0 && result.same_key_claims.length === 0 ? (
        <EmptyState
          title="No matching claims or chunks found"
          description="Try broadening your question, clearing the scope filter, or choosing a different as-of date."
        />
      ) : null}

      {!loading && !error && result && !result.no_relevant_evidence ? (
        <div className="search-results">
          {result.scope_hidden_count > 0 ? (
            <div className="tg-notice-box" role="status" data-testid="scope-hidden-notice">
              {result.scope_hidden_count}{" "}
              {result.scope_hidden_count === 1 ? "claim" : "claims"} on this topic{" "}
              {result.scope_hidden_count === 1 ? "was" : "were"} hidden because{" "}
              {result.scope_hidden_count === 1 ? "it applies" : "they apply"} to a different scope:{" "}
              <strong>{result.scope_hidden_scopes.join(", ")}</strong>
            </div>
          ) : null}

          {/* Section 1: Claims */}
          <div className="tg-card result-section" data-testid="search-claims-section">
            <div className="section-title-row">
              <h2>Claims ({result.claims.length})</h2>
              <span className="muted">
                As of {result.query_plan.as_of}
                {result.query_plan.asker_scope ? ` · Scope: ${result.query_plan.asker_scope}` : ""}
              </span>
            </div>

            {result.mapped_key_filtered_empty && result.query_plan.asker_scope ? (
              <div className="tg-notice-box tg-notice-warn" role="status" data-testid="scope-empty-notice">
                No claim found for scope &apos;{result.query_plan.asker_scope}&apos;.
                {result.available_scopes_for_keys.length > 0
                  ? ` Claims exist for: ${result.available_scopes_for_keys.join(", ")}`
                  : ""}
              </div>
            ) : null}

            {result.claims.length === 0 && !result.mapped_key_filtered_empty ? (
              <p className="muted">No active claims matched the filters.</p>
            ) : null}
            {result.claims.length > 0 ? (
              <div className="search-claims-list">
                {result.claims.map((c) => {
                  const isExpanded = expandedClaimId === c.claim_id;
                  return (
                    <article
                      key={c.claim_id}
                      className={`search-claim-card ${isExpanded ? "selected-row" : ""}`}
                      onClick={() =>
                        setExpandedClaimId((prev) =>
                          prev === c.claim_id ? null : c.claim_id
                        )
                      }
                    >
                      <div className="search-claim-top">
                        <div>
                          <p className="search-claim-text">{c.claim_text}</p>
                          <p className="muted">
                            <strong>
                              {c.value}
                              {c.unit ? ` ${c.unit}` : ""}
                            </strong>{" "}
                            · {c.doc_title} · Effective:{" "}
                            {formatEffectiveWindow(c.effective_from, c.effective_to)}
                            {c.scope ? ` · Scope: ${c.scope}` : ""}
                          </p>
                        </div>
                        <div className="badge-group">
                          <Badge
                            label={formatAuthorityBadge(c.authority_tier)}
                            variant="neutral"
                          />
                          <Badge
                            label={c.status}
                            variant={c.status === "approved" ? "green" : "red"}
                          />
                          {c.is_superseded ? (
                            <Badge label="superseded" variant="amber" />
                          ) : null}
                          {c.scope_unresolved ? (
                            <Badge label="scope unresolved" variant="amber" />
                          ) : null}
                          {c.matched_by.map((src) => (
                            <Badge key={src} label={src} variant="blue" />
                          ))}
                        </div>
                      </div>

                      {isExpanded ? (
                        <div className="claim-expand-box">
                          <span className="detail-label">
                            Exact Quote (Page {c.page}, chars {c.start_char}–{c.end_char})
                          </span>
                          <blockquote className="quote-box">{c.quote}</blockquote>
                        </div>
                      ) : null}
                    </article>
                  );
                })}
              </div>
            ) : null}
          </div>

          {/* Section 2: Same-key claims and conflicts */}
          <div className="tg-card result-section" data-testid="search-same-key-section">
            <h2>Same-key claims and conflicts</h2>
            {groupedByKey.length === 0 && result.supersession_links.length === 0 ? (
              <p className="muted">No grouped ledger keys or links returned.</p>
            ) : (
              <div className="conflicts-list">
                {result.supersession_links.map((lnk) => {
                  const allClaims = [...result.claims, ...result.same_key_claims];
                  const newerClaim = allClaims.find((x) => x.claim_id === lnk.new_claim_id);
                  const olderClaim = allClaims.find((x) => x.claim_id === lnk.old_claim_id);
                  return (
                    <div key={lnk.id} className="link-pair-card">
                      <div className="conflict-meta">
                        <div className="badge-group">
                          <Badge
                            label={lnk.link_type}
                            variant={lnk.link_type === "conflict" ? "red" : "blue"}
                          />
                          <span className="muted">
                            Method: <code>{lnk.method}</code> · Confidence:{" "}
                            <strong>{(lnk.confidence * 100).toFixed(0)}%</strong>
                          </span>
                        </div>
                      </div>
                      <div className="conflict-sides">
                        <div className="conflict-side">
                          <div className="side-label-row">
                            <Badge label="Newer" variant="blue" />
                            <span className="muted">
                              {newerClaim?.effective_from || newerClaim?.doc_issue_date || "—"}
                            </span>
                          </div>
                          <h3>{lnk.new_doc_title}</h3>
                          <p className="side-value">
                            {newerClaim ? `${newerClaim.value}` : lnk.new_claim_text}
                          </p>
                          <blockquote className="quote-box">
                            {newerClaim ? newerClaim.quote : lnk.new_claim_text}
                          </blockquote>
                        </div>
                        <div className="conflict-side">
                          <div className="side-label-row">
                            <Badge label="Older" variant="neutral" />
                            <span className="muted">
                              {olderClaim?.effective_from || olderClaim?.doc_issue_date || "—"}
                            </span>
                          </div>
                          <h3>{lnk.old_doc_title}</h3>
                          <p className="side-value">
                            {olderClaim ? `${olderClaim.value}` : lnk.old_claim_text}
                          </p>
                          <blockquote className="quote-box">
                            {olderClaim ? olderClaim.quote : lnk.old_claim_text}
                          </blockquote>
                        </div>
                      </div>
                    </div>
                  );
                })}

                {groupedByKey.map((group) => (
                  <div
                    key={`${group.subject}::${group.attribute}`}
                    className="key-group-card"
                  >
                    <div className="section-title-row">
                      <strong>
                        {group.subject} · <code>{group.attribute}</code>
                      </strong>
                      <span className="muted">{group.claims.length} claim(s)</span>
                    </div>
                    <div className="key-group-grid">
                      {group.claims.map((cl) => {
                        const clLinks = linksByClaimId.get(cl.claim_id) || [];
                        return (
                          <div key={cl.claim_id} className="conflict-side">
                            <div className="side-label-row">
                              <span className="muted">{cl.doc_title}</span>
                              <div className="badge-group">
                                <Badge
                                  label={formatAuthorityBadge(cl.authority_tier)}
                                  variant="neutral"
                                />
                                {cl.is_superseded ? (
                                  <Badge label="Older / Superseded" variant="amber" />
                                ) : clLinks.some((l) => l.new_claim_id === cl.claim_id) ? (
                                  <Badge label="Newer" variant="blue" />
                                ) : null}
                              </div>
                            </div>
                            <p className="side-value">
                              {cl.value}
                              {cl.unit ? ` ${cl.unit}` : ""}
                            </p>
                            <p className="muted">{cl.claim_text}</p>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Section 3: Supporting chunks */}
          <div className="tg-card result-section" data-testid="search-chunks-section">
            <h2>Supporting chunks ({result.chunks.length})</h2>
            {result.chunks.length === 0 ? (
              <p className="muted">No supporting chunks returned.</p>
            ) : (
              <div className="chunks-list">
                {result.chunks.map((ch) => (
                  <article key={ch.chunk_id} className="chunk-card">
                    <div className="side-label-row">
                      <strong>
                        {ch.doc_title} (Page {ch.page}
                        {ch.section_title ? ` · ${ch.section_title}` : ""})
                      </strong>
                      <Badge
                        label={`RRF ${ch.fused_score.toFixed(4)}`}
                        variant="neutral"
                      />
                    </div>
                    <p className="chunk-text">{ch.text}</p>
                  </article>
                ))}
              </div>
            )}
          </div>
        </div>
      ) : null}
    </section>
  );
}
