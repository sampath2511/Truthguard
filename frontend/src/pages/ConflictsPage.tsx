import { useEffect, useState } from "react";
import { fetchConflicts } from "../api";
import { Badge } from "../components/Badge";
import { EmptyState } from "../components/EmptyState";
import { ErrorBox } from "../components/ErrorBox";
import { Spinner } from "../components/Spinner";
import type { ConflictClaimSide, ConflictItem } from "../types";

function orderSides(item: ConflictItem): {
  newer: ConflictClaimSide;
  older: ConflictClaimSide;
} {
  const aDate = item.claim_a.date;
  const bDate = item.claim_b.date;
  if (aDate && bDate && bDate > aDate) {
    return { newer: item.claim_b, older: item.claim_a };
  }
  return { newer: item.claim_a, older: item.claim_b };
}

export function ConflictsPage() {
  const [items, setItems] = useState<ConflictItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    fetchConflicts(controller.signal)
      .then((data) => setItems(data))
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(err instanceof Error ? err.message : "Failed to load conflicts.");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, []);

  return (
    <section className="page-section">
      <div className="page-header">
        <h1>Conflicts &amp; Supersessions</h1>
        <p className="page-subtitle">
          Side-by-side comparison of superseding and conflicting claims across documents.
        </p>
      </div>

      {loading ? <Spinner label="Loading conflicts and supersessions..." /> : null}
      {error ? <ErrorBox message={error} /> : null}

      {!loading && !error && items.length === 0 ? (
        <EmptyState
          title="No supersessions or conflicts detected"
          description="Ingest multiple documents on overlapping subjects to surface links."
        />
      ) : null}

      {!loading && !error && items.length > 0 ? (
        <div className="conflicts-list">
          {items.map((item) => {
            const { newer, older } = orderSides(item);
            const badgeVariant = item.link_type === "conflict" ? "red" : "blue";
            return (
              <article key={item.id} className="tg-card conflict-card">
                <div className="conflict-meta">
                  <div className="badge-group">
                    <Badge label={item.link_type} variant={badgeVariant} />
                    <span className="muted">
                      Subject: <strong>{newer.subject}</strong> · Predicate:{" "}
                      <code>{newer.predicate}</code>
                    </span>
                  </div>
                  <span className="muted">
                    Method: <code>{item.method}</code> · Confidence:{" "}
                    <strong>{(item.confidence * 100).toFixed(0)}%</strong>
                  </span>
                </div>

                <div className="conflict-sides">
                  <div className="conflict-side">
                    <div className="side-label-row">
                      <Badge label="Newer" variant="blue" />
                      <span className="muted">{newer.date || "No date"}</span>
                    </div>
                    <h3>{newer.document_title}</h3>
                    <p className="side-value">Value: {newer.value}</p>
                    <blockquote className="quote-box">{newer.quote}</blockquote>
                  </div>

                  <div className="conflict-side">
                    <div className="side-label-row">
                      <Badge label="Older" variant="neutral" />
                      <span className="muted">{older.date || "No date"}</span>
                    </div>
                    <h3>{older.document_title}</h3>
                    <p className="side-value">Value: {older.value}</p>
                    <blockquote className="quote-box">{older.quote}</blockquote>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      ) : null}
    </section>
  );
}
