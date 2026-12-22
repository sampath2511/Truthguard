import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { fetchClaims, fetchClaimSupersession, fetchDocuments } from "../api";
import { Badge } from "../components/Badge";
import { EmptyState } from "../components/EmptyState";
import { ErrorBox } from "../components/ErrorBox";
import { Spinner } from "../components/Spinner";
import { Table } from "../components/Table";
import type { Column } from "../components/Table";
import type { ClaimItem, DocumentItem, SupersessionLinkItem } from "../types";

export function ClaimsPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialDocId = searchParams.get("doc_id") || "";
  const requestedClaimId = searchParams.get("claim_id") || "";

  const [docId, setDocId] = useState(initialDocId);
  const [subjectInput, setSubjectInput] = useState("");
  const [debouncedSubject, setDebouncedSubject] = useState("");

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [claims, setClaims] = useState<ClaimItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedClaim, setSelectedClaim] = useState<ClaimItem | null>(null);
  const [links, setLinks] = useState<SupersessionLinkItem[]>([]);
  const [linksLoading, setLinksLoading] = useState(false);
  const [linksError, setLinksError] = useState<string | null>(null);

  // Sync URL ?doc_id= changes into state
  useEffect(() => {
    setDocId(searchParams.get("doc_id") || "");
  }, [searchParams]);

  // Debounce subject filter by 300ms
  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedSubject(subjectInput.trim());
    }, 300);
    return () => window.clearTimeout(timer);
  }, [subjectInput]);

  // Fetch document dropdown options once
  useEffect(() => {
    const controller = new AbortController();
    fetchDocuments(controller.signal)
      .then((data) => setDocuments(data))
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        // Non-fatal for dropdown; main claims fetch handles primary error state
      });
    return () => controller.abort();
  }, []);

  // Fetch filtered claims
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    fetchClaims(
      {
        doc_id: docId || undefined,
        subject: debouncedSubject || undefined,
      },
      controller.signal
    )
      .then((data) => {
        setClaims(data);
        setSelectedClaim((prev) => {
          if (requestedClaimId) {
            const matched = data.find((c) => c.claim_id === requestedClaimId);
            if (matched) return matched;
          }
          return prev && data.some((c) => c.claim_id === prev.claim_id) ? prev : null;
        });
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(err instanceof Error ? err.message : "Failed to load claims.");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, [docId, debouncedSubject]);

  // Fetch supersession links when a claim row is selected
  useEffect(() => {
    if (!selectedClaim) {
      setLinks([]);
      setLinksError(null);
      return;
    }

    const controller = new AbortController();
    setLinksLoading(true);
    setLinksError(null);

    fetchClaimSupersession(selectedClaim.claim_id, controller.signal)
      .then((data) => setLinks(data))
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setLinksError(
          err instanceof Error ? err.message : "Failed to load supersession links."
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLinksLoading(false);
        }
      });

    return () => controller.abort();
  }, [selectedClaim]);

  function handleDocChange(nextDocId: string) {
    setDocId(nextDocId);
    if (nextDocId) {
      setSearchParams({ doc_id: nextDocId });
    } else {
      setSearchParams({});
    }
  }

  const columns: Column<ClaimItem>[] = [
    {
      key: "claim_text",
      header: "Claim",
      render: (c) => <span>{c.claim_text}</span>,
    },
    {
      key: "subject",
      header: "Subject",
      render: (c) => c.subject,
    },
    {
      key: "predicate",
      header: "Predicate",
      render: (c) => <code>{c.predicate}</code>,
    },
    {
      key: "value",
      header: "Value",
      render: (c) => <strong>{c.value}</strong>,
    },
    {
      key: "document_title",
      header: "Document",
      render: (c) => c.document_title,
    },
    {
      key: "page",
      header: "Page",
      render: (c) => String(c.page),
    },
    {
      key: "status",
      header: "Status",
      render: (c) => (
        <div className="badge-group">
          {c.verified ? <Badge label="verified" variant="green" /> : null}
          {c.needs_review ? <Badge label="needs_review" variant="amber" /> : null}
        </div>
      ),
    },
  ];

  return (
    <section className="page-section">
      <div className="page-header">
        <h1>Verified Claims</h1>
        <p className="page-subtitle">
          Filter claims by document or subject. Click any row to inspect its exact
          character-offset quote and supersession links.
        </p>
      </div>

      <div className="tg-card filters-bar">
        <div className="form-field">
          <label htmlFor="filter-doc">Document</label>
          <select
            id="filter-doc"
            value={docId}
            onChange={(e) => handleDocChange(e.target.value)}
          >
            <option value="">All Documents</option>
            {documents.map((d) => (
              <option key={d.doc_id} value={d.doc_id}>
                {d.title}
              </option>
            ))}
          </select>
        </div>

        <div className="form-field">
          <label htmlFor="filter-subject">Subject</label>
          <input
            id="filter-subject"
            type="text"
            value={subjectInput}
            onChange={(e) => setSubjectInput(e.target.value)}
            placeholder="Filter by subject (e.g. UG students)"
          />
        </div>
      </div>

      {loading ? <Spinner label="Loading claims..." /> : null}
      {error ? <ErrorBox message={error} /> : null}

      {!loading && !error && claims.length === 0 ? (
        <EmptyState
          title="No matching claims found"
          description="Try clearing your filters or ingesting a document."
        />
      ) : null}

      {!loading && !error && claims.length > 0 ? (
        <div className={selectedClaim ? "claims-split" : ""}>
          <div className="tg-card">
            <Table
              columns={columns}
              rows={claims}
              rowKey={(c) => c.claim_id}
              selectedKey={selectedClaim?.claim_id}
              onRowClick={(c) => setSelectedClaim(c)}
            />
          </div>

          {selectedClaim ? (
            <aside className="tg-card side-panel" aria-label="Claim details">
              <div className="side-panel-header">
                <h2>Claim Provenance</h2>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => setSelectedClaim(null)}
                >
                  Close
                </button>
              </div>

              <div className="detail-block">
                <span className="detail-label">Document</span>
                <p>
                  {selectedClaim.document_title} (Page {selectedClaim.page}
                  {selectedClaim.section_title
                    ? `, ${selectedClaim.section_title}`
                    : ""}
                  )
                </p>
              </div>

              <div className="detail-block">
                <span className="detail-label">
                  Source Quote (chars {selectedClaim.start_char}–{selectedClaim.end_char})
                </span>
                <blockquote className="quote-box">{selectedClaim.quote}</blockquote>
              </div>

              <div className="detail-block">
                <span className="detail-label">Qualifiers</span>
                <pre className="json-box">
                  {JSON.stringify(selectedClaim.qualifiers, null, 2)}
                </pre>
              </div>

              <div className="detail-block">
                <span className="detail-label">Supersession / Conflict Links</span>
                {linksLoading ? <Spinner label="Loading links..." /> : null}
                {linksError ? <ErrorBox message={linksError} /> : null}
                {!linksLoading && !linksError && links.length === 0 ? (
                  <p className="muted">No supersession or conflict links for this claim.</p>
                ) : null}
                {!linksLoading && !linksError && links.length > 0 ? (
                  <ul className="links-list">
                    {links.map((lnk) => (
                      <li key={lnk.id} className="link-item">
                        <div className="badge-group">
                          <Badge
                            label={lnk.link_type}
                            variant={lnk.link_type === "conflict" ? "red" : "blue"}
                          />
                          <span className="muted">
                            {lnk.method} ({(lnk.confidence * 100).toFixed(0)}%)
                          </span>
                        </div>
                        <p className="link-desc">
                          <strong>{lnk.new_doc_title}:</strong> {lnk.new_claim_text}
                        </p>
                        <p className="link-desc muted">
                          <strong>vs {lnk.old_doc_title}:</strong> {lnk.old_claim_text}
                        </p>
                      </li>
                    ))}
                  </ul>
                ) : null}
              </div>
            </aside>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
