import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { fetchDocuments } from "../api";
import { Badge } from "../components/Badge";
import { EmptyState } from "../components/EmptyState";
import { ErrorBox } from "../components/ErrorBox";
import { Spinner } from "../components/Spinner";
import { Table } from "../components/Table";
import type { Column } from "../components/Table";
import type { DocumentItem } from "../types";

export function DocumentsPage() {
  const navigate = useNavigate();
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    fetchDocuments(controller.signal)
      .then((data) => {
        setDocs(data);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setError(err instanceof Error ? err.message : "Failed to load documents.");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });

    return () => controller.abort();
  }, []);

  const columns: Column<DocumentItem>[] = [
    {
      key: "title",
      header: "Title",
      render: (d) => <strong>{d.title}</strong>,
    },
    {
      key: "issuer",
      header: "Issuer",
      render: (d) => d.issuer || "—",
    },
    {
      key: "doc_type",
      header: "Type",
      render: (d) =>
        d.doc_type ? <Badge label={d.doc_type} variant="neutral" /> : "—",
    },
    {
      key: "issue_date",
      header: "Issue Date",
      render: (d) => d.issue_date || "—",
    },
    {
      key: "effective_date",
      header: "Effective Date",
      render: (d) => d.effective_date || "—",
    },
    {
      key: "claim_count",
      header: "Claims",
      render: (d) => <Badge label={String(d.claim_count)} variant="blue" />,
    },
  ];

  return (
    <section className="page-section">
      <div className="page-header">
        <h1>Documents</h1>
        <p className="page-subtitle">
          Click any document row to inspect its verified claims.
        </p>
      </div>

      {loading ? <Spinner label="Loading documents..." /> : null}
      {error ? <ErrorBox message={error} /> : null}

      {!loading && !error && docs.length === 0 ? (
        <EmptyState
          title="No documents ingested yet"
          description="Upload a document on the Upload page to populate the Truth Ledger."
        />
      ) : null}

      {!loading && !error && docs.length > 0 ? (
        <div className="tg-card">
          <Table
            columns={columns}
            rows={docs}
            rowKey={(d) => d.doc_id}
            onRowClick={(d) => navigate(`/claims?doc_id=${encodeURIComponent(d.doc_id)}`)}
          />
        </div>
      ) : null}
    </section>
  );
}
