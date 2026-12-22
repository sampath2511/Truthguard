import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent, FormEvent } from "react";
import { ingestDocument } from "../api";
import { Badge } from "../components/Badge";
import { ErrorBox } from "../components/ErrorBox";
import { Spinner } from "../components/Spinner";
import type { IngestReport } from "../types";

const ALLOWED_EXTENSIONS = [".pdf", ".docx", ".txt"];

function hasAllowedExtension(filename: string): boolean {
  const lower = filename.toLowerCase();
  return ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function stripExtension(filename: string): string {
  const idx = filename.lastIndexOf(".");
  return idx > 0 ? filename.slice(0, idx) : filename;
}

export function UploadPage() {
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [issuer, setIssuer] = useState("");
  const [docType, setDocType] = useState("circular");
  const [issueDate, setIssueDate] = useState("");
  const [effectiveDate, setEffectiveDate] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<IngestReport | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  function applySelectedFile(selected: File | null) {
    if (!selected) return;
    setError(null);
    setReport(null);
    if (!hasAllowedExtension(selected.name)) {
      setFile(null);
      setError("Unsupported file type. Please select a .pdf, .docx, or .txt file.");
      return;
    }
    setFile(selected);
    setTitle((prev) => (prev.trim() ? prev : stripExtension(selected.name)));
  }

  function handleFileInput(e: ChangeEvent<HTMLInputElement>) {
    const selected = e.target.files?.[0] ?? null;
    applySelectedFile(selected);
  }

  function handleDrop(e: DragEvent<HTMLLabelElement>) {
    e.preventDefault();
    setIsDragging(false);
    const dropped = e.dataTransfer.files?.[0] ?? null;
    applySelectedFile(dropped);
  }

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);
    setReport(null);

    if (!file) {
      setError("Please select a .pdf, .docx, or .txt file to ingest.");
      return;
    }
    if (!hasAllowedExtension(file.name)) {
      setError("Unsupported file type. Only .pdf, .docx, and .txt are allowed.");
      return;
    }
    if (!title.trim()) {
      setError("Title is required.");
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setSubmitting(true);
    try {
      const result = await ingestDocument(
        {
          file,
          title: title.trim(),
          issuer,
          doc_type: docType,
          issue_date: issueDate,
          effective_date: effectiveDate,
        },
        controller.signal
      );
      setReport(result);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setError(err instanceof Error ? err.message : "Failed to ingest document.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <section className="page-section">
      <div className="page-header">
        <h1>Ingest Document</h1>
        <p className="page-subtitle">
          Upload a policy PDF, DOCX, or TXT file. Claims are proposed by the LLM and
          deterministically verified before entering the Truth Ledger.
        </p>
      </div>

      <form className="tg-card tg-form" onSubmit={handleSubmit} noValidate>
        <label
          className={`dropzone ${isDragging ? "dropzone-active" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
        >
          <input
            type="file"
            accept=".pdf,.docx,.txt"
            onChange={handleFileInput}
            className="sr-only"
          />
          <div className="dropzone-content">
            <strong>{file ? file.name : "Drop a file here or click to browse"}</strong>
            <span className="muted">Accepted formats: .pdf, .docx, .txt</span>
          </div>
        </label>

        <div className="form-grid">
          <div className="form-field">
            <label htmlFor="doc-title">Title *</label>
            <input
              id="doc-title"
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g. Attendance Circular 2024"
              required
            />
          </div>

          <div className="form-field">
            <label htmlFor="doc-issuer">Issuer</label>
            <input
              id="doc-issuer"
              type="text"
              value={issuer}
              onChange={(e) => setIssuer(e.target.value)}
              placeholder="e.g. Academic Office"
            />
          </div>

          <div className="form-field">
            <label htmlFor="doc-type">Document Type</label>
            <select
              id="doc-type"
              value={docType}
              onChange={(e) => setDocType(e.target.value)}
            >
              <option value="circular">circular</option>
              <option value="policy">policy</option>
              <option value="amendment">amendment</option>
              <option value="notice">notice</option>
              <option value="faq">faq</option>
              <option value="email">email</option>
              <option value="other">other</option>
            </select>
          </div>

          <div className="form-field">
            <label htmlFor="issue-date">Issue Date</label>
            <input
              id="issue-date"
              type="date"
              value={issueDate}
              onChange={(e) => setIssueDate(e.target.value)}
            />
          </div>

          <div className="form-field">
            <label htmlFor="effective-date">Effective Date</label>
            <input
              id="effective-date"
              type="date"
              value={effectiveDate}
              onChange={(e) => setEffectiveDate(e.target.value)}
            />
          </div>
        </div>

        <div className="form-actions">
          <button type="submit" className="btn-primary" disabled={submitting}>
            {submitting ? "Ingesting..." : "Ingest Document"}
          </button>
          {submitting ? <Spinner label="Extracting and verifying claims..." /> : null}
        </div>
      </form>

      {error ? <ErrorBox message={error} /> : null}

      {report ? (
        <div className="tg-card report-card" data-testid="ingest-report">
          <div className="report-header">
            <h2>{report.title}</h2>
            {report.skipped ? (
              <Badge label="skipped (already ingested)" variant="amber" />
            ) : (
              <Badge label="ingested" variant="green" />
            )}
          </div>

          {report.skipped ? (
            <p className="muted">
              This document matches an existing content hash and was skipped (already
              ingested).
            </p>
          ) : null}

          <div className="stats-grid">
            <div className="stat-item">
              <span className="stat-label">Chunks</span>
              <span className="stat-value">{report.chunks}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Proposed</span>
              <span className="stat-value">{report.proposed}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Verified</span>
              <span className="stat-value">{report.verified}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Rejected</span>
              <span className="stat-value">{report.rejected}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Needs Review</span>
              <span className="stat-value">{report.needs_review}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Links Created</span>
              <span className="stat-value">{report.links_created}</span>
            </div>
            <div className="stat-item">
              <span className="stat-label">Pass Rate</span>
              <span className="stat-value">{(report.pass_rate * 100).toFixed(1)}%</span>
            </div>
          </div>
        </div>
      ) : null}
    </section>
  );
}
