import type {
  CheckedAnswer,
  ClaimItem,
  ConflictItem,
  DocumentItem,
  DraftAnswer,
  HealthResponse,
  IngestReport,
  LLMStatusResponse,
  LedgerScopeItem,
  ResolvedAnswer,
  RetrievalResult,
  SupersessionLinkItem,
} from "./types";

const BASE_URL =
  (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/+$/, "") ||
  "http://localhost:8000";

interface ErrorBody {
  detail?: unknown;
  message?: unknown;
}

async function parseErrorMessage(res: Response): Promise<string> {
  const fallback = `Request failed (${res.status} ${res.statusText})`;
  const text = await res.text().catch(() => "");
  if (!text) return fallback;
  try {
    const parsed = JSON.parse(text) as ErrorBody;
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return parsed.detail;
    }
    if (Array.isArray(parsed.detail)) {
      return parsed.detail
        .map((item) =>
          typeof item === "object" && item !== null && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : JSON.stringify(item)
        )
        .join("; ");
    }
    if (typeof parsed.message === "string" && parsed.message.trim()) {
      return parsed.message;
    }
  } catch {
    return text.slice(0, 300);
  }
  return fallback;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, init);
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return (await res.json()) as T;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health", { signal });
}

export function fetchLlmStatus(signal?: AbortSignal): Promise<LLMStatusResponse> {
  return requestJson<LLMStatusResponse>("/llm/status", { signal });
}

export function fetchDocuments(signal?: AbortSignal): Promise<DocumentItem[]> {
  return requestJson<DocumentItem[]>("/documents", { signal });
}

export function fetchClaims(
  params: { doc_id?: string; subject?: string },
  signal?: AbortSignal
): Promise<ClaimItem[]> {
  const search = new URLSearchParams();
  if (params.doc_id) search.set("doc_id", params.doc_id);
  if (params.subject) search.set("subject", params.subject);
  const qs = search.toString();
  return requestJson<ClaimItem[]>(`/claims${qs ? `?${qs}` : ""}`, { signal });
}

export function fetchClaimSupersession(
  claimId: string,
  signal?: AbortSignal
): Promise<SupersessionLinkItem[]> {
  return requestJson<SupersessionLinkItem[]>(
    `/claims/${encodeURIComponent(claimId)}/supersession`,
    { signal }
  );
}

export function fetchConflicts(signal?: AbortSignal): Promise<ConflictItem[]> {
  return requestJson<ConflictItem[]>("/conflicts", { signal });
}

export function fetchLedgerScopes(signal?: AbortSignal): Promise<LedgerScopeItem[]> {
  return requestJson<LedgerScopeItem[]>("/ledger/scopes", { signal });
}

export interface RetrievePayload {
  question: string;
  as_of?: string;
  asker_scope?: string;
  top_k?: number;
}

export function retrieveTruth(
  payload: RetrievePayload,
  signal?: AbortSignal
): Promise<RetrievalResult> {
  return requestJson<RetrievalResult>("/retrieve", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question: payload.question,
      as_of: payload.as_of?.trim() ? payload.as_of.trim() : null,
      asker_scope: payload.asker_scope?.trim() ? payload.asker_scope.trim() : null,
      top_k: payload.top_k ?? 10,
    }),
    signal,
  });
}

export function synthesizeDraft(
  payload: RetrievePayload,
  signal?: AbortSignal
): Promise<DraftAnswer> {
  return requestJson<DraftAnswer>("/synthesize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question: payload.question,
      as_of: payload.as_of?.trim() ? payload.as_of.trim() : null,
      asker_scope: payload.asker_scope?.trim() ? payload.asker_scope.trim() : null,
      top_k: payload.top_k ?? 10,
    }),
    signal,
  });
}

export function askChecked(
  payload: RetrievePayload,
  signal?: AbortSignal
): Promise<CheckedAnswer> {
  return requestJson<CheckedAnswer>("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question: payload.question,
      as_of: payload.as_of?.trim() ? payload.as_of.trim() : null,
      asker_scope: payload.asker_scope?.trim() ? payload.asker_scope.trim() : null,
      top_k: payload.top_k ?? 10,
    }),
    signal,
  });
}

export interface ResolvePayload {
  checked_answer?: CheckedAnswer;
  draft?: DraftAnswer;
  as_of?: string;
  asker_scope?: string;
}

export function resolveAnswer(
  payload: ResolvePayload,
  signal?: AbortSignal
): Promise<ResolvedAnswer> {
  return requestJson<ResolvedAnswer>("/resolve", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      checked_answer: payload.checked_answer ?? null,
      draft: payload.draft ?? null,
      as_of: payload.as_of?.trim() ? payload.as_of.trim() : null,
      asker_scope: payload.asker_scope?.trim() ? payload.asker_scope.trim() : null,
    }),
    signal,
  });
}

export interface IngestPayload {
  file: File;
  title: string;
  issuer: string;
  doc_type: string;
  issue_date: string;
  effective_date: string;
}

export function ingestDocument(
  payload: IngestPayload,
  signal?: AbortSignal
): Promise<IngestReport> {
  const form = new FormData();
  form.append("file", payload.file);
  form.append("title", payload.title);
  if (payload.issuer.trim()) form.append("issuer", payload.issuer.trim());
  if (payload.doc_type.trim()) form.append("doc_type", payload.doc_type.trim());
  if (payload.issue_date.trim()) form.append("issue_date", payload.issue_date.trim());
  if (payload.effective_date.trim()) {
    form.append("effective_date", payload.effective_date.trim());
  }
  return requestJson<IngestReport>("/ingest", {
    method: "POST",
    body: form,
    signal,
  });
}
