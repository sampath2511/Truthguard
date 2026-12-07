export interface HealthResponse {
  status: string;
  database: string;
}

export interface IngestReport {
  doc_id: string | null;
  title: string;
  skipped: boolean;
  chunks: number;
  proposed: number;
  verified: number;
  rejected: number;
  needs_review: number;
  links_created: number;
  pass_rate: number;
}

export interface DocumentItem {
  doc_id: string;
  title: string;
  issuer: string | null;
  doc_type: string | null;
  issue_date: string | null;
  effective_date: string | null;
  version: string | null;
  content_hash: string;
  created_at: string | null;
  claim_count: number;
}

export interface ClaimItem {
  claim_id: string;
  doc_id: string;
  document_title: string;
  claim_text: string;
  subject: string;
  predicate: string;
  value: string;
  qualifiers: Record<string, unknown>;
  quote: string;
  start_char: number;
  end_char: number;
  page: number;
  section_title: string | null;
  verified: boolean;
  needs_review: boolean;
}

export interface SupersessionLinkItem {
  id: string;
  new_claim_id: string;
  old_claim_id: string;
  new_claim_text: string;
  old_claim_text: string;
  new_doc_title: string;
  old_doc_title: string;
  link_type: "supersedes" | "conflict" | string;
  method: string;
  confidence: number;
}

export interface ConflictClaimSide {
  claim_id: string;
  doc_id: string;
  document_title: string;
  date: string | null;
  claim_text: string;
  subject: string;
  predicate: string;
  value: string;
  quote: string;
}

export interface ConflictItem {
  id: string;
  link_type: "supersedes" | "conflict" | string;
  confidence: number;
  method: string;
  claim_a: ConflictClaimSide;
  claim_b: ConflictClaimSide;
}
