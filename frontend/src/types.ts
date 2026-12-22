export interface HealthResponse {
  status: string;
  database: string;
}

export interface LLMInfo {
  provider: string;
  model: string;
  fallback_used: boolean;
  is_free_model?: boolean;
  attempts: number;
  latency_ms?: number | null;
  primary_provider?: string | null;
  primary_model?: string | null;
}

export interface LLMModelStatus {
  provider: string;
  model: string;
  is_primary: boolean;
  key_configured: boolean;
  is_free_model: boolean;
  eligible: boolean;
  verified?: boolean;
  disabled?: boolean;
  disabled_reason?: string | null;
  status?: string;
  skip_reason: string | null;
  circuit_open: boolean;
  open_remaining_seconds: number;
  last_error: string | null;
  last_success_at: string | null;
  catalog_available: boolean | null;
  catalog_is_free: boolean | null;
}

export interface LLMStatusResponse {
  provider_chain: string[];
  allow_free_fallback: boolean;
  circuit_breaker_seconds: number;
  max_attempts_per_model: number;
  gemini_catalog_verified?: boolean;
  gemini_catalog_error?: string | null;
  openrouter_catalog_verified: boolean;
  openrouter_catalog_error: string | null;
  openrouter_suggested_replacements: string[];
  models: LLMModelStatus[];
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
  llm_info?: LLMInfo | null;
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
  raw_attribute?: string | null;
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
  raw_attribute?: string | null;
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

export interface LedgerKeyItem {
  subject: string;
  attribute: string;
  score: number;
  source: string;
}

export interface QueryPlan {
  original_question: string;
  normalized_question: string;
  as_of: string;
  asker_scope: string | null;
  candidate_keys: LedgerKeyItem[];
}

export interface RetrievedClaim {
  claim_id: string;
  claim_text: string;
  subject: string;
  attribute: string;
  value: string;
  unit: string | null;
  scope: string | null;
  scope_unresolved: boolean;
  effective_from: string | null;
  effective_to: string | null;
  authority_tier: number | null;
  status: string;
  review_state: string;
  is_superseded: boolean;
  quote: string;
  start_char: number;
  end_char: number;
  page: number;
  doc_id: string;
  doc_title: string;
  doc_issue_date: string | null;
  fused_score: number;
  matched_by: string[];
}

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  text: string;
  doc_title: string;
  page: number;
  section_title: string | null;
  fused_score: number;
}

export interface LedgerScopeItem {
  scope: string;
  claim_count: number;
}

export interface AnswerClaim {
  answer_claim_id: string;
  statement: string;
  ledger_key: [string, string] | null;
  value: string;
  unit: string | null;
  kind: "fact" | "conflict_note" | "scope_note" | string;
  source_ids: string[];
}

export interface EvidenceRecord {
  claim_id: string;
  text: string;
  subject: string;
  attribute: string;
  value: string;
  unit: string | null;
  scope: string | null;
  doc_title: string;
  page: number;
  quote: string;
  start_char: number;
  end_char: number;
  authority_tier: number | null;
  status: string;
  effective_from: string | null;
  effective_to: string | null;
  effective_window: string;
}

export interface DroppedClaimLog {
  raw_claim: Record<string, unknown>;
  reason: string;
  detail: string;
}

export interface DraftAnswer {
  question: string;
  as_of: string;
  asker_scope: string | null;
  round: number;
  status: "DRAFT" | "NO_EVIDENCE" | string;
  claims: AnswerClaim[];
  abstain_reason: string | null;
  dropped: DroppedClaimLog[];
  evidence: Record<string, EvidenceRecord>;
  model: string;
  provider: string;
  llm_info?: LLMInfo | null;
  created_at: string;
}

export interface RetrievalResult {
  query_plan: QueryPlan;
  claims: RetrievedClaim[];
  chunks: RetrievedChunk[];
  same_key_claims: RetrievedClaim[];
  supersession_links: SupersessionLinkItem[];
  scope_hidden_count: number;
  scope_hidden_scopes: string[];
  mapped_key_filtered_empty: boolean;
  available_scopes_for_keys: string[];
  no_relevant_evidence: boolean;
  debug: {
    claim_keyword_ranks: Record<string, number>;
    claim_vector_ranks: Record<string, number>;
    chunk_keyword_ranks: Record<string, number>;
    chunk_vector_ranks: Record<string, number>;
    timings_ms: Record<string, number>;
  };
}

export type DeckCheckName =
  | "LEDGER_PULL"
  | "NLI"
  | "NUMERIC_DATE"
  | "CITATION"
  | "UNSUPPORTED";

export type CriticFindingCheck = DeckCheckName | "RULE";
export type FindingSeverity = "ERROR" | "WARNING" | "INFO";
export type FindingSourceTag = "code" | "nli" | "llm_counter_query" | "llm_judge";
export type ClaimReviewStatus = "verified" | "warning" | "unresolved" | "failed";
export type CheckedAnswerStatus = "CLEAN" | "WARNINGS" | "UNRESOLVED" | "NO_EVIDENCE";

export interface CriticDetailedFinding {
  check: CriticFindingCheck;
  finding_type: string;
  severity: FindingSeverity;
  source: FindingSourceTag;
  answer_claim_id: string | null;
  ledger_claim_id: string | null;
  message: string;
  detail: Record<string, unknown>;
}

export interface CheckSummaryItem {
  check: DeckCheckName;
  label: string;
  status: "pass" | "warning" | "fail";
  errors: number;
  warnings: number;
  infos: number;
}

export interface ConflictClaimSummary {
  claim_id: string;
  doc_id: string;
  doc_title: string;
  subject: string;
  attribute: string;
  value: string;
  unit: string | null;
  scope: string | null;
  status: string;
  authority_tier: number | null;
  effective_from: string | null;
  effective_to: string | null;
  doc_issue_date: string | null;
  quote: string;
  found_by: string;
  supersession_links: string[];
  classification: "ERROR_CONFLICT" | "INFO_INACTIVE_OR_SCOPED";
  reason: string;
}

export interface BorderlinePairRecord {
  answer_claim_id: string;
  ledger_claim_id: string;
  hypothesis: string;
  premise: string;
  entailment_score: number;
  contradiction_score: number;
  neutral_score: number;
  judge_verdict: "SUPPORTED" | "CONTRADICTED" | "NOT_ENOUGH_INFO" | null;
  judge_quote: string | null;
  quote_verified: boolean | null;
  reason: string;
}

export interface CriticStats {
  nli_pairs: number;
  borderline_pairs: number;
  llm_calls: number;
  llm_calls_by_purpose: Record<string, number>;
  cache_hits: number;
  duration_ms: Record<string, number>;
}

export interface CriticReport {
  round: number;
  passed: boolean;
  findings: CriticDetailedFinding[];
  per_claim_status: Record<string, ClaimReviewStatus>;
  checks: CheckSummaryItem[];
  conflict_set: ConflictClaimSummary[];
  unsupported_claims: string[];
  borderline_cases: BorderlinePairRecord[];
  stats: CriticStats;
}

export interface CriticRoundRecord {
  round: number;
  draft: DraftAnswer;
  report: CriticReport;
}

export interface RemovedClaimRecord {
  claim: AnswerClaim;
  reasons: string[];
  findings: CriticDetailedFinding[];
}

export type ReasonCode =
  | "NOT_APPROVED"
  | "NOT_YET_IN_FORCE"
  | "EXPIRED"
  | "SCOPE_MISMATCH"
  | "SUPERSEDED"
  | "LOWER_AUTHORITY"
  | "OLDER_SAME_TIER";

export type RuleName =
  | "STATUS"
  | "DATE"
  | "SCOPE"
  | "SUPERSESSION"
  | "AUTHORITY"
  | "RECENCY";

export type ResolutionOutcome =
  | "RESOLVED"
  | "NEEDS_REVIEW"
  | "NO_APPLICABLE_CLAIM"
  | "SCOPE_UNRESOLVED";

export type OverallResolutionStatus =
  | "RESOLVED"
  | "PARTIAL"
  | "NEEDS_REVIEW"
  | "NO_EVIDENCE";

export interface ResolverCandidate {
  claim_id: string;
  claim_text: string;
  subject: string;
  attribute: string;
  value: string;
  unit: string | null;
  scope: string | null;
  authority_tier: number | null;
  effective_from: string | null;
  effective_to: string | null;
  status: string;
  review_state: string;
  doc_id: string;
  doc_title: string;
  doc_type: string | null;
  doc_effective_date: string | null;
  doc_issue_date: string | null;
  quote: string;
}

export interface Elimination {
  claim_id: string;
  value: string | null;
  unit: string | null;
  doc_title: string;
  authority_tier: number | null;
  reason_code: ReasonCode;
  rule: RuleName;
  message: string;
  beaten_by: string | null;
  beaten_by_doc_title: string | null;
}

export interface DisagreeingLowerTier {
  candidate: ResolverCandidate;
  reason: string;
}

export interface RuleStep {
  rule: RuleName;
  candidates_before: number;
  candidates_after: number;
  eliminated_count: number;
  note: string;
}

export interface FinalResolvedClaim {
  ledger_key: [string, string];
  statement: string;
  value: string;
  unit: string | null;
  source_claim_id: string;
  doc_id: string;
  doc_title: string;
  authority_tier: number | null;
  scope: string | null;
  explanation: string;
}

export interface Resolution {
  ledger_key: [string, string];
  outcome: ResolutionOutcome;
  winner: ResolverCandidate | null;
  corroborating: ResolverCandidate[];
  remaining_candidates: ResolverCandidate[];
  scope_options: string[];
  eliminated: Elimination[];
  disagreeing_lower_tier: DisagreeingLowerTier[];
  rule_trail: RuleStep[];
  explanation: string;
  needs_review_reason: string | null;
}

export interface ResolvedAnswer {
  run_id: string | null;
  question: string;
  as_of: string;
  asker_scope: string | null;
  resolutions: Resolution[];
  final_claims: FinalResolvedClaim[];
  unresolved_keys: Array<[string, string]>;
  checked_answer_status: CheckedAnswerStatus;
  critic_unresolved_findings: CriticDetailedFinding[];
  overall_status: OverallResolutionStatus;
  timings: Record<string, number>;
  created_at: string;
}

export interface CheckedAnswer {
  run_id: string | null;
  question: string;
  as_of: string;
  asker_scope: string | null;
  final_draft: DraftAnswer;
  rounds: CriticRoundRecord[];
  unresolved_findings: CriticDetailedFinding[];
  removed_claims: RemovedClaimRecord[];
  status: CheckedAnswerStatus;
  per_claim_status: Record<string, ClaimReviewStatus>;
  conflict_set: ConflictClaimSummary[];
  borderline_cases: BorderlinePairRecord[];
  query_plan_keys?: Array<[string, string]>;
  stats: CriticStats;
  llm_info?: LLMInfo | null;
  resolution?: ResolvedAnswer | null;
  resolver_warning?: string | null;
  created_at: string;
}
