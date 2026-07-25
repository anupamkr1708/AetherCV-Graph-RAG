/**
 * Types mirroring the ArXiv Vision RAG Agent OpenAPI contract.
 * Only fields present in the schema are modeled — nothing invented.
 */

export interface Token {
  access_token: string;
  token_type: string; // default "bearer"
}

export interface UserCreate {
  email: string;
  password: string; // 8–128 chars
}

export interface UserLogin {
  email: string;
  password: string;
}

export interface ChatRequest {
  conversation_id?: string | null;
  query: string;
}

/**
 * Citations, recommended_papers, and sources are declared as open objects
 * (`additionalProperties: true`) in the contract — their exact shape is not
 * guaranteed. EvidenceRecord models this honestly: known likely keys are
 * optional, everything else passes through untyped, and the UI never
 * fabricates a value for a field that isn't present.
 */
export interface EvidenceRecord {
  id?: string;
  paper_id?: string;
  arxiv_id?: string;
  title?: string;
  authors?: string | string[];
  year?: number | string;
  abstract?: string;
  excerpt?: string;
  snippet?: string;
  /** The supporting passage on a citation record, as emitted by chat/stream.py's `citations` event. */
  context?: string;
  url?: string;
  score?: number;
  relevance?: number;
  /** Relevance score on a recommended-paper record, as emitted by chat/stream.py's `papers` event. */
  relevance_score?: number;
  confidence?: number;
  claim?: string;
  supports?: string;
  rationale?: string;
  /** Rationale on a recommended-paper record, as emitted by chat/stream.py's `papers` event. */
  reason?: string;
  venue?: string;
  date?: string;
  [key: string]: unknown;
}

export interface ChatResponse {
  conversation_id: string;
  answer: string;
  confidence: number;
  sources: EvidenceRecord[];
  mode: string;
  is_grounded: boolean;
  latency: number;
  insights: string[];
  recommended_papers: EvidenceRecord[];
  citations: EvidenceRecord[];
  follow_ups: string[];
}

export interface ConversationOut {
  id: string;
  title: string | null;
  created_at: string;
}

export interface MessageOut {
  id: string;
  role: string;
  content: string;
  created_at: string;
}

export interface ValidationErrorItem {
  loc: (string | number)[];
  msg: string;
  type: string;
}

export interface HTTPValidationError {
  detail: ValidationErrorItem[];
}

/** A thread turn as rendered in the workspace — one question, one answer document. */
export interface ThreadTurn {
  id: string;
  query: string;
  createdAt: string;
  status: "streaming" | "settled" | "partial" | "error";
  answer: string;
  confidence?: number;
  mode?: string;
  isGrounded?: boolean;
  latency?: number;
  insights: string[];
  recommendedPapers: EvidenceRecord[];
  citations: EvidenceRecord[];
  followUps: string[];
  errorMessage?: string;
}
