import type {
  ChatRequest,
  ChatResponse,
  ConversationOut,
  HTTPValidationError,
  MessageOut,
  Token,
  UserCreate,
  UserLogin,
} from "./types";

/**
 * The frontend deploys independently of the backend and only ever talks to
 * the /auth, /chat, and /usage routes documented in the OpenAPI contract.
 * No admin, cache, or platform-internal endpoint is called from here.
 */
const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/+$/, "") ?? "";

export class ApiError extends Error {
  status: number;
  detail?: HTTPValidationError["detail"];

  constructor(status: number, message: string, detail?: HTTPValidationError["detail"]) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

function assertBaseUrl() {
  if (!API_BASE_URL) {
    throw new ApiError(
      0,
      "NEXT_PUBLIC_API_BASE_URL is not configured. Set it in .env.local to point at your AetherCV backend."
    );
  }
}

async function request<T>(
  path: string,
  options: RequestInit & { auth?: string | null } = {}
): Promise<T> {
  assertBaseUrl();
  const { auth, headers, ...rest } = options;

  const finalHeaders: Record<string, string> = {
    "Content-Type": "application/json",
    ...(headers as Record<string, string> | undefined),
  };
  if (auth) {
    finalHeaders["Authorization"] = `Bearer ${auth}`;
  }

  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...rest,
    headers: finalHeaders,
  });

  if (res.status === 204) {
    return undefined as T;
  }

  let body: unknown = null;
  const text = await res.text();
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = text;
    }
  }

  if (!res.ok) {
    if (res.status === 422 && body && typeof body === "object" && "detail" in body) {
      const detail = (body as HTTPValidationError).detail;
      const message = detail?.[0]?.msg ?? "The request could not be validated.";
      throw new ApiError(422, message, detail);
    }
    const message =
      (body && typeof body === "object" && "detail" in body
        ? String((body as { detail?: unknown }).detail)
        : undefined) ?? res.statusText ?? "Something went wrong.";
    throw new ApiError(res.status, message);
  }

  return body as T;
}

export const api = {
  baseUrl: API_BASE_URL,

  auth: {
    signup: (payload: UserCreate) =>
      request<Token>("/auth/signup", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    login: (payload: UserLogin) =>
      request<Token>("/auth/login", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
  },

  chat: {
    send: (token: string, payload: ChatRequest) =>
      request<ChatResponse>("/chat/", {
        method: "POST",
        auth: token,
        body: JSON.stringify(payload),
      }),
    listConversations: (token: string) =>
      request<ConversationOut[]>("/chat/conversations", {
        method: "GET",
        auth: token,
      }),
    getConversation: (token: string, conversationId: string) =>
      request<MessageOut[]>(`/chat/conversation/${conversationId}`, {
        method: "GET",
        auth: token,
      }),
    deleteConversation: (token: string, conversationId: string) =>
      request<void>(`/chat/conversation/${conversationId}`, {
        method: "DELETE",
        auth: token,
      }),
    /**
     * Builds the URL for GET /chat/stream. The contract requires the bearer
     * token as a query parameter for this one endpoint (it's the only way an
     * EventSource-style connection can authenticate) — flagged as a
     * minimized-exposure tradeoff, not a pattern reused anywhere else.
     */
    streamUrl: (token: string, query: string, conversationId?: string) => {
      assertBaseUrl();
      const params = new URLSearchParams({ q: query, token });
      if (conversationId) params.set("conversation_id", conversationId);
      return `${API_BASE_URL}/chat/stream?${params.toString()}`;
    },
  },

  usage: {
    me: (token: string) =>
      request<Record<string, unknown>>("/usage/me", {
        method: "GET",
        auth: token,
      }),
  },
};
