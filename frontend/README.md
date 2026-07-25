# AetherCV — Frontend

An autonomous, evidence-grounded research workspace for computer vision literature.
Built with Next.js 15 (App Router), React 19, TypeScript, and Tailwind CSS, against the
attached ArXiv Vision RAG Agent OpenAPI contract.

Built by **Anupam Kumar**.

## Getting started

```bash
npm install
cp .env.example .env.local   # then edit .env.local with your real backend URL
npm run dev
```

Open http://localhost:3000. The public landing page is unauthenticated; sign up or log in
to reach the research workspace at `/research`.

### Environment

Only one variable is required:

```
NEXT_PUBLIC_API_BASE_URL=https://your-backend-domain.example.com
```

This must point at a running instance of the backend described by the OpenAPI contract
(`/auth`, `/chat`, `/usage` routes). A placeholder (`http://localhost:8000`) ships in
`.env.local` — replace it before running against a real backend.

## What's implemented

- **Public landing page** (`/`) — hero with a live, hoverable example answer, a Graph-RAG
  explainer, evidence-verification explainer, workflow section, feature grid, use cases,
  a clearly-labeled testimonial placeholder, FAQ, an honest pricing placeholder, and a
  final CTA. No fabricated corpus size, user counts, or testimonials appear anywhere.
- **Auth** (`/login`, `/signup`) — calls `POST /auth/login` and `POST /auth/signup`
  exactly as specified; the returned bearer token is stored client-side and attached to
  every subsequent request.
- **Research workspace** (`/research`, `/research/:threadId`) — three-column shell
  (thread list, reading surface, context panel) with a streaming composer, an
  answer rendered as a typeset document (eyebrow, title, body, insight pull-quotes,
  follow-up chips, colophon), and the signature citation-thread reveal micro-interaction.
- **Paper Explorer** (`/research/:threadId/papers`) — a card grid plus a client-built
  "papers that appeared together" relationship view, explicitly labeled as a local
  approximation rather than a rendering of backend retrieval internals.
- **History, Collections, Usage, Settings** — History and Usage are backed by the real
  `/chat/conversations` and `/usage/me` endpoints; Collections is a device-local,
  clearly-labeled feature (see below) with no backing endpoint.
- **Command palette** (`Cmd/Ctrl+K`), keyboard shortcuts, Reading Mode, and Focus Mode.

## Decisions worth knowing about

- **No conversation rename.** The OpenAPI contract exposes `GET/DELETE
  /chat/conversation/{id}` and `GET /chat/conversations`, but no rename/update
  endpoint. Renaming was intentionally left out rather than faked as a local-only
  feature, since a thread's title is fundamentally server-owned data — inventing a
  client-side alias for it would risk looking synced when it isn't. Delete is fully
  wired up.
- **Streaming is parsed defensively.** `GET /chat/stream`'s response schema is
  untyped in the contract. `lib/useResearchThread.ts` reads the stream chunk by
  chunk, tries to `JSON.parse` each line (also stripping an `SSE`-style `data:`
  prefix if present), and looks for a handful of plausible fields (`token` /
  `delta` / `text` / `content` for incremental text, `answer` / `citations` /
  `confidence` / etc. for settled fields). Anything that isn't parseable JSON is
  still shown, as a literal text token, rather than dropped. Adjust the field names
  in `parseChunk` to match your backend's actual stream format if it differs.
- **The stream token is a query parameter** (`?q=&token=&conversation_id=`),
  matching the contract exactly. This is flagged in the code as a
  minimized-exposure tradeoff, not a pattern reused anywhere else in the app.
- **Collections is local-only by design** — there's no backing endpoint in the
  contract, so it's implemented as a single swappable repository
  (`lib/collections.ts`) behind a hook, labeled as device-local everywhere it
  appears in the UI. If a real endpoint ships later, only that file needs to change.
- **Citation numbering convention.** Inline citation markers are parsed from
  `[1]`, `[2]`, … tokens in the streamed answer text, mapped 1-indexed into the
  `citations` array returned by the backend. If your backend uses a different
  convention for marking citations inline, update `lib/inline-markdown.tsx`.
- **No admin/platform data is ever fetched or rendered.** `/admin/stats`,
  `/cache/stats`, and the other untagged/legacy endpoints in the OpenAPI document
  are intentionally unused — the frontend only ever calls `/auth`, `/chat`, and
  `/usage`, per the product's own constraint that no infrastructure or platform
  signal should reach the authenticated UI.
- **No fabricated numbers anywhere.** The FAQ, feature grid, and every other
  section deliberately avoid stating a specific paper count, user count, or
  similar figure that the API doesn't actually provide.

## Project structure

```
app/                     Routes (App Router)
  page.tsx               Public landing page
  login/, signup/        Auth
  research/               Workspace shell + thread + Paper Explorer
  (app)/history|collections|usage|settings
components/
  landing/               Landing page sections
  workspace/              Research workspace UI
  evidence/               Shared evidence card, citation marker, preview modal
  ui/                     Button, Badge, Dialog, Toast, Skeleton
  auth/                   Auth form shell + field
  app/                    App-wide nav rail, auth guard
lib/
  api.ts                  Typed client for /auth, /chat, /usage
  types.ts                Types mirroring the OpenAPI schemas exactly
  useResearchThread.ts    Streaming state + defensive incremental parser
  thread-context.tsx      Per-thread state shared across the workspace shell
  citation-reveal-context.tsx   The citation-thread reveal micro-interaction
  collections.ts          Local-only Collections repository
  auth-context.tsx, ui-store.tsx   Session and UI preference state
```

## Notes

- Built with Tailwind CSS 3 and hand-built primitives rather than a full
  shadcn/ui install, to keep the dependency surface small; the component
  boundaries (`Button`, `Dialog`, `Badge`, etc.) are drop-in compatible if you'd
  rather swap in shadcn/ui components later.
- `npm run build` has been verified to compile cleanly against this codebase.
