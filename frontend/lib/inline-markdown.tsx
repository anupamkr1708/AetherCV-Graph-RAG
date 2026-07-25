import type { ReactNode } from "react";
import { CitationMarker } from "@/components/evidence/CitationMarker";
import type { EvidenceRecord } from "./types";

/**
 * While a construct like **bold**, `code`, or an unmatched citation bracket
 * is still mid-flight, hide the trailing partial fragment rather than
 * rendering a broken/dangling marker. It reappears the instant the closing
 * marker arrives with the next token. Checks the earliest unresolved
 * position across every marker type, so multiple simultaneously-dangling
 * constructs can't leak a broken fragment past whichever check ran first.
 */
export function stableStreamText(text: string, isStreaming: boolean): string {
  if (!isStreaming) return text;
  let cutIndex = text.length;

  const pairedMarkers = ["**", "`"];
  for (const marker of pairedMarkers) {
    const count = text.split(marker).length - 1;
    if (count % 2 !== 0) {
      cutIndex = Math.min(cutIndex, text.lastIndexOf(marker));
    }
  }

  // A dangling, unclosed ASCII citation bracket, e.g. "...as shown in [1" with no "]" yet.
  const lastOpenAscii = text.lastIndexOf("[");
  const lastCloseAscii = text.lastIndexOf("]");
  if (lastOpenAscii > lastCloseAscii) cutIndex = Math.min(cutIndex, lastOpenAscii);

  // The model's own citation convention: full-width "【Context 1】" brackets.
  const lastOpenCjk = text.lastIndexOf("【");
  const lastCloseCjk = text.lastIndexOf("】");
  if (lastOpenCjk > lastCloseCjk) cutIndex = Math.min(cutIndex, lastOpenCjk);

  return cutIndex < text.length ? text.slice(0, cutIndex) : text;
}

function renderEmphasis(text: string, keyPrefix: string): ReactNode[] {
  const parts: ReactNode[] = [];
  const regex = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let i = 0;
  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) parts.push(text.slice(lastIndex, match.index));
    const token = match[0];
    if (token.startsWith("`")) {
      parts.push(
        <code
          key={`${keyPrefix}-em-${i}`}
          className="rounded bg-surface-card-hover px-1 py-0.5 font-mono text-mono-sm"
        >
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith("**")) {
      parts.push(
        <strong key={`${keyPrefix}-em-${i}`} className="font-semibold text-text-primary">
          {token.slice(2, -2)}
        </strong>
      );
    } else {
      parts.push(
        <em key={`${keyPrefix}-em-${i}`} className="italic">
          {token.slice(1, -1)}
        </em>
      );
    }
    lastIndex = regex.lastIndex;
    i += 1;
  }
  if (lastIndex < text.length) parts.push(text.slice(lastIndex));
  return parts;
}

/**
 * Renders a paragraph of streamed prose, turning citation markers into
 * clickable chips. AetherCV's synthesis model marks citations inline as
 * full-width "【Context 1】" brackets (confirmed against production answer
 * text and backend logs) — a plain ASCII "[1]" is also matched as a
 * fallback in case the synthesis prompt changes convention later.
 * `citationKey` is derived from `turnId` + the citation number alone (not
 * the paragraph index), so every occurrence of the same citation anywhere
 * in an answer resolves to the same evidence card in the context panel.
 */
export function renderAnswerText(
  text: string,
  citations: EvidenceRecord[],
  turnId: string,
  paragraphIndex: number
): ReactNode[] {
  const nodes: ReactNode[] = [];
  const citationRegex = /【\s*Context\s*(\d+)\s*】|\[(\d+)\]/gi;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = citationRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(
        ...renderEmphasis(
          text.slice(lastIndex, match.index),
          `${turnId}-${paragraphIndex}-${lastIndex}`
        )
      );
    }
    const num = parseInt(match[1] ?? match[2], 10);
    const record = citations[num - 1];
    nodes.push(
      <CitationMarker
        key={`${turnId}-${paragraphIndex}-cite-${match.index}`}
        index={num}
        record={record}
        citationKey={`${turnId}-${num}`}
      />
    );
    lastIndex = citationRegex.lastIndex;
  }
  if (lastIndex < text.length) {
    nodes.push(
      ...renderEmphasis(text.slice(lastIndex), `${turnId}-${paragraphIndex}-tail`)
    );
  }
  return nodes;
}
