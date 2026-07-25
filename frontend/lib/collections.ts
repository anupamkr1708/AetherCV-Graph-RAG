"use client";

import { useCallback, useEffect, useState } from "react";
import type { EvidenceRecord } from "./types";

/**
 * Collections has no backing endpoint in the OpenAPI contract — it is a
 * clearly device-local feature. This module is the single swappable
 * repository behind it: if a real `/collections` API ever ships, only this
 * file changes, not the screens that use `useCollections`.
 */

export interface SavedPaper {
  key: string; // stable id derived from the evidence record
  savedAt: string;
  record: EvidenceRecord;
}

const STORAGE_KEY = "aethercv.collections";

function recordKey(record: EvidenceRecord): string {
  return (
    record.paper_id ||
    record.arxiv_id ||
    record.id ||
    record.url ||
    record.title ||
    JSON.stringify(record)
  ).toString();
}

function readAll(): SavedPaper[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as SavedPaper[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeAll(items: SavedPaper[]) {
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(items));
}

export const collectionsRepository = {
  list(): SavedPaper[] {
    return readAll().sort((a, b) => (a.savedAt < b.savedAt ? 1 : -1));
  },
  isSaved(record: EvidenceRecord): boolean {
    const key = recordKey(record);
    return readAll().some((item) => item.key === key);
  },
  save(record: EvidenceRecord): SavedPaper[] {
    const key = recordKey(record);
    const existing = readAll();
    if (existing.some((item) => item.key === key)) return existing;
    const next: SavedPaper[] = [
      ...existing,
      { key, savedAt: new Date().toISOString(), record },
    ];
    writeAll(next);
    return next;
  },
  remove(key: string): SavedPaper[] {
    const next = readAll().filter((item) => item.key !== key);
    writeAll(next);
    return next;
  },
};

export function useCollections() {
  const [items, setItems] = useState<SavedPaper[]>([]);

  useEffect(() => {
    setItems(collectionsRepository.list());
  }, []);

  const save = useCallback((record: EvidenceRecord) => {
    setItems(collectionsRepository.save(record));
  }, []);

  const remove = useCallback((key: string) => {
    setItems(collectionsRepository.remove(key));
  }, []);

  const isSaved = useCallback(
    (record: EvidenceRecord) => items.some((item) => item.key === recordKey(record)),
    [items]
  );

  return { items, save, remove, isSaved };
}

export { recordKey };
