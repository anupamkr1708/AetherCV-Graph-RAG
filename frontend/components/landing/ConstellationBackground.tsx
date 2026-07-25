"use client";

import { useEffect, useRef } from "react";

const NODES = [
  { x: 80, y: 90, r: 2.4 },
  { x: 260, y: 40, r: 1.8 },
  { x: 420, y: 130, r: 2.2 },
  { x: 180, y: 220, r: 1.6 },
  { x: 560, y: 60, r: 2 },
  { x: 640, y: 210, r: 1.8 },
  { x: 340, y: 260, r: 2.4 },
  { x: 100, y: 300, r: 1.6 },
  { x: 500, y: 300, r: 2 },
  { x: 720, y: 130, r: 1.8 },
];

const EDGES: [number, number][] = [
  [0, 1],
  [1, 2],
  [2, 4],
  [1, 3],
  [3, 6],
  [4, 5],
  [5, 9],
  [6, 7],
  [6, 8],
  [2, 9],
  [4, 9],
];

export function ConstellationBackground() {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    function onMove(e: MouseEvent) {
      const { innerWidth, innerHeight } = window;
      const dx = (e.clientX / innerWidth - 0.5) * 14;
      const dy = (e.clientY / innerHeight - 0.5) * 10;
      if (el) el.style.transform = `translate(${dx}px, ${dy}px)`;
    }
    window.addEventListener("mousemove", onMove);
    return () => window.removeEventListener("mousemove", onMove);
  }, []);

  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden">
      <div className="absolute left-1/2 top-0 h-[640px] w-[900px] -translate-x-1/2 opacity-[0.16] transition-transform duration-500 ease-out animate-drift" ref={ref}>
        <svg viewBox="0 0 800 360" className="h-full w-full" aria-hidden="true">
          <defs>
            <linearGradient id="hero-edge" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor="#4A3FCF" />
              <stop offset="100%" stopColor="#8B6FF0" />
            </linearGradient>
          </defs>
          {EDGES.map(([a, b], i) => (
            <line
              key={i}
              x1={NODES[a].x}
              y1={NODES[a].y}
              x2={NODES[b].x}
              y2={NODES[b].y}
              stroke="url(#hero-edge)"
              strokeWidth={1}
            />
          ))}
          {NODES.map((n, i) => (
            <circle key={i} cx={n.x} cy={n.y} r={n.r} fill="#8B6FF0" />
          ))}
        </svg>
      </div>
      <div
        className="absolute left-1/2 top-[-10%] h-[700px] w-[700px] -translate-x-1/2 rounded-full opacity-30 blur-3xl"
        style={{
          background:
            "radial-gradient(circle, rgba(74,63,207,0.35) 0%, rgba(139,111,240,0.12) 45%, rgba(10,11,16,0) 70%)",
        }}
      />
    </div>
  );
}
