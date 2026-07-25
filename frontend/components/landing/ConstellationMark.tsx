export function ConstellationMark({ size = 24 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true">
      <circle cx="16" cy="6" r="2.4" fill="#8B6FF0" />
      <circle cx="6" cy="17" r="2" fill="#5E86D6" />
      <circle cx="26" cy="17" r="2" fill="#5E86D6" />
      <circle cx="16" cy="27" r="2.4" fill="#4A3FCF" />
      <path
        d="M16 6 L6 17 M16 6 L26 17 M6 17 L16 27 M26 17 L16 27 M6 17 L26 17"
        stroke="url(#mark-gradient)"
        strokeWidth="1.1"
        strokeLinecap="round"
        opacity="0.65"
      />
      <defs>
        <linearGradient id="mark-gradient" x1="0" y1="0" x2="32" y2="32">
          <stop offset="0%" stopColor="#4A3FCF" />
          <stop offset="55%" stopColor="#8B6FF0" />
          <stop offset="100%" stopColor="#5E86D6" />
        </linearGradient>
      </defs>
    </svg>
  );
}
