/**
 * Shared Apple dark frosted-glass pill style for all floating 3D Html badges.
 * Usage: <div style={applepill()} /> or <div style={applePill('#64D2FF')} />
 */
export function appleTag(accentColor = 'rgba(255,255,255,0.75)') {
  return {
    background: 'rgba(28, 28, 30, 0.75)',
    backdropFilter: 'blur(12px)',
    WebkitBackdropFilter: 'blur(12px)',
    border: '0.5px solid rgba(255, 255, 255, 0.16)',
    borderRadius: 9999,
    padding: '2px 10px',
    fontSize: 11,
    fontWeight: 600,
    color: accentColor,
    whiteSpace: 'nowrap',
    pointerEvents: 'none',
    fontFamily: '-apple-system, BlinkMacSystemFont, "Inter", sans-serif',
    fontVariantNumeric: 'tabular-nums',
    letterSpacing: '-0.01em',
    lineHeight: 1.5,
    userSelect: 'none',
  }
}
