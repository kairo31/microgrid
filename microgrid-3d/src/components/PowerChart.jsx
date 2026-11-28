import { useMemo } from 'react'

const W = 276
const H = 110
const PAD = { top: 8, right: 8, bottom: 20, left: 32 }
const IW = W - PAD.left - PAD.right
const IH = H - PAD.top - PAD.bottom

function toSVG(steps, key, maxVal, invert = false) {
  if (!steps?.length) return ''
  const n = steps.length
  return steps.map((s, i) => {
    const x = PAD.left + (i / (n - 1)) * IW
    const v = Math.min(Math.max(s[key] ?? 0, 0), maxVal)
    const y = PAD.top + (invert ? (v / maxVal) * IH : IH - (v / maxVal) * IH)
    return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
  }).join(' ')
}

function toArea(steps, key, maxVal) {
  const line = toSVG(steps, key, maxVal)
  if (!line) return ''
  const n = steps.length
  const lastX = PAD.left + IW
  const baseY = PAD.top + IH
  return `${line} L${lastX.toFixed(1)},${baseY} L${PAD.left},${baseY} Z`
}

export default function PowerChart({ steps = [], currentStep = 0, maxPow = 20 }) {
  const socPath = useMemo(() => toSVG(steps, 'soc', 1.0), [steps])
  const pvArea  = useMemo(() => toArea(steps, 'p_pv', maxPow), [steps, maxPow])
  const hydArea = useMemo(() => toArea(steps, 'p_hydro', maxPow), [steps, maxPow])
  const loadArea = useMemo(() => toArea(steps, 'p_load', maxPow), [steps, maxPow])

  const n = steps.length || 1
  const markerX = PAD.left + (currentStep / (n - 1)) * IW

  // Y-axis ticks
  const ticks = [0, 0.25, 0.5, 0.75, 1.0]

  return (
    <div className="chart-container">
      <div className="chart-legend">
        {[
          { color: '#fbbf24', label: 'PV' },
          { color: '#60a5fa', label: 'Hydro' },
          { color: '#4ade80', label: 'Load' },
          { color: '#22d3ee', label: 'SoC%' },
        ].map(({ color, label }) => (
          <div key={label} className="legend-item">
            <div className="legend-dot" style={{ background: color }} />
            {label}
          </div>
        ))}
      </div>
      <svg width={W} height={H} style={{ display: 'block' }}>
        {/* Grid lines */}
        {ticks.map(t => {
          const y = PAD.top + IH - t * IH
          return (
            <g key={t}>
              <line x1={PAD.left} y1={y} x2={PAD.left + IW} y2={y}
                stroke="rgba(255,255,255,0.06)" strokeWidth="1" />
              <text x={PAD.left - 3} y={y + 3.5} textAnchor="end"
                fontSize="7" fill="#636366">
                {(t * maxPow).toFixed(0)}
              </text>
            </g>
          )
        })}

        {/* Hour labels */}
        {[0, 6, 12, 18, 24].map(h => {
          const idx = steps.findIndex(s => s.hour >= h) ?? 0
          const x = PAD.left + (idx / (n - 1)) * IW
          return (
            <text key={h} x={x} y={H - 4} textAnchor="middle" fontSize="7" fill="#636366">
              {h}h
            </text>
          )
        })}

        {/* Areas */}
        <path d={pvArea}   fill="#FFD60A" fillOpacity="0.18" stroke="#FFD60A" strokeWidth="1.5" />
        <path d={hydArea}  fill="#64D2FF" fillOpacity="0.15" stroke="#64D2FF" strokeWidth="1.5" />
        <path d={loadArea} fill="none"    stroke="#30D158"   strokeWidth="1.5" strokeDasharray="3,2" />

        {/* SoC line */}
        <path d={socPath} fill="none" stroke="#0A84FF" strokeWidth="1.5" />

        {/* Current time marker */}
        <line
          x1={markerX} y1={PAD.top}
          x2={markerX} y2={PAD.top + IH}
          stroke="#f8fafc" strokeWidth="1.2" strokeDasharray="2,2"
          opacity="0.6"
        />
        <circle cx={markerX} cy={PAD.top} r="2.5" fill="#f8fafc" opacity="0.8" />
      </svg>
    </div>
  )
}
