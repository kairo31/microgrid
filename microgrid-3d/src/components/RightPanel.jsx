import { useState } from 'react'
import { ChevronLeft, ChevronRight } from 'lucide-react'
import PowerChart from './PowerChart.jsx'
import { fmtTime } from '../utils.js'

function MetricCell({ label, value, unit, colorClass = '' }) {
  return (
    <div className="metric-cell">
      <div className="metric-label">{label}</div>
      <div>
        <span className={`metric-value ${colorClass}`}>{value}</span>
        {unit && <span className="metric-unit">{unit}</span>}
      </div>
    </div>
  )
}

export default function RightPanel({ stepData, steps, currentStep, scenarioLabel, policyLabel, summary, meta }) {
  const [collapsed, setCollapsed] = useState(false)
  if (!stepData) return null

  const isCharging    = stepData.p_bat < -0.05
  const isDischarging = stepData.p_bat > 0.05
  const socPct        = (Math.min(Math.max(stepData.soc, 0), 1) * 100).toFixed(0)
  const hasUnmet      = stepData.p_unmet > 0.05
  const maxPow        = (meta?.gen_rated_kw ?? 15) + 15

  const batClass = isCharging ? 'c-cyan' : isDischarging ? 'c-orange' : 'c-green'
  const socClass = stepData.soc < 0.25 ? 'c-red' : stepData.soc > 0.8 ? 'c-green' : 'c-cyan'

  return (
    <div className={`right-panel${collapsed ? ' collapsed' : ''}`}>
      <button className="panel-toggle" onClick={() => setCollapsed(c => !c)}>
        {collapsed ? <ChevronLeft size={12} /> : <ChevronRight size={12} />}
      </button>

      <div className="panel-inner">

        {/* Time */}
        <div>
          <div className="time-display">{fmtTime(stepData.hour)} <span style={{fontSize:14,color:'var(--text-secondary)',fontWeight:400}}>WIB</span></div>
          <div className="time-sub">{scenarioLabel} · {policyLabel}</div>
        </div>

        {/* Live metrics */}
        <div>
          <div className="panel-section-title">Daya Sesaat</div>
          <div className="metric-grid">
            <MetricCell label="☀ PLTS"    value={stepData.p_pv.toFixed(1)}    unit="kW" colorClass="c-yellow" />
            <MetricCell label="💧 PLTMH"  value={stepData.p_hydro.toFixed(1)} unit="kW" colorClass="c-cyan" />
            <MetricCell label="🔥 Genset" value={stepData.p_gen.toFixed(1)}   unit="kW" colorClass={stepData.gen_on ? 'c-red' : ''} />
            <MetricCell label="🔋 Baterai" value={`${isCharging?'-':''}${Math.abs(stepData.p_bat).toFixed(1)}`} unit="kW" colorClass={batClass} />
            <MetricCell label="SoC" value={socPct} unit="%" colorClass={socClass} />
            <MetricCell label="🏘 Beban"  value={(stepData.p_load + (stepData.p_flex ?? 0)).toFixed(1)} unit="kW" />
            <MetricCell
              label="⚠ ENS"
              value={hasUnmet ? stepData.p_unmet.toFixed(2) : '0'}
              unit="kW"
              colorClass={hasUnmet ? 'c-red blink' : 'c-green'}
            />
            <MetricCell label="💰 Biaya"  value={stepData.step_cost.toFixed(2)} unit="kRp" colorClass="c-orange" />
          </div>
        </div>

        {/* Power chart */}
        <div>
          <div className="panel-section-title">Profil 24 Jam</div>
          <div className="chart-wrap">
            <div className="chart-legend">
              {[
                { color: '#FFD60A', label: 'PV' },
                { color: '#64D2FF', label: 'Hydro' },
                { color: '#30D158', label: 'Load' },
                { color: '#0A84FF', label: 'SoC' },
              ].map(({ color, label }) => (
                <div key={label} className="legend-item">
                  <div className="legend-dot" style={{ background: color }} />
                  {label}
                </div>
              ))}
            </div>
            <PowerChart steps={steps} currentStep={currentStep} maxPow={maxPow} />
          </div>
        </div>

        {/* KPI summary */}
        {summary && (
          <div>
            <div className="panel-section-title">KPI Episode</div>
            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">Biaya Harian</div>
                <div className="kpi-value">{summary.daily_cost?.toFixed(1)}</div>
                <div className="kpi-unit">kRp/hari</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Bahan Bakar</div>
                <div className="kpi-value">{summary.fuel_l?.toFixed(1)}</div>
                <div className="kpi-unit">liter</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">ENS</div>
                <div className="kpi-value">{summary.ens_kwh?.toFixed(2)}</div>
                <div className="kpi-unit">kWh</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Jam Genset</div>
                <div className="kpi-value">{summary.gen_hours?.toFixed(1)}</div>
                <div className="kpi-unit">jam</div>
              </div>
            </div>
          </div>
        )}

      </div>
    </div>
  )
}
