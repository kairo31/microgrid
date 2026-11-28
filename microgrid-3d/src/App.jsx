import { useState, useEffect, useRef, useCallback } from 'react'
import Scene3D from './components/Scene3D.jsx'
import TopBar from './components/TopBar.jsx'
import RightPanel from './components/RightPanel.jsx'
import Playback from './components/Playback.jsx'

const CAM_PRESETS = [
  { key: 'overview',  label: 'Overview' },
  { key: 'renewable', label: 'Hydro · Solar' },
  { key: 'bess',      label: 'BESS · Gen' },
]

export default function App() {
  const [replayData, setReplayData] = useState(null)
  const [loading, setLoading]       = useState(true)
  const [error, setError]           = useState(null)
  const [scenarioKey, setScenarioKey] = useState('test_normal')
  const [policyKey, setPolicyKey]     = useState('sac')
  const [currentStep, setCurrentStep] = useState(0)
  const [isPlaying, setIsPlaying]     = useState(false)
  const [speed, setSpeed]             = useState(1)
  const [camPreset, setCamPreset]     = useState('overview')
  const intervalRef = useRef(null)

  useEffect(() => {
    fetch('/replay_data.json')
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json() })
      .then(d => { setReplayData(d); setLoading(false) })
      .catch(e => { setError(e.message); setLoading(false) })
  }, [])

  const steps      = replayData?.scenarios?.[scenarioKey]?.policies?.[policyKey]?.steps ?? []
  const totalSteps = steps.length || 1
  const stepData   = steps[currentStep] ?? null

  useEffect(() => {
    clearInterval(intervalRef.current)
    if (isPlaying && steps.length > 0) {
      intervalRef.current = setInterval(() => {
        setCurrentStep(prev => {
          if (prev >= totalSteps - 1) { setIsPlaying(false); return prev }
          return prev + 1
        })
      }, Math.max(50, 300 / speed))
    }
    return () => clearInterval(intervalRef.current)
  }, [isPlaying, speed, totalSteps, steps.length])

  useEffect(() => { setCurrentStep(0); setIsPlaying(false) }, [scenarioKey, policyKey])

  useEffect(() => {
    if (!replayData) return
    const policies = replayData.scenarios?.[scenarioKey]?.policies ?? {}
    if (!policies[policyKey]) {
      const first = Object.keys(policies)[0]
      if (first) setPolicyKey(first)
    }
  }, [scenarioKey, replayData])

  const handleReset = useCallback(() => { setCurrentStep(0); setIsPlaying(false) }, [])

  if (loading) {
    return (
      <div className="loading-screen">
        <div className="spinner" />
        <h2>Microgrid Desa-01</h2>
        <p>Memuat data telemetri…</p>
      </div>
    )
  }

  if (error) {
    return (
      <div className="loading-screen">
        <h2 style={{ color: '#FF453A' }}>Gagal memuat data</h2>
        <p>{error}</p>
        <p style={{ fontSize: 12, marginTop: 8, color: 'var(--text-secondary)' }}>
          Pastikan <code>public/replay_data.json</code> tersedia.
        </p>
      </div>
    )
  }

  const scenario = replayData.scenarios?.[scenarioKey]
  const policy   = scenario?.policies?.[policyKey]
  const summary  = policy?.summary
  const meta     = replayData.meta

  return (
    <>
      {/* 3D Canvas */}
      <Scene3D stepData={stepData} meta={meta} camPreset={camPreset} scenarioKey={scenarioKey} />

      {/* Floating top bar */}
      <TopBar
        meta={meta}
        scenarios={replayData.scenarios}
        scenarioKey={scenarioKey}
        policyKey={policyKey}
        onScenarioChange={setScenarioKey}
        onPolicyChange={setPolicyKey}
      />

      {/* CAD coordinate widget */}
      <div className="cad-coord">
        <div style={{ color: 'var(--text-tertiary)', fontSize: 10, marginBottom: 3, letterSpacing: '0.08em' }}>
          CAD COORDINATE
        </div>
        <div style={{ fontSize: 11 }}>
          <span style={{ color: '#FF453A' }}>X</span>
          <span style={{ color: 'var(--text-secondary)', marginLeft: 6 }}>E ↔ W</span>
        </div>
        <div style={{ fontSize: 11 }}>
          <span style={{ color: '#30D158' }}>Y</span>
          <span style={{ color: 'var(--text-secondary)', marginLeft: 6 }}>Height</span>
        </div>
        <div style={{ fontSize: 11 }}>
          <span style={{ color: '#0A84FF' }}>Z</span>
          <span style={{ color: 'var(--text-secondary)', marginLeft: 6 }}>N ↔ S</span>
        </div>
        <div style={{ marginTop: 4, fontSize: 10, color: 'var(--text-tertiary)' }}>1u = 1 m</div>
      </div>

      {/* Camera preset pills */}
      <div className="cam-panel">
        {CAM_PRESETS.map(({ key, label }) => (
          <button
            key={key}
            className={`cam-btn${camPreset === key ? ' active' : ''}`}
            onClick={() => setCamPreset(key)}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Inspector panel */}
      <RightPanel
        stepData={stepData}
        steps={steps}
        currentStep={currentStep}
        scenarioLabel={scenario?.label ?? scenarioKey}
        policyLabel={policy?.label ?? policyKey}
        summary={summary}
        meta={meta}
      />

      {/* Playback dock */}
      <Playback
        currentStep={currentStep}
        totalSteps={totalSteps}
        isPlaying={isPlaying}
        speed={speed}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onReset={handleReset}
        onSeek={setCurrentStep}
        onSpeedChange={setSpeed}
      />
    </>
  )
}
