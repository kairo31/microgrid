import { Play, Pause, RotateCcw } from 'lucide-react'

const SPEEDS = [1, 2, 4, 8]

export default function Playback({
  currentStep, totalSteps, isPlaying, speed,
  onPlay, onPause, onReset, onSeek, onSpeedChange,
}) {
  const hour = (currentStep / Math.max(totalSteps - 1, 1)) * 24
  const hh = String(Math.floor(hour)).padStart(2, '0')
  const mm = String(Math.round((hour % 1) * 60)).padStart(2, '0')

  return (
    <div className="playback">
      {/* Reset */}
      <button className="pb-btn" onClick={onReset} title="Reset">
        <RotateCcw size={13} />
      </button>

      {/* Play / Pause */}
      <button className="pb-btn" onClick={isPlaying ? onPause : onPlay}
        style={{ background: isPlaying ? 'rgba(255,255,255,0.18)' : 'rgba(255,255,255,0.1)' }}>
        {isPlaying ? <Pause size={13} /> : <Play size={13} />}
      </button>

      {/* Time */}
      <span className="pb-time">{hh}:{mm}</span>

      {/* Scrubber */}
      <input
        type="range"
        className="pb-slider"
        min={0}
        max={totalSteps - 1}
        value={currentStep}
        onChange={e => onSeek(Number(e.target.value))}
      />

      {/* Step counter */}
      <span style={{ fontSize: 11, color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>
        {currentStep}/{totalSteps - 1}
      </span>

      {/* Speed segmented pill */}
      <div className="speed-seg">
        {SPEEDS.map(s => (
          <button
            key={s}
            className={`speed-btn${speed === s ? ' active' : ''}`}
            onClick={() => onSpeedChange(s)}
          >
            {s}×
          </button>
        ))}
      </div>
    </div>
  )
}
