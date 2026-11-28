import { useMemo } from 'react'
import { Edges, Text, Html } from '@react-three/drei'
import * as THREE from 'three'

function makeSolarTex() {
  const sz = 256
  const cv = document.createElement('canvas')
  cv.width = cv.height = sz
  const ctx = cv.getContext('2d')
  ctx.fillStyle = '#1d4ed8'
  ctx.fillRect(0, 0, sz, sz)
  // Cell grid
  const cells = 6
  const cell = sz / cells
  ctx.strokeStyle = '#3b82f6'
  ctx.lineWidth = 1.5
  for (let i = 0; i <= cells; i++) {
    ctx.beginPath(); ctx.moveTo(i * cell, 0); ctx.lineTo(i * cell, sz); ctx.stroke()
    ctx.beginPath(); ctx.moveTo(0, i * cell); ctx.lineTo(sz, i * cell); ctx.stroke()
  }
  // Fine sub-grid
  ctx.strokeStyle = '#2563eb'; ctx.lineWidth = 0.5
  const sub = 3
  for (let i = 0; i <= cells * sub; i++) {
    const p = (i * sz) / (cells * sub)
    ctx.beginPath(); ctx.moveTo(p, 0); ctx.lineTo(p, sz); ctx.stroke()
    ctx.beginPath(); ctx.moveTo(0, p); ctx.lineTo(sz, p); ctx.stroke()
  }
  // Bus bars
  ctx.strokeStyle = '#93c5fd'; ctx.lineWidth = 2
  for (let i = 1; i < cells; i++) {
    ctx.beginPath(); ctx.moveTo(i * cell, 0); ctx.lineTo(i * cell, sz); ctx.stroke()
  }
  return new THREE.CanvasTexture(cv)
}

function PanelBlock({ position, p_pv, maxPV }) {
  const intensity = p_pv <= 0.05 ? 0 : Math.min(p_pv / Math.max(maxPV, 1), 1)
  const tex = useMemo(() => makeSolarTex(), [])

  return (
    <group position={position}>
      {/* Support legs */}
      {[-0.52, 0.52].map((x, i) => (
        <mesh key={i} position={[x, 0.3, 0]} castShadow>
          <cylinderGeometry args={[0.04, 0.05, 0.6, 7]} />
          <meshStandardMaterial color="#64748b" metalness={0.7} roughness={0.3} />
        </mesh>
      ))}
      {/* Cross beam */}
      <mesh position={[0, 0.6, 0]}>
        <boxGeometry args={[1.1, 0.04, 0.05]} />
        <meshStandardMaterial color="#475569" metalness={0.7} />
      </mesh>
      {/* Panel frame */}
      <mesh rotation={[-Math.PI / 4.5, 0, 0]} position={[0, 0.75, 0.1]} castShadow>
        <boxGeometry args={[1.1, 0.025, 0.72]} />
        <meshStandardMaterial color="#94a3b8" metalness={0.9} roughness={0.1} />
        <Edges color="#93c5fd" threshold={15} />
      </mesh>
      {/* Panel glass */}
      <mesh rotation={[-Math.PI / 4.5, 0, 0]} position={[0, 0.77, 0.1]}>
        <boxGeometry args={[1.04, 0.01, 0.67]} />
        <meshStandardMaterial
          map={tex}
          color={intensity > 0 ? '#1d4ed8' : '#0f1f3d'}
          emissive={new THREE.Color(intensity > 0 ? '#f59e0b' : '#000000')}
          emissiveIntensity={intensity * 1.0}
          metalness={0.85}
          roughness={0.12}
        />
        <Edges color="#93c5fd" threshold={15} />
      </mesh>
    </group>
  )
}

export default function SolarArray({ p_pv = 0 }) {
  const maxPV = 20
  const intensity = Math.min(p_pv / maxPV, 1)

  // 2 rows × 4 cols = 8 panels
  const layout = []
  for (let row = 0; row < 2; row++) {
    for (let col = 0; col < 4; col++) {
      layout.push([col * 1.4 - 2.1, 0, row * 1.5 - 0.75])
    }
  }

  // Position: right-top zone
  return (
    <group position={[5, 0, -4]}>
      {/* Floor stencil */}
      <Text
        position={[0, 0.02, 2.5]}
        rotation={[-Math.PI / 2, 0, 0]}
        fontSize={0.25}
        color="#93c5fd"
        anchorX="center"
        font={undefined}
      >
        SOLAR ARRAY PV-04
      </Text>

      {/* Concrete foundation */}
      <mesh position={[0, 0.05, 0]} receiveShadow>
        <boxGeometry args={[6.5, 0.1, 4.2]} />
        <meshStandardMaterial color="#1e293b" roughness={0.95} />
        <Edges color="#334155" threshold={15} />
      </mesh>

      {/* 8 panel blocks */}
      {layout.map((pos, i) => (
        <PanelBlock key={i} position={pos} p_pv={p_pv} maxPV={maxPV} />
      ))}

      {/* Inverter cabinet */}
      <mesh position={[3.1, 0.55, 0]} castShadow>
        <boxGeometry args={[0.6, 1.1, 0.8]} />
        <meshStandardMaterial color="#1e3a5f" metalness={0.5} roughness={0.5} />
        <Edges color="#93c5fd" threshold={15} />
      </mesh>
      {/* Inverter LED */}
      <mesh position={[3.1, 0.75, 0.41]}>
        <circleGeometry args={[0.055, 10]} />
        <meshStandardMaterial
          color={intensity > 0.1 ? '#4ade80' : '#374151'}
          emissive={intensity > 0.1 ? new THREE.Color('#4ade80') : new THREE.Color(0, 0, 0)}
          emissiveIntensity={intensity > 0.1 ? 2.5 : 0}
        />
      </mesh>

      {intensity > 0.08 && (
        <pointLight position={[0, 2.5, 0]} color="#f59e0b" intensity={intensity * 2.5} distance={8} />
      )}

      <Html position={[0, 2.5, 0]} center>
        <div style={{
          background: 'rgba(0,0,0,0.5)',
          backdropFilter: 'blur(12px)',
          WebkitBackdropFilter: 'blur(12px)',
          border: `0.5px solid ${intensity > 0.05 ? 'rgba(245,158,11,0.5)' : 'rgba(147,197,253,0.3)'}`,
          borderRadius: 9999,
          padding: '2px 10px',
          fontSize: 11,
          color: intensity > 0.05 ? 'rgba(251,191,36,0.95)' : 'rgba(147,197,253,0.8)',
          fontWeight: 600,
          whiteSpace: 'nowrap',
          pointerEvents: 'none',
          fontFamily: '-apple-system, BlinkMacSystemFont, "Inter", sans-serif',
        }}>
          ☀ {p_pv.toFixed(1)} kW
        </div>
      </Html>
    </group>
  )
}
