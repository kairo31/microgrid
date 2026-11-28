import { useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { Edges, Text, Html } from '@react-three/drei'
import * as THREE from 'three'
import { appleTag } from '../badge.js'

// Individual battery module rack cell
function BatteryCell({ position, fill, color, emissive }) {
  return (
    <mesh position={position} castShadow>
      <boxGeometry args={[0.28, 0.18, 0.55]} />
      <meshStandardMaterial
        color={color}
        emissive={new THREE.Color(emissive)}
        emissiveIntensity={fill * 0.9}
        roughness={0.3}
        metalness={0.4}
      />
      <Edges color={color} threshold={15} />
    </mesh>
  )
}

export default function BatteryStorage({ soc = 0.6, p_bat = 0 }) {
  const ledRef = useRef()
  const isCharging    = p_bat < -0.05
  const isDischarging = p_bat > 0.05
  const socPct = Math.min(Math.max(soc, 0), 1)

  const stateColor   = isCharging ? '#22d3ee' : isDischarging ? '#fb923c' : '#4ade80'
  const stateEmissive = isCharging ? '#0891b2' : isDischarging ? '#d97706' : '#16a34a'
  const statusText    = isCharging ? 'CHARGING' : isDischarging ? 'DISCHARGING' : 'STANDBY'

  useFrame(({ clock }) => {
    if (!ledRef.current) return
    const pulse = 0.6 + 0.4 * Math.abs(Math.sin(clock.elapsedTime * 2))
    ledRef.current.material.emissiveIntensity = (isCharging || isDischarging) ? pulse : 0.4
  })

  // Position: center-left zone
  return (
    <group position={[-2.5, 0, 1]}>
      {/* Floor stencil */}
      <Text
        position={[0, 0.02, 3.8]}
        rotation={[-Math.PI / 2, 0, 0]}
        fontSize={0.25}
        color="#7dd3fc"
        anchorX="center"
        font={undefined}
      >
        BESS-02 (BATTERY STORAGE)
      </Text>

      {/* ── Outer container shell ── */}
      {/* Back wall */}
      <mesh position={[0, 1.1, -1.5]} castShadow receiveShadow>
        <boxGeometry args={[4.2, 2.2, 0.15]} />
        <meshStandardMaterial color="#1e3a5f" roughness={0.6} metalness={0.3} />
        <Edges color="#7dd3fc" threshold={15} />
      </mesh>
      {/* Left wall */}
      <mesh position={[-2.1, 1.1, 0]} castShadow>
        <boxGeometry args={[0.15, 2.2, 3.1]} />
        <meshStandardMaterial color="#1e3a5f" roughness={0.6} metalness={0.3} />
        <Edges color="#7dd3fc" threshold={15} />
      </mesh>
      {/* Right wall — cutaway, only partial */}
      <mesh position={[2.1, 1.1, -0.5]} castShadow>
        <boxGeometry args={[0.15, 2.2, 2.0]} />
        <meshStandardMaterial color="#1e3a5f" roughness={0.6} metalness={0.3} />
        <Edges color="#7dd3fc" threshold={15} />
      </mesh>
      {/* Top */}
      <mesh position={[0, 2.25, 0]} castShadow>
        <boxGeometry args={[4.2, 0.15, 3.1]} />
        <meshStandardMaterial color="#0f2744" roughness={0.7} />
        <Edges color="#7dd3fc" threshold={15} />
      </mesh>
      {/* Floor pad */}
      <mesh position={[0, 0.05, 0]} receiveShadow>
        <boxGeometry args={[4.4, 0.1, 3.3]} />
        <meshStandardMaterial color="#0f172a" roughness={0.9} />
        <Edges color="#334155" threshold={15} />
      </mesh>

      {/* ── Cutaway interior — battery rack modules ── */}
      {/* 3 rows × 6 columns grid of cells */}
      {Array.from({ length: 3 }, (_, row) =>
        Array.from({ length: 6 }, (_, col) => {
          const cellIdx = row * 6 + col
          const totalCells = 18
          const filled = cellIdx < Math.round(socPct * totalCells)
          return (
            <BatteryCell
              key={`${row}-${col}`}
              position={[
                -1.65 + col * 0.58,
                0.4 + row * 0.55,
                -0.8,
              ]}
              fill={filled ? 1 : 0.05}
              color={filled ? stateColor : '#1e3a5f'}
              emissive={filled ? stateEmissive : '#000'}
            />
          )
        })
      )}

      {/* ── SOC vertical bar on right side ── */}
      {/* Bar background */}
      <mesh position={[2.3, 1.1, 0.5]}>
        <boxGeometry args={[0.12, 2.0, 0.6]} />
        <meshStandardMaterial color="#0f172a" />
        <Edges color="#334155" threshold={15} />
      </mesh>
      {/* Bar fill */}
      <mesh position={[2.3, 0.1 + socPct * 1.0, 0.5]}>
        <boxGeometry args={[0.14, socPct * 2.0, 0.55]} />
        <meshStandardMaterial
          color={stateColor}
          emissive={new THREE.Color(stateEmissive)}
          emissiveIntensity={0.8}
        />
      </mesh>
      {/* Tick marks */}
      {[0.25, 0.5, 0.75].map((v, i) => (
        <mesh key={i} position={[2.38, 0.1 + v * 2.0, 0.5]}>
          <boxGeometry args={[0.08, 0.025, 0.58]} />
          <meshBasicMaterial color="#475569" />
        </mesh>
      ))}

      {/* ── LED status strip ── */}
      <mesh ref={ledRef} position={[0, 2.18, 1.56]}>
        <boxGeometry args={[3.8, 0.08, 0.04]} />
        <meshStandardMaterial
          color={stateColor}
          emissive={new THREE.Color(stateEmissive)}
          emissiveIntensity={0.8}
        />
      </mesh>

      {/* ── HVAC unit on roof ── */}
      <mesh position={[0.6, 2.42, 0]}>
        <boxGeometry args={[1.2, 0.22, 0.7]} />
        <meshStandardMaterial color="#334155" metalness={0.4} roughness={0.5} />
        <Edges color="#7dd3fc" threshold={15} />
      </mesh>

      {/* Real-time label */}
      <Html position={[0, 2.9, 0]} center>
        <div style={appleTag(stateColor)}>
          {statusText} · SoC {(socPct * 100).toFixed(0)}% · {Math.abs(p_bat).toFixed(1)} kW
        </div>
      </Html>

      {(isCharging || isDischarging) && (
        <pointLight position={[0, 1.5, 0]} color={stateColor} intensity={1.0} distance={5} />
      )}
    </group>
  )
}
