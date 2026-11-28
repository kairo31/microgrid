import { useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { Edges, Text, Html } from '@react-three/drei'
import * as THREE from 'three'
import { isNight } from '../utils.js'

function House({ pos, rot = 0, hasUnmet, windowOn, size = 1 }) {
  const winRef1 = useRef()
  const winRef2 = useRef()

  useFrame(({ clock }) => {
    if (!hasUnmet) return
    const v = 0.4 + 0.6 * Math.abs(Math.sin(clock.elapsedTime * 3.5))
    if (winRef1.current) winRef1.current.material.emissiveIntensity = v
    if (winRef2.current) winRef2.current.material.emissiveIntensity = v
  })

  const winColor   = hasUnmet ? '#ef4444' : '#fde047'
  const winEmissive = new THREE.Color(hasUnmet ? '#ef4444' : '#fbbf24')
  const w = 1.0 * size
  const d = 0.8 * size

  return (
    <group position={pos} rotation={[0, rot, 0]}>
      {/* Foundation */}
      <mesh position={[0, 0.08, 0]} receiveShadow>
        <boxGeometry args={[w + 0.14, 0.16, d + 0.14]} />
        <meshStandardMaterial color="#475569" roughness={0.95} />
        <Edges color="#94a3b8" threshold={15} />
      </mesh>
      {/* Walls */}
      <mesh position={[0, 0.58, 0]} castShadow receiveShadow>
        <boxGeometry args={[w, 0.9, d]} />
        <meshStandardMaterial color="#cbd5e1" roughness={0.85} />
        <Edges color="#94a3b8" threshold={15} />
      </mesh>
      {/* Gable roof */}
      <mesh position={[0, 1.15, 0]} castShadow>
        <coneGeometry args={[Math.max(w, d) * 0.76, 0.6, 4]} />
        <meshStandardMaterial color="#c2410c" roughness={0.75} />
        <Edges color="#94a3b8" threshold={15} />
      </mesh>
      {/* Roof overhang */}
      <mesh position={[0, 0.98, 0]}>
        <boxGeometry args={[w + 0.24, 0.07, d + 0.24]} />
        <meshStandardMaterial color="#9a3412" roughness={0.8} />
        <Edges color="#94a3b8" threshold={15} />
      </mesh>
      {/* Door */}
      <mesh position={[0, 0.42, d / 2 + 0.01]}>
        <boxGeometry args={[0.24 * size, 0.55 * size, 0.02]} />
        <meshStandardMaterial color="#92400e" roughness={0.85} />
      </mesh>
      {/* Windows — 2×2 pane grid */}
      {[-0.28 * size, 0.28 * size].map((x, i) => (
        <group key={i}>
          {/* Window frame */}
          <mesh position={[x, 0.65, d / 2 + 0.01]}>
            <boxGeometry args={[0.26 * size, 0.24 * size, 0.015]} />
            <meshStandardMaterial color="#94a3b8" metalness={0.3} />
          </mesh>
          {/* Window panes */}
          {[[-0.06, 0.06], [0.06, 0.06], [-0.06, -0.06], [0.06, -0.06]].map(([px, py], j) => (
            <mesh
              key={j}
              ref={j === 0 && i === 0 ? winRef1 : j === 0 && i === 1 ? winRef2 : null}
              position={[x + px * size, 0.65 + py * size, d / 2 + 0.016]}
            >
              <boxGeometry args={[0.09 * size, 0.08 * size, 0.01]} />
              <meshStandardMaterial
                color={winColor}
                emissive={winEmissive}
                emissiveIntensity={windowOn ? 0.9 : 0.05}
                transparent opacity={0.92}
              />
            </mesh>
          ))}
        </group>
      ))}
      {windowOn && (
        <pointLight position={[0, 0.65, 0]} color={hasUnmet ? '#ef4444' : '#fde68a'} intensity={0.4} distance={2.5} />
      )}
    </group>
  )
}

export default function VillageCluster({ p_unmet = 0, hour = 12 }) {
  const hasUnmet = p_unmet > 0.05
  const windowOn = isNight(hour) || hasUnmet

  // River occupies x ∈ [-7.1, -4.9], z ∈ [-11, +3] — all houses must be OUTSIDE this zone
  // Safe zones: bottom strip (z > 5), right side (x > 4), top-right (z < -8, x > 0)
  const houses = [
    // Bottom strip — below busbar, fully on dry land
    { pos: [-3.5, 0,  7.5], rot: 0,              size: 1.0, label: 'COMMUNITY LOAD' },
    { pos: [-0.5, 0,  7.5], rot: Math.PI * 0.05, size: 1.1, label: 'COMMUNITY LOAD' },
    { pos: [ 2.5, 0,  7.5], rot: -Math.PI * 0.04,size: 0.95,label: 'COMMUNITY LOAD' },
    { pos: [ 5.5, 0,  7.0], rot: Math.PI * 0.08, size: 1.0, label: 'VILLAGE HOUSE' },
    // Right side — east of genset, away from river
    { pos: [ 7.5, 0,  2.5], rot: -Math.PI / 7,   size: 0.9, label: 'VILLAGE HOUSE' },
    // Top-right — above solar, right of river exit
    { pos: [ 3.5, 0, -8.5], rot: 0,              size: 1.0, label: 'VILLAGE HOUSE' },
    { pos: [ 7.0, 0, -6.5], rot: -Math.PI * 0.06,size: 1.1, label: 'VILLAGE HOUSE' },
  ]

  return (
    <group>
      {houses.map((h, i) => (
        <group key={i}>
          <House
            pos={h.pos}
            rot={h.rot}
            size={h.size}
            hasUnmet={hasUnmet}
            windowOn={windowOn}
          />
          <Text
            position={[h.pos[0], 0.02, h.pos[2] + 1.0]}
            rotation={[-Math.PI / 2, 0, 0]}
            fontSize={0.2}
            color={hasUnmet ? '#ef4444' : '#94a3b8'}
            anchorX="center"
            font={undefined}
          >
            {h.label}
          </Text>
        </group>
      ))}

      {hasUnmet && (
        <Html position={[1.5, 2.5, 7.5]} center>
          <div style={{
            background: 'rgba(0,0,0,0.5)',
            backdropFilter: 'blur(12px)',
            WebkitBackdropFilter: 'blur(12px)',
            border: '0.5px solid rgba(239,68,68,0.6)',
            borderRadius: 9999,
            padding: '2px 10px',
            fontSize: 11,
            color: 'rgba(252,165,165,0.95)',
            fontWeight: 600,
            fontFamily: '-apple-system, BlinkMacSystemFont, "Inter", sans-serif',
            pointerEvents: 'none',
            whiteSpace: 'nowrap',
          }}>
            ⚠ ENS {p_unmet.toFixed(2)} kW
          </div>
        </Html>
      )}
    </group>
  )
}
