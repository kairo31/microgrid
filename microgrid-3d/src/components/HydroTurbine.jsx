import { useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { Edges, Text, Html } from '@react-three/drei'
import * as THREE from 'three'
import { appleTag } from '../badge.js'

// CAD dimension line helper
function DimLine({ from, to, label, color = '#7dd3fc' }) {
  const pts = [new THREE.Vector3(...from), new THREE.Vector3(...to)]
  const geom = new THREE.BufferGeometry().setFromPoints(pts)
  const mid = [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2 + 0.15, (from[2] + to[2]) / 2]
  return (
    <group>
      <line geometry={geom}>
        <lineBasicMaterial color={color} opacity={0.7} transparent />
      </line>
      <Text
        position={mid}
        rotation={[-Math.PI / 2, 0, 0]}
        fontSize={0.22}
        color={color}
        anchorX="center"
        anchorY="middle"
        font={undefined}
      >
        {label}
      </Text>
    </group>
  )
}

export default function HydroTurbine({ p_hydro = 0, maxHydro = 6 }) {
  const wheelRef = useRef()
  const isOff = p_hydro < 0.1
  const speed = isOff ? 0 : (p_hydro / maxHydro) * 5

  useFrame((_, dt) => {
    if (wheelRef.current) wheelRef.current.rotation.z += speed * dt
  })

  // Position: left side, diagonal along Z
  return (
    <group position={[-6, 0, -4]}>
      {/* ── Floor stencil label ── */}
      <Text
        position={[0, 0.02, 3.2]}
        rotation={[-Math.PI / 2, 0, 0]}
        fontSize={0.28}
        color="#7dd3fc"
        anchorX="center"
        font={undefined}
      >
        HYDRO-TURBINE T-01
      </Text>

      {/* ── River channel — concrete walls ── */}
      {/* Left wall */}
      <mesh position={[-1.1, 0.5, 0]} castShadow receiveShadow>
        <boxGeometry args={[0.3, 1.0, 14]} />
        <meshStandardMaterial color="#374151" roughness={0.9} />
        <Edges color="#94a3b8" threshold={15} />
      </mesh>
      {/* Right wall */}
      <mesh position={[1.1, 0.5, 0]} castShadow receiveShadow>
        <boxGeometry args={[0.3, 1.0, 14]} />
        <meshStandardMaterial color="#374151" roughness={0.9} />
        <Edges color="#94a3b8" threshold={15} />
      </mesh>
      {/* Channel bed */}
      <mesh position={[0, 0.0, 0]} receiveShadow>
        <boxGeometry args={[2.2, 0.15, 14]} />
        <meshStandardMaterial color="#1e293b" roughness={0.95} />
        <Edges color="#334155" threshold={15} />
      </mesh>

      {/* Water surface */}
      <mesh position={[0, 0.32, 0]}>
        <boxGeometry args={[1.9, 0.08, 13.5]} />
        <meshStandardMaterial
          color="#0284c7"
          emissive={new THREE.Color(isOff ? '#001a2e' : '#0369a1')}
          emissiveIntensity={isOff ? 0 : 0.5}
          transparent
          opacity={0.85}
          roughness={0.05}
          metalness={0.15}
        />
      </mesh>

      {/* Flow ripple lines on water */}
      {[-4, -2, 0, 2, 4].map((z, i) => (
        <mesh key={i} position={[0, 0.37, z]}>
          <boxGeometry args={[1.7, 0.01, 0.06]} />
          <meshBasicMaterial color="#bae6fd" transparent opacity={0.5} />
        </mesh>
      ))}

      {/* ── Weir structure (dam wall across channel) ── */}
      <mesh position={[0, 0.65, 0.5]} castShadow>
        <boxGeometry args={[2.2, 1.3, 0.6]} />
        <meshStandardMaterial color="#475569" roughness={0.8} />
        <Edges color="#7dd3fc" threshold={15} />
      </mesh>
      {/* Weir step */}
      <mesh position={[0, 0.25, -0.1]} castShadow>
        <boxGeometry args={[2.2, 0.5, 0.4]} />
        <meshStandardMaterial color="#374151" roughness={0.85} />
        <Edges color="#7dd3fc" threshold={15} />
      </mesh>

      {/* ── Turbine house ── */}
      <mesh position={[0, 0.75, 0.5]} castShadow receiveShadow>
        <boxGeometry args={[2.4, 1.5, 2.0]} />
        <meshStandardMaterial color="#1e3a5f" roughness={0.7} metalness={0.2} />
        <Edges color="#38bdf8" threshold={15} />
      </mesh>
      {/* Roof */}
      <mesh position={[0, 1.65, 0.5]} castShadow>
        <boxGeometry args={[2.5, 0.12, 2.1]} />
        <meshStandardMaterial color="#0f2744" roughness={0.8} />
        <Edges color="#38bdf8" threshold={15} />
      </mesh>
      {/* House label */}
      <mesh position={[0, 1.08, 1.52]}>
        <boxGeometry args={[1.8, 0.5, 0.02]} />
        <meshStandardMaterial color="#0f2744" />
      </mesh>

      {/* ── Penstock pipe ── */}
      <mesh position={[0, 0.4, -1.5]} rotation={[0.2, 0, 0]} castShadow>
        <cylinderGeometry args={[0.22, 0.25, 3.2, 10]} />
        <meshStandardMaterial color="#334155" metalness={0.6} roughness={0.4} />
        <Edges color="#7dd3fc" threshold={30} />
      </mesh>

      {/* ── Water wheel (large, radial) ── */}
      <group ref={wheelRef} position={[0, 0.55, 1.6]}>
        {/* Outer rim */}
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <torusGeometry args={[0.65, 0.07, 10, 28]} />
          <meshStandardMaterial
            color={isOff ? '#334155' : '#38bdf8'}
            emissive={new THREE.Color(isOff ? '#000' : '#0ea5e9')}
            emissiveIntensity={isOff ? 0 : 0.6}
            metalness={0.5}
          />
        </mesh>
        {/* Inner hub */}
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.14, 0.14, 0.26, 10]} />
          <meshStandardMaterial color="#94a3b8" metalness={0.8} roughness={0.2} />
        </mesh>
        {/* Blades */}
        {Array.from({ length: 8 }, (_, i) => {
          const a = (i / 8) * Math.PI * 2
          return (
            <mesh
              key={i}
              position={[Math.sin(a) * 0.65, Math.cos(a) * 0.65, 0]}
              rotation={[0, 0, a + Math.PI / 2]}
            >
              <boxGeometry args={[0.1, 0.38, 0.14]} />
              <meshStandardMaterial
                color={isOff ? '#334155' : '#38bdf8'}
                metalness={0.4}
                emissive={new THREE.Color(isOff ? '#000' : '#0ea5e9')}
                emissiveIntensity={isOff ? 0 : 0.3}
              />
              <Edges color="#bae6fd" threshold={15} />
            </mesh>
          )
        })}
        {/* Spokes */}
        {Array.from({ length: 4 }, (_, i) => {
          const a = (i / 4) * Math.PI * 2
          return (
            <mesh key={i} position={[0, 0, 0]} rotation={[0, 0, a]}>
              <boxGeometry args={[0.04, 1.3, 0.05]} />
              <meshStandardMaterial color="#94a3b8" metalness={0.6} />
            </mesh>
          )
        })}
      </group>

      {/* ── Dimension lines ── */}
      <DimLine from={[-1.3, 1.1, 7]} to={[1.3, 1.1, 7]} label="2.60 m" />
      <DimLine from={[-1.3, 1.1, -7]} to={[-1.3, 1.1, 7]} label="14.00 m" />

      {/* Real-time power label */}
      <Html position={[0, 2.4, 0.5]} center>
        <div style={appleTag(isOff ? '#FF453A' : '#64D2FF')}>
          {isOff ? '⛔ OFFLINE' : `💧 ${p_hydro.toFixed(1)} kW`}
        </div>
      </Html>

      {!isOff && <pointLight position={[0, 2, 0.5]} color="#38bdf8" intensity={1.2} distance={6} />}
    </group>
  )
}


