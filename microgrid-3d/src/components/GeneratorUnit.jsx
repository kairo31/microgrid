import { useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { Edges, Text, Html } from '@react-three/drei'
import * as THREE from 'three'
import { appleTag } from '../badge.js'

// Instanced smoke
function Smoke({ active }) {
  const meshRef = useRef()
  const dummy = useRef(new THREE.Object3D())
  const COUNT = 16
  const particles = useRef(
    Array.from({ length: COUNT }, (_, i) => ({
      y: (i / COUNT) * 3,
      x: (Math.random() - 0.5) * 0.2,
      z: (Math.random() - 0.5) * 0.2,
      speed: 0.4 + Math.random() * 0.3,
    }))
  )

  useFrame((_, dt) => {
    if (!meshRef.current || !active) return
    for (let i = 0; i < COUNT; i++) {
      particles.current[i].y += particles.current[i].speed * dt
      if (particles.current[i].y > 3.5) particles.current[i].y = 0
      const p = particles.current[i].y / 3.5
      dummy.current.position.set(
        particles.current[i].x + Math.sin(p * 6) * 0.12,
        2.0 + particles.current[i].y,
        particles.current[i].z,
      )
      dummy.current.scale.setScalar(0.07 + p * 0.3)
      dummy.current.updateMatrix()
      meshRef.current.setMatrixAt(i, dummy.current.matrix)
    }
    meshRef.current.instanceMatrix.needsUpdate = true
  })

  if (!active) return null
  return (
    <instancedMesh ref={meshRef} args={[null, null, COUNT]}>
      <sphereGeometry args={[1, 6, 6]} />
      <meshStandardMaterial color="#374151" transparent opacity={0.35} depthWrite={false} />
    </instancedMesh>
  )
}

export default function GeneratorUnit({ p_gen = 0, gen_on = false }) {
  const bodyRef = useRef()

  useFrame(({ clock }) => {
    if (bodyRef.current && gen_on) {
      bodyRef.current.position.y = 0.6 + Math.sin(clock.elapsedTime * 60) * 0.002
    }
  })

  const bodyColor  = gen_on ? '#7f1d1d' : '#374151'
  const accentColor = gen_on ? '#ef4444' : '#d97706'
  const edgeColor  = gen_on ? '#fca5a5' : '#fcd34d'

  // Position: center-right, below BESS
  return (
    <group position={[2, 0, 1]}>
      {/* Floor stencil */}
      <Text
        position={[0, 0.02, 2.8]}
        rotation={[-Math.PI / 2, 0, 0]}
        fontSize={0.25}
        color="#fcd34d"
        anchorX="center"
        font={undefined}
      >
        GENERATOR DG-01
      </Text>

      {/* Concrete pad */}
      <mesh position={[0, 0.05, 0]} receiveShadow>
        <boxGeometry args={[3.6, 0.1, 2.4]} />
        <meshStandardMaterial color="#1e293b" roughness={0.95} />
        <Edges color="#334155" threshold={15} />
      </mesh>

      {/* ── Generator body (open side facing camera) ── */}
      {/* Back wall */}
      <mesh position={[0, 0.75, -1.1]} castShadow>
        <boxGeometry args={[2.4, 1.5, 0.12]} />
        <meshStandardMaterial color={bodyColor} roughness={0.6} metalness={0.4}
          emissive={new THREE.Color(gen_on ? '#3f0a0a' : '#0f1218')}
          emissiveIntensity={gen_on ? 0.3 : 0}
        />
        <Edges color={edgeColor} threshold={15} />
      </mesh>
      {/* Left wall */}
      <mesh position={[-1.2, 0.75, -0.4]} castShadow>
        <boxGeometry args={[0.12, 1.5, 1.4]} />
        <meshStandardMaterial color={bodyColor} roughness={0.6} metalness={0.4} />
        <Edges color={edgeColor} threshold={15} />
      </mesh>
      {/* Right wall */}
      <mesh position={[1.2, 0.75, -0.4]} castShadow>
        <boxGeometry args={[0.12, 1.5, 1.4]} />
        <meshStandardMaterial color={bodyColor} roughness={0.6} metalness={0.4} />
        <Edges color={edgeColor} threshold={15} />
      </mesh>
      {/* Top */}
      <mesh position={[0, 1.56, -0.4]} castShadow>
        <boxGeometry args={[2.4, 0.12, 1.4]} />
        <meshStandardMaterial color={gen_on ? '#450a0a' : '#1e293b'} roughness={0.7} />
        <Edges color={edgeColor} threshold={15} />
      </mesh>

      {/* ── Interior diesel engine block ── */}
      <group ref={bodyRef} position={[0, 0.6, -0.5]}>
        {/* Engine block */}
        <mesh castShadow>
          <boxGeometry args={[1.2, 0.8, 0.9]} />
          <meshStandardMaterial color="#1e293b" metalness={0.7} roughness={0.3} />
          <Edges color="#94a3b8" threshold={15} />
        </mesh>
        {/* Cylinders */}
        {[-0.4, 0, 0.4].map((x, i) => (
          <mesh key={i} position={[x, 0.52, 0]}>
            <cylinderGeometry args={[0.1, 0.1, 0.22, 10]} />
            <meshStandardMaterial color="#374151" metalness={0.6} />
            <Edges color="#94a3b8" threshold={30} />
          </mesh>
        ))}
        {/* Flywheel */}
        <mesh position={[0.72, 0, 0]} rotation={[0, 0, 0]}>
          <cylinderGeometry args={[0.35, 0.35, 0.12, 20]} rotation={[Math.PI / 2, 0, 0]} />
          <meshStandardMaterial color="#374151" metalness={0.7} roughness={0.2} />
          <Edges color="#94a3b8" threshold={15} />
        </mesh>
      </group>

      {/* ── Exhaust stack ── */}
      <mesh position={[0.6, 1.9, -0.6]} castShadow>
        <cylinderGeometry args={[0.1, 0.12, 1.0, 10]} />
        <meshStandardMaterial color="#374151" metalness={0.65} roughness={0.35} />
        <Edges color={edgeColor} threshold={30} />
      </mesh>
      {/* Stack cap */}
      <mesh position={[0.6, 2.42, -0.6]}>
        <cylinderGeometry args={[0.16, 0.1, 0.1, 10]} />
        <meshStandardMaterial color="#1e293b" metalness={0.6} />
      </mesh>

      {/* ── Fuel tank ── */}
      <mesh position={[-1.55, 0.42, -0.3]} castShadow>
        <cylinderGeometry args={[0.32, 0.32, 0.65, 12]} />
        <meshStandardMaterial color="#374151" metalness={0.5} roughness={0.45} />
        <Edges color={edgeColor} threshold={30} />
      </mesh>
      {/* Fuel pipe */}
      <mesh position={[-1.2, 0.42, -0.3]} rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.025, 0.025, 0.7, 6]} />
        <meshStandardMaterial color="#1f2937" />
      </mesh>

      {/* ── Control panel indicators ── */}
      {[-0.3, 0, 0.3].map((x, i) => (
        <mesh key={i} position={[x, 0.95, 0.56]}>
          <circleGeometry args={[0.05, 10]} />
          <meshStandardMaterial
            color={gen_on ? (i === 1 ? '#4ade80' : '#ef4444') : '#374151'}
            emissive={gen_on ? new THREE.Color(i === 1 ? '#4ade80' : '#ef4444') : new THREE.Color(0, 0, 0)}
            emissiveIntensity={gen_on ? 2 : 0}
          />
        </mesh>
      ))}

      <Smoke active={gen_on} />
      {gen_on && <pointLight position={[0, 1.5, 0]} color="#ef4444" intensity={1.5} distance={6} />}

      <Html position={[0, 2.7, 0]} center>
        <div style={appleTag(gen_on ? '#FF6B6B' : 'rgba(255,255,255,0.45)')}>
          {gen_on ? `🔥 RUNNING · ${p_gen.toFixed(1)} kW` : '⚫ STANDBY'}
        </div>
      </Html>
    </group>
  )
}
