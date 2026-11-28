import { useRef, useMemo } from 'react'
import { useFrame } from '@react-three/fiber'
import { Edges, Text } from '@react-three/drei'
import * as THREE from 'three'

// ─── Animated particles along a polyline path ────────────────────────────────
function FlowParticles({ points, color, power = 0, speed = 1 }) {
  const COUNT = 8
  const meshRefs = useRef([])
  const phases = useRef(Array.from({ length: COUNT }, (_, i) => i / COUNT))
  const active = power > 0.1

  // Build a CatmullRomCurve3 from the waypoints
  const curve = useMemo(() => {
    const vecs = points.map(p => new THREE.Vector3(...p))
    return new THREE.CatmullRomCurve3(vecs, false, 'catmullrom', 0.0)
  }, [points])

  useFrame((_, dt) => {
    if (!active) {
      meshRefs.current.forEach(m => { if (m) m.visible = false })
      return
    }
    for (let i = 0; i < COUNT; i++) {
      phases.current[i] = (phases.current[i] + dt * speed * 0.35) % 1
      const pt = curve.getPoint(phases.current[i])
      const m = meshRefs.current[i]
      if (m) {
        m.position.copy(pt)
        m.visible = true
      }
    }
  })

  return (
    <>
      {Array.from({ length: COUNT }, (_, i) => (
        <mesh key={i} ref={el => { meshRefs.current[i] = el }} visible={false}>
          <sphereGeometry args={[0.09, 7, 7]} />
          <meshStandardMaterial
            color={color}
            emissive={new THREE.Color(color)}
            emissiveIntensity={2.0}
            toneMapped={false}
          />
        </mesh>
      ))}
    </>
  )
}

// ─── Busbar conductor segment ─────────────────────────────────────────────────
function BusbarSegment({ from, to, color, power = 0 }) {
  const mid = [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2, (from[2] + to[2]) / 2]
  const len = Math.sqrt(
    (to[0] - from[0]) ** 2 + (to[1] - from[1]) ** 2 + (to[2] - from[2]) ** 2
  )
  const dx = to[0] - from[0]
  const dz = to[2] - from[2]
  const angle = Math.atan2(dx, dz)
  const isZ = Math.abs(dz) > Math.abs(dx)
  const active = power > 0.1

  return (
    <group>
      {/* Conductor duct */}
      <mesh position={mid} rotation={[0, isZ ? 0 : Math.PI / 2, 0]} castShadow>
        <boxGeometry args={[0.14, 0.14, len]} />
        <meshStandardMaterial
          color={active ? color : '#1e3a5f'}
          emissive={active ? new THREE.Color(color) : new THREE.Color(0, 0, 0)}
          emissiveIntensity={active ? 0.4 : 0}
          metalness={0.6}
          roughness={0.3}
        />
        <Edges color={active ? color : '#334155'} threshold={15} />
      </mesh>
    </group>
  )
}

// ─── Junction node ─────────────────────────────────────────────────────────────
function Junction({ position, color, power = 0 }) {
  const ref = useRef()
  useFrame(({ clock }) => {
    if (ref.current && power > 0.1) {
      ref.current.rotation.y = clock.elapsedTime * 1.2
    }
  })
  return (
    <group position={position}>
      <mesh ref={ref}>
        <torusGeometry args={[0.22, 0.045, 8, 20]} />
        <meshStandardMaterial
          color={color}
          emissive={new THREE.Color(color)}
          emissiveIntensity={power > 0.1 ? 1.0 : 0.1}
          metalness={0.5}
          toneMapped={false}
        />
      </mesh>
      <mesh>
        <sphereGeometry args={[0.08, 8, 8]} />
        <meshStandardMaterial
          color="#ffffff"
          emissive={new THREE.Color('#ffffff')}
          emissiveIntensity={power > 0.1 ? 1.5 : 0.2}
          toneMapped={false}
        />
      </mesh>
      {power > 0.1 && (
        <pointLight color={color} intensity={0.8} distance={3} />
      )}
    </group>
  )
}

// ─── Main busbar layout ─────────────────────────────────────────────────────
export default function BusbarCorridor({ stepData }) {
  if (!stepData) return null
  const { p_pv, p_hydro, p_gen, p_bat, p_load, p_flex = 0, p_unmet = 0 } = stepData
  const totalLoad = p_load + p_flex

  const BUS_Y = 0.55   // height of busbar

  // ── Main horizontal busbar (runs left-right at Z = -2) ──────────────────
  // Cyan conductor: from hydro side (left) across to solar (right)
  // Orange conductor: from battery/gen up to load
  const cyanPts  = [[-8, BUS_Y, -2], [-3, BUS_Y, -2], [0, BUS_Y, -2], [3, BUS_Y, -2], [7, BUS_Y, -2]]
  const orangePts = [[0, BUS_Y, -2], [0, BUS_Y, 0],   [0, BUS_Y, 2]]

  // Branch: hydro → main bus
  const hydroBranch = [[-6, BUS_Y, -4], [-6, BUS_Y, -2], [-3, BUS_Y, -2]]
  // Branch: solar → main bus
  const solarBranch = [[5, BUS_Y, -4], [5, BUS_Y, -2], [3, BUS_Y, -2]]
  // Branch: BESS → bus node
  const bessBranch  = [[-2.5, BUS_Y, 1], [-2.5, BUS_Y, -0.5], [0, BUS_Y, -0.5], [0, BUS_Y, -2]]
  // Branch: Gen → bus node
  const genBranch   = [[2, BUS_Y, 1], [2, BUS_Y, -0.5], [0, BUS_Y, -0.5]]
  // Branch: bus → houses (bottom strip z≈7.5, right side x≈7.5)
  const bottomHouses1 = [[0, BUS_Y, -2], [0, BUS_Y, 2], [-3.5, BUS_Y, 5], [-3.5, BUS_Y, 7.5]]
  const bottomHouses2 = [[-3.5, BUS_Y, 5], [-0.5, BUS_Y, 5], [-0.5, BUS_Y, 7.5]]
  const bottomHouses3 = [[-0.5, BUS_Y, 5], [2.5, BUS_Y, 5], [2.5, BUS_Y, 7.5]]
  const bottomHouses4 = [[2.5, BUS_Y, 5], [5.5, BUS_Y, 5], [5.5, BUS_Y, 7.5]]
  // Right + top-right houses
  const rightHouses  = [[0, BUS_Y, -2], [3, BUS_Y, -2], [7, BUS_Y, -2], [7.5, BUS_Y, 2.5]]
  const topRightH1   = [[7, BUS_Y, -2], [7, BUS_Y, -6.5]]
  const topRightH2   = [[3, BUS_Y, -2], [3.5, BUS_Y, -8.5]]

  const CYAN   = '#22d3ee'
  const ORANGE = '#f59e0b'
  const GREEN  = '#4ade80'

  return (
    <group>
      {/* ── Floor label ── */}
      <Text
        position={[0, 0.02, -2.6]}
        rotation={[-Math.PI / 2, 0, 0]}
        fontSize={0.28}
        color={CYAN}
        anchorX="center"
        font={undefined}
      >
        AC BUSBAR 400V
      </Text>

      {/* ── Main busbar physical ducts ── */}
      {/* Cyan main horizontal */}
      <BusbarSegment from={[-8, BUS_Y, -2]} to={[7, BUS_Y, -2]}   color={CYAN}   power={p_hydro + p_pv} />
      {/* Orange vertical spine */}
      <BusbarSegment from={[0, BUS_Y, -2]}  to={[0, BUS_Y, 2]}    color={ORANGE} power={totalLoad} />

      {/* Feed branches */}
      <BusbarSegment from={[-6, BUS_Y, -4]} to={[-6, BUS_Y, -2]}  color={CYAN}   power={p_hydro} />
      <BusbarSegment from={[5, BUS_Y, -4]}  to={[5, BUS_Y, -2]}   color={CYAN}   power={p_pv} />
      <BusbarSegment from={[-2.5, BUS_Y, 1]} to={[0, BUS_Y, -2]}  color={p_bat < -0.05 ? CYAN : ORANGE} power={Math.abs(p_bat)} />
      <BusbarSegment from={[2, BUS_Y, 1]}   to={[0, BUS_Y, -2]}   color={ORANGE} power={p_gen} />

      {/* Load branches to houses — bottom strip + right */}
      <BusbarSegment from={[0, BUS_Y, 2]}   to={[0, BUS_Y, 5]}    color={GREEN} power={totalLoad} />
      <BusbarSegment from={[0, BUS_Y, 5]}   to={[-3.5, BUS_Y, 5]} color={GREEN} power={totalLoad} />
      <BusbarSegment from={[0, BUS_Y, 5]}   to={[2.5,  BUS_Y, 5]} color={GREEN} power={totalLoad} />
      <BusbarSegment from={[2.5, BUS_Y, 5]} to={[5.5,  BUS_Y, 5]} color={GREEN} power={totalLoad} />
      <BusbarSegment from={[-3.5,BUS_Y, 5]} to={[-3.5, BUS_Y, 7.5]} color={GREEN} power={totalLoad} />
      <BusbarSegment from={[0,  BUS_Y, 5]}  to={[-0.5, BUS_Y, 7.5]} color={GREEN} power={totalLoad} />
      <BusbarSegment from={[2.5, BUS_Y, 5]} to={[2.5,  BUS_Y, 7.5]} color={GREEN} power={totalLoad} />
      <BusbarSegment from={[5.5, BUS_Y, 5]} to={[5.5,  BUS_Y, 7.5]} color={GREEN} power={totalLoad} />
      <BusbarSegment from={[3, BUS_Y, -2]}  to={[7.5,  BUS_Y, 2.5]} color={GREEN} power={totalLoad} />
      <BusbarSegment from={[7, BUS_Y, -2]}  to={[7.0,  BUS_Y, -6.5]} color={GREEN} power={totalLoad} />
      <BusbarSegment from={[3, BUS_Y, -2]}  to={[3.5,  BUS_Y, -8.5]} color={GREEN} power={totalLoad} />

      {/* ── Junction nodes ── */}
      <Junction position={[0,  BUS_Y, -2]} color={CYAN}   power={p_hydro + p_pv + p_gen} />
      <Junction position={[-6, BUS_Y, -2]} color={CYAN}   power={p_hydro} />
      <Junction position={[5,  BUS_Y, -2]} color={CYAN}   power={p_pv} />
      <Junction position={[0,  BUS_Y,  0]} color={ORANGE} power={totalLoad} />

      {/* ── Animated flow particles ── */}
      {/* Hydro → main bus */}
      <FlowParticles points={hydroBranch} color={CYAN}   power={p_hydro} speed={p_hydro / 4} />
      {/* Solar → main bus */}
      <FlowParticles points={solarBranch} color={CYAN}   power={p_pv}    speed={p_pv / 4} />
      {/* BESS feed */}
      <FlowParticles points={bessBranch}  color={p_bat < -0.05 ? CYAN : ORANGE} power={Math.abs(p_bat)} speed={Math.abs(p_bat) / 4} />
      {/* Gen feed */}
      <FlowParticles points={genBranch}   color={ORANGE} power={p_gen}   speed={p_gen / 6} />
      {/* Main bus left→right */}
      <FlowParticles points={cyanPts}     color={CYAN}   power={p_pv + p_hydro} speed={(p_pv + p_hydro) / 8} />
      {/* Bus → load */}
      <FlowParticles points={orangePts}   color={ORANGE} power={totalLoad}  speed={totalLoad / 6} />
      {/* Load to houses — new bottom/right positions */}
      <FlowParticles points={bottomHouses1} color={GREEN} power={totalLoad} speed={totalLoad / 7} />
      <FlowParticles points={bottomHouses2} color={GREEN} power={totalLoad} speed={totalLoad / 7} />
      <FlowParticles points={bottomHouses3} color={GREEN} power={totalLoad} speed={totalLoad / 7} />
      <FlowParticles points={bottomHouses4} color={GREEN} power={totalLoad} speed={totalLoad / 7} />
      <FlowParticles points={rightHouses}   color={GREEN} power={totalLoad} speed={totalLoad / 7} />
      <FlowParticles points={topRightH1}    color={GREEN} power={totalLoad} speed={totalLoad / 7} />
      <FlowParticles points={topRightH2}    color={GREEN} power={totalLoad} speed={totalLoad / 7} />

      {/* ── Arrow direction markers on main bus ── */}
      {[-4, -2, 0, 2, 4].map((x, i) => (
        <mesh key={i} position={[x, BUS_Y + 0.12, -2]} rotation={[0, Math.PI / 2, 0]}>
          <coneGeometry args={[0.07, 0.18, 6]} />
          <meshBasicMaterial color={CYAN} transparent opacity={0.6} />
        </mesh>
      ))}
      {[0, 1].map((z, i) => (
        <mesh key={i} position={[0, BUS_Y + 0.12, z]} rotation={[0, 0, 0]}>
          <coneGeometry args={[0.07, 0.18, 6]} />
          <meshBasicMaterial color={ORANGE} transparent opacity={0.6} />
        </mesh>
      ))}
    </group>
  )
}
