import { useMemo } from 'react'
import { Grid } from '@react-three/drei'
import * as THREE from 'three'

export default function CADFloor() {
  return (
    <>
      {/* Base floor plane */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.02, 0]} receiveShadow>
        <planeGeometry args={[60, 60]} />
        <meshStandardMaterial color="#111d2b" roughness={0.95} metalness={0.0} />
      </mesh>

      {/* Minor grid lines */}
      <Grid
        position={[0, 0, 0]}
        args={[60, 60]}
        cellSize={1}
        cellThickness={0.4}
        cellColor="#1e3a5f"
        sectionSize={5}
        sectionThickness={0.8}
        sectionColor="#1e4976"
        fadeDistance={45}
        fadeStrength={1.5}
        followCamera={false}
        infiniteGrid={false}
      />

      {/* Coordinate origin marker */}
      <group position={[0, 0.01, 0]}>
        {/* X axis */}
        <mesh position={[1.5, 0, 0]}>
          <boxGeometry args={[3, 0.04, 0.04]} />
          <meshBasicMaterial color="#ef4444" />
        </mesh>
        {/* Z axis */}
        <mesh position={[0, 0, 1.5]}>
          <boxGeometry args={[0.04, 0.04, 3]} />
          <meshBasicMaterial color="#3b82f6" />
        </mesh>
        {/* Origin dot */}
        <mesh>
          <sphereGeometry args={[0.08, 8, 8]} />
          <meshBasicMaterial color="#ffffff" />
        </mesh>
      </group>
    </>
  )
}
