import { useRef, useEffect, Suspense } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, GizmoHelper, GizmoViewport, Grid } from '@react-three/drei'
import * as THREE from 'three'
import ErrorBoundary from './ErrorBoundary.jsx'
import CADFloor from './CADFloor.jsx'
import HydroTurbine from './HydroTurbine.jsx'
import BatteryStorage from './BatteryStorage.jsx'
import GeneratorUnit from './GeneratorUnit.jsx'
import SolarArray from './SolarArray.jsx'
import VillageCluster from './VillageCluster.jsx'
import BusbarCorridor from './BusbarCorridor.jsx'

const CAM_PRESETS = {
  // River [-6,0,-4] = top-left, Solar [5,0,-4] = top-right, BESS cutaway faces +Z (south)
  // Camera from south-east high angle: river goes top-left, solar top-right in view
  overview:  { position: [12, 15, 20],  target: [-0.5, 0, -1] },
  renewable: { position: [-8, 10, 4],   target: [-4, 0, -4] },
  bess:      { position: [2, 8, 10],    target: [-0.5, 0.5, 1] },
}

function SceneContent({ stepData, meta, camPreset, scenarioKey }) {
  const controlsRef = useRef()

  useEffect(() => {
    if (!controlsRef.current) return
    const p = CAM_PRESETS[camPreset] || CAM_PRESETS.overview
    controlsRef.current.object.position.set(...p.position)
    controlsRef.current.target.set(...p.target)
    controlsRef.current.update()
  }, [camPreset])

  if (!stepData) return null

  return (
    <>
      {/* Studio lighting — bright, even, CAD-style */}
      <ambientLight intensity={0.9} color="#e8f0ff" />
      <directionalLight
        position={[12, 20, 10]}
        intensity={1.3}
        castShadow
        shadow-mapSize-width={2048}
        shadow-mapSize-height={2048}
        shadow-camera-left={-20}
        shadow-camera-right={20}
        shadow-camera-top={20}
        shadow-camera-bottom={-20}
        shadow-bias={-0.001}
        color="#ffffff"
      />
      <directionalLight position={[-8, 12, -6]} intensity={0.5} color="#c8d8f0" />
      <hemisphereLight skyColor="#c8d8ff" groundColor="#1e3a5f" intensity={0.4} />

      {/* CAD floor + grid */}
      <CADFloor />

      {/* Scene components */}
      <HydroTurbine p_hydro={stepData.p_hydro} maxHydro={6} />
      <BatteryStorage soc={stepData.soc} p_bat={stepData.p_bat} />
      <GeneratorUnit p_gen={stepData.p_gen} gen_on={stepData.gen_on} />
      <SolarArray p_pv={stepData.p_pv} />
      <VillageCluster p_unmet={stepData.p_unmet} hour={stepData.hour} />
      <BusbarCorridor stepData={stepData} />

      <OrbitControls
        ref={controlsRef}
        enableDamping
        dampingFactor={0.07}
        minPolarAngle={0.2}
        maxPolarAngle={Math.PI / 2.2}
        minDistance={6}
        maxDistance={50}
        makeDefault
      />

      <GizmoHelper alignment="bottom-left" margin={[60, 60]}>
        <GizmoViewport
          axisColors={['#ef4444', '#4ade80', '#3b82f6']}
          labelColor="white"
        />
      </GizmoHelper>
    </>
  )
}

export default function Scene3D({ stepData, meta, camPreset, scenarioKey }) {
  return (
    <ErrorBoundary>
      <Canvas
        shadows
        camera={{ position: [12, 15, 20], fov: 40, near: 0.1, far: 300 }}
        style={{ position: 'fixed', inset: 0 }}
        gl={{
          antialias: true,
          toneMapping: THREE.ACESFilmicToneMapping,
          toneMappingExposure: 1.05,
        }}
      >
        <color attach="background" args={['#0d1722']} />
        <Suspense fallback={null}>
          <SceneContent
            stepData={stepData}
            meta={meta}
            camPreset={camPreset}
            scenarioKey={scenarioKey}
          />
        </Suspense>
      </Canvas>
    </ErrorBoundary>
  )
}
