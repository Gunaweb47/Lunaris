import { useFrame } from '@react-three/fiber';
import { useEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { ImageAnalysisResult, LunarSiteConfig, RouteWaypoint } from '../../types/lunar';
import { sampleSurfaceHeight } from '../../engine/lunarTerrain';

interface LunarRover3DProps {
  siteId: LunarSiteConfig['id'];
  imageAnalysis?: ImageAnalysisResult | null;
  waypoints: RouteWaypoint[];
  progress: number; // 0..1 along route
  isPlaying: boolean;
  speedMultiplier: number;
  onProgressChange?: (next: number) => void;
  onReachGoal?: () => void;
  scale?: number;
}

const _pos = new THREE.Vector3();
const _nextPos = new THREE.Vector3();
const _dir = new THREE.Vector3();

export function LunarRover3D({
  siteId,
  imageAnalysis = null,
  waypoints,
  progress,
  isPlaying,
  speedMultiplier,
  onProgressChange,
  onReachGoal,
  scale = 1,
}: LunarRover3DProps) {
  const groupRef = useRef<THREE.Group>(null);
  const wheelRefs = useRef<(THREE.Group | null)[]>([]);
  const dishRef = useRef<THREE.Group>(null);
  const internalProgress = useRef(progress);
  const lastReportRef = useRef(0);

  // Keep internal ref synced when user resets or drags scrubber (outside render phase)
  useEffect(() => {
    if (!isPlaying && Math.abs(internalProgress.current - progress) > 0.002) {
      internalProgress.current = progress;
    }
  }, [isPlaying, progress]);

  const materials = useMemo(() => {
    const kaptonGold = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#c88a2b'),
      metalness: 0.85,
      roughness: 0.24,
      clearcoat: 0.35,
      clearcoatRoughness: 0.25,
    });
    const brushedTitanium = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#b6c2cf'),
      metalness: 0.78,
      roughness: 0.32,
    });
    const darkCarbon = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#1d2430'),
      metalness: 0.35,
      roughness: 0.65,
    });
    const solarDeck = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#0f2342'),
      metalness: 0.45,
      roughness: 0.18,
      clearcoat: 0.85,
    });
    const navLens = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#22d3ee'),
      emissive: new THREE.Color('#06b6d4'),
      emissiveIntensity: 0.65,
      metalness: 0.2,
      roughness: 0.15,
    });
    return { kaptonGold, brushedTitanium, darkCarbon, solarDeck, navLens };
  }, []);

  useEffect(() => {
    return () => {
      Object.values(materials).forEach((m) => m.dispose());
    };
  }, [materials]);

  const wheelPositions: [number, number, number][] = useMemo(
    () => [
      [-0.78, 0.26, -0.82],
      [0.78, 0.26, -0.82],
      [-0.84, 0.26, 0.0],
      [0.84, 0.26, 0.0],
      [-0.78, 0.26, 0.82],
      [0.78, 0.26, 0.82],
    ],
    []
  );

  useFrame((_, delta) => {
    if (!groupRef.current || waypoints.length === 0) return;

    let currentP = internalProgress.current;
    if (isPlaying && waypoints.length > 1) {
      const routeStepRate = (0.045 * speedMultiplier) / Math.max(1, waypoints.length * 0.06);
      currentP = Math.min(1, currentP + delta * routeStepRate);
      internalProgress.current = currentP;
      const now = performance.now();
      if (now - lastReportRef.current > 100 || currentP >= 1) {
        lastReportRef.current = now;
        onProgressChange?.(currentP);
      }
      if (currentP >= 1) {
        onReachGoal?.();
      }
    }

    // Interpolate world position along polyline waypoints
    const segTotal = Math.max(1, waypoints.length - 1);
    const exactIdx = currentP * segTotal;
    const idx = Math.min(segTotal - 1, Math.floor(exactIdx));
    const frac = exactIdx - idx;

    const wpA = waypoints[idx];
    const wpB = waypoints[Math.min(waypoints.length - 1, idx + 1)];

    const wx = THREE.MathUtils.lerp(wpA.x, wpB.x, frac);
    const wz = THREE.MathUtils.lerp(wpA.z, wpB.z, frac);
    const wy = sampleSurfaceHeight(siteId, wx, wz, imageAnalysis);

    _pos.set(wx, wy, wz);
    groupRef.current.position.copy(_pos);

    // Orient heading and pitch smoothly to terrain slope
    if (waypoints.length > 1) {
      const lookIdx = Math.min(waypoints.length - 1, idx + 1);
      const lookWp = waypoints[lookIdx];
      const targetX = lookWp.x === wx && lookWp.z === wz && idx > 0 ? wx + (wx - waypoints[idx - 1].x) : lookWp.x;
      const targetZ = lookWp.x === wx && lookWp.z === wz && idx > 0 ? wz + (wz - waypoints[idx - 1].z) : lookWp.z;
      const targetY = sampleSurfaceHeight(siteId, targetX, targetZ, imageAnalysis);

      _nextPos.set(targetX, targetY, targetZ);
      _dir.subVectors(_nextPos, _pos);
      if (_dir.lengthSq() > 0.0001) {
        const targetYaw = Math.atan2(_dir.x, _dir.z);
        const yawDiff = Math.atan2(
          Math.sin(targetYaw - groupRef.current.rotation.y),
          Math.cos(targetYaw - groupRef.current.rotation.y)
        );
        const horizDist = Math.hypot(_dir.x, _dir.z);
        const pitch = -Math.atan2(_dir.y, Math.max(0.1, horizDist));
        groupRef.current.rotation.y = THREE.MathUtils.damp(
          groupRef.current.rotation.y,
          groupRef.current.rotation.y + yawDiff,
          8,
          delta
        );
        groupRef.current.rotation.x = THREE.MathUtils.damp(groupRef.current.rotation.x, pitch, 8, delta);
      }
    }

    // Rotate 6 cleated wheels when moving
    if (isPlaying) {
      for (const w of wheelRefs.current) {
        if (w) w.rotation.x += delta * 4.2 * speedMultiplier;
      }
    }

    // Gentle high-gain antenna Earth-tracking micro-sweep
    if (dishRef.current) {
      dishRef.current.rotation.y = Math.sin(performance.now() * 0.0007) * 0.35;
    }
  });

  if (waypoints.length === 0) return null;

  const initWp = waypoints[0];
  const initY = sampleSurfaceHeight(siteId, initWp.x, initWp.z, imageAnalysis);

  return (
    <group
      ref={groupRef}
      position={[initWp.x, initY, initWp.z]}
      scale={[scale, scale, scale]}
    >
      {/* 1. Primary Silhouette: Warm Gold Kapton Thermal Chassis */}
      <mesh
        position={[0, 0.72, 0]}
        material={materials.kaptonGold}
        castShadow
        receiveShadow
      >
        <boxGeometry args={[1.15, 0.44, 1.48]} />
      </mesh>

      {/* 2. Top Photovoltaic Solar Deck */}
      <mesh
        position={[0, 0.97, -0.05]}
        rotation={[-0.08, 0, 0]}
        material={materials.solarDeck}
        castShadow
      >
        <boxGeometry args={[1.38, 0.05, 1.56]} />
      </mesh>

      {/* 3. Lower Structural Skid / Belly Pan */}
      <mesh position={[0, 0.46, 0]} material={materials.darkCarbon} castShadow>
        <boxGeometry args={[0.92, 0.12, 1.24]} />
      </mesh>

      {/* 4 & 5. Left & Right Rocker-Bogie Titanium Suspension Beams */}
      {[-0.72, 0.72].map((sx, sideIdx) => (
        <group key={sideIdx} position={[sx, 0.48, 0]}>
          <mesh rotation={[0.25, 0, 0]} position={[0, 0, 0.38]} material={materials.brushedTitanium} castShadow>
            <boxGeometry args={[0.07, 0.07, 0.96]} />
          </mesh>
          <mesh rotation={[-0.25, 0, 0]} position={[0, 0, -0.38]} material={materials.brushedTitanium} castShadow>
            <boxGeometry args={[0.07, 0.07, 0.96]} />
          </mesh>
        </group>
      ))}

      {/* 6. Six Cleated Lunar Mesh Wheels */}
      {wheelPositions.map((pos, idx) => (
        <group
          key={idx}
          ref={(el) => {
            wheelRefs.current[idx] = el;
          }}
          position={pos}
        >
          <mesh rotation={[0, 0, Math.PI / 2]} material={materials.darkCarbon} castShadow>
            <cylinderGeometry args={[0.25, 0.25, 0.22, 14]} />
          </mesh>
          <mesh rotation={[0, 0, Math.PI / 2]} material={materials.brushedTitanium}>
            <cylinderGeometry args={[0.14, 0.14, 0.24, 10]} />
          </mesh>
        </group>
      ))}

      {/* 7. Forward NavCam Sensor Mast */}
      <mesh position={[0, 1.26, 0.56]} material={materials.brushedTitanium} castShadow>
        <cylinderGeometry args={[0.045, 0.055, 0.58, 10]} />
      </mesh>

      {/* 8. Stereo NavCam Head & Cyan Optical Lenses */}
      <group position={[0, 1.56, 0.60]}>
        <mesh material={materials.brushedTitanium} castShadow>
          <boxGeometry args={[0.42, 0.16, 0.18]} />
        </mesh>
        <mesh position={[-0.11, 0, 0.095]} rotation={[Math.PI / 2, 0, 0]} material={materials.navLens}>
          <cylinderGeometry args={[0.045, 0.045, 0.03, 12]} />
        </mesh>
        <mesh position={[0.11, 0, 0.095]} rotation={[Math.PI / 2, 0, 0]} material={materials.navLens}>
          <cylinderGeometry args={[0.045, 0.045, 0.03, 12]} />
        </mesh>
      </group>

      {/* 9. Rear High-Gain Dish Antenna */}
      <group ref={dishRef} position={[-0.36, 1.24, -0.52]}>
        <mesh position={[0, -0.14, 0]} material={materials.brushedTitanium}>
          <cylinderGeometry args={[0.025, 0.03, 0.28, 8]} />
        </mesh>
        <mesh rotation={[0.45, 0, 0]} material={materials.brushedTitanium} castShadow>
          <cylinderGeometry args={[0.26, 0.04, 0.09, 16, 1, true]} />
        </mesh>
      </group>
    </group>
  );
}
