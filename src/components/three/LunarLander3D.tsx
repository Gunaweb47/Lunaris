import { useEffect, useMemo } from 'react';
import * as THREE from 'three';
import { ImageAnalysisResult, LandingCandidate, LunarSiteConfig } from '../../types/lunar';
import { sampleSurfaceHeight, sampleSurfaceSlopeDeg } from '../../engine/lunarTerrain';

function createLanderLabelTexture(text: string): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 384;
  canvas.height = 56;
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  ctx.fillStyle = 'rgba(9, 6, 18, 0.94)';
  ctx.strokeStyle = 'rgba(192, 132, 252, 0.9)';
  ctx.lineWidth = 3;
  ctx.fillRect(4, 6, canvas.width - 8, canvas.height - 12);
  ctx.strokeRect(4, 6, canvas.width - 8, canvas.height - 12);

  ctx.font = '600 22px "IBM Plex Mono", ui-monospace, monospace';
  ctx.fillStyle = '#e9d5ff';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, canvas.width / 2, canvas.height / 2 + 1);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

interface LunarLander3DProps {
  siteId: LunarSiteConfig['id'];
  imageAnalysis?: ImageAnalysisResult | null;
  lander: LandingCandidate;
  alternatives?: LandingCandidate[];
  showLabel?: boolean;
  scale?: number;
}

export function LunarLander3D({
  siteId,
  imageAnalysis = null,
  lander,
  alternatives = [],
  showLabel = true,
  scale = 1.15,
}: LunarLander3DProps) {
  const materials = useMemo(() => {
    const kaptonGold = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#d4942a'),
      metalness: 0.86,
      roughness: 0.24,
      clearcoat: 0.4,
      clearcoatRoughness: 0.22,
    });
    const brushedTitanium = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#c7d2df'),
      metalness: 0.78,
      roughness: 0.3,
    });
    const darkCarbon = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#1a2230'),
      metalness: 0.38,
      roughness: 0.64,
    });
    const solarPanel = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#0f274a'),
      metalness: 0.45,
      roughness: 0.16,
      clearcoat: 0.85,
    });
    const rampBeacon = new THREE.MeshStandardMaterial({
      color: new THREE.Color('#22d3ee'),
      emissive: new THREE.Color('#06b6d4'),
      emissiveIntensity: 0.85,
      metalness: 0.2,
      roughness: 0.2,
    });
    const padHalo = new THREE.MeshBasicMaterial({
      color: new THREE.Color('#c084fc'),
      transparent: true,
      opacity: 0.92,
      side: THREE.DoubleSide,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    const egressArrow = new THREE.MeshBasicMaterial({
      color: new THREE.Color('#10b981'),
      transparent: true,
      opacity: 0.9,
      side: THREE.DoubleSide,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    const altHalo = new THREE.MeshBasicMaterial({
      color: new THREE.Color('#a855f7'),
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
    });
    return {
      kaptonGold,
      brushedTitanium,
      darkCarbon,
      solarPanel,
      rampBeacon,
      padHalo,
      egressArrow,
      altHalo,
    };
  }, []);

  const labelTexture = useMemo(
    () => (showLabel ? createLanderLabelTexture(`OPT LANDER · ${lander.compassLabel}`) : null),
    [showLabel, lander.compassLabel]
  );

  useEffect(() => {
    return () => {
      Object.values(materials).forEach((m) => m.dispose());
    };
  }, [materials]);

  useEffect(() => {
    return () => {
      labelTexture?.dispose();
    };
  }, [labelTexture]);

  const { position, quaternion } = useMemo(() => {
    const gy = sampleSurfaceHeight(siteId, lander.centerX, lander.centerZ, imageAnalysis);
    const { gradX, gradZ } = sampleSurfaceSlopeDeg(
      siteId,
      lander.centerX,
      lander.centerZ,
      imageAnalysis,
      1.8
    );

    const up = new THREE.Vector3(-gradX, 1, -gradZ).normalize();
    const fwd = new THREE.Vector3(Math.sin(lander.yawRad), 0, Math.cos(lander.yawRad)).normalize();
    const right = new THREE.Vector3().crossVectors(up, fwd).normalize();
    const alignedFwd = new THREE.Vector3().crossVectors(right, up).normalize();

    const mat = new THREE.Matrix4().makeBasis(right, up, alignedFwd);
    const q = new THREE.Quaternion().setFromRotationMatrix(mat);
    return {
      position: [lander.centerX, gy + 0.04, lander.centerZ] as [number, number, number],
      quaternion: q,
    };
  }, [siteId, imageAnalysis, lander.centerX, lander.centerZ, lander.yawRad]);

  // 4 splayed landing legs positioned at 45°, 135°, 225°, 315° so +Z egress ramp stays completely unobstructed
  const legAngles = useMemo(
    () => [Math.PI * 0.25, Math.PI * 0.75, Math.PI * 1.25, Math.PI * 1.75],
    []
  );

  return (
    <>
      <group position={position} quaternion={quaternion}>
        {/* Ground Touchdown Zone Purple Halo & Egress Direction Arrow */}
        <mesh position={[0, 0.08, 0]} rotation={[-Math.PI / 2, 0, 0]} material={materials.padHalo}>
          <ringGeometry args={[2.55, 2.95, 48]} />
        </mesh>

        {/* Egress Corridor Vector Strip extending along +Z */}
        <mesh position={[0, 0.09, 3.65]} rotation={[-Math.PI / 2, 0, 0]} material={materials.egressArrow}>
          <planeGeometry args={[0.58, 1.9]} />
        </mesh>
        <group position={[0, 0.1, 4.85]} rotation={[-Math.PI / 2, 0, 0]}>
          <mesh rotation={[0, 0, -Math.PI / 2]} material={materials.egressArrow}>
            <circleGeometry args={[0.72, 3]} />
          </mesh>
        </group>

        <group scale={[scale, scale, scale]}>
          {/* 1. Primary Silhouette: Octagonal Gold-Kapton Descent Stage */}
          <mesh
            position={[0, 0.96, 0]}
            rotation={[0, Math.PI / 8, 0]}
            material={materials.kaptonGold}
            castShadow
            receiveShadow
          >
            <cylinderGeometry args={[0.98, 1.06, 0.66, 8]} />
          </mesh>

          {/* 2. Upper Avionics & Instrumentation Deck */}
          <mesh
            position={[0, 1.42, 0]}
            rotation={[0, Math.PI / 8, 0]}
            material={materials.brushedTitanium}
            castShadow
          >
            <cylinderGeometry args={[0.78, 0.92, 0.28, 8]} />
          </mesh>

          {/* 3. Central Gimbaled Descent Engine Nozzle */}
          <mesh position={[0, 0.44, 0]} material={materials.darkCarbon} castShadow>
            <cylinderGeometry args={[0.24, 0.44, 0.42, 16]} />
          </mesh>

          {/* 4. Four Articulated Landing Legs & Dish Footpads */}
          {legAngles.map((ang, idx) => {
            const footR = 1.62;
            const fx = Math.sin(ang) * footR;
            const fz = Math.cos(ang) * footR;
            return (
              <group key={idx}>
                {/* Upper angled strut */}
                <mesh
                  position={[fx * 0.68, 0.56, fz * 0.68]}
                  rotation={[0, ang, 0]}
                  material={materials.brushedTitanium}
                  castShadow
                >
                  <boxGeometry args={[0.1, 0.1, 1.12]} />
                </mesh>
                {/* Vertical shock-absorber strut */}
                <mesh
                  position={[fx * 0.88, 0.44, fz * 0.88]}
                  rotation={[Math.cos(ang) * 0.36, 0, -Math.sin(ang) * 0.36]}
                  material={materials.kaptonGold}
                  castShadow
                >
                  <cylinderGeometry args={[0.055, 0.065, 0.96, 8]} />
                </mesh>
                {/* Dish Footpad planted flush */}
                <mesh position={[fx, 0.04, fz]} material={materials.brushedTitanium} castShadow>
                  <cylinderGeometry args={[0.26, 0.32, 0.07, 16]} />
                </mesh>
              </group>
            );
          })}

          {/* 5. Deployed Forward Rover Egress Ramp (+Z direction) */}
          <group position={[0, 0, 0]}>
            {/* Sloped ramp deck from payload bay edge (z=0.86, y=0.72) down to regolith (z=2.62, y=0.04) */}
            <mesh
              position={[0, 0.38, 1.74]}
              rotation={[0.37, 0, 0]}
              material={materials.brushedTitanium}
              castShadow
              receiveShadow
            >
              <boxGeometry args={[0.78, 0.05, 1.9]} />
            </mesh>
            {/* Left & Right Ramp Guide Rails */}
            {[-0.38, 0.38].map((rx, rIdx) => (
              <mesh
                key={rIdx}
                position={[rx, 0.43, 1.74]}
                rotation={[0.37, 0, 0]}
                material={materials.darkCarbon}
                castShadow
              >
                <boxGeometry args={[0.04, 0.08, 1.9]} />
              </mesh>
            ))}
            {/* Illuminated Cyan Egress Threshold Strip */}
            <mesh position={[0, 0.06, 2.66]} material={materials.rampBeacon}>
              <boxGeometry args={[0.82, 0.04, 0.12]} />
            </mesh>
          </group>

          {/* 6. Port & Starboard Solar Wing Arrays */}
          {[-1.16, 1.16].map((sx, sIdx) => (
            <mesh
              key={sIdx}
              position={[sx, 1.32, -0.15]}
              rotation={[0.25, 0, sx < 0 ? 0.18 : -0.18]}
              material={materials.solarPanel}
              castShadow
            >
              <boxGeometry args={[0.62, 0.04, 0.88]} />
            </mesh>
          ))}

          {/* 7. High-Gain S-Band Dish & Telemetry Mast */}
          <group position={[-0.25, 1.72, -0.25]}>
            <mesh position={[0, -0.1, 0]} material={materials.brushedTitanium}>
              <cylinderGeometry args={[0.035, 0.045, 0.34, 8]} />
            </mesh>
            <mesh position={[0, 0.1, 0]} rotation={[0.45, 0, 0]} material={materials.brushedTitanium} castShadow>
              <cylinderGeometry args={[0.34, 0.05, 0.1, 16, 1, true]} />
            </mesh>
            <mesh position={[0, 0.24, 0.05]} material={materials.rampBeacon}>
              <sphereGeometry args={[0.05, 10, 10]} />
            </mesh>
          </group>
        </group>

        {showLabel && labelTexture && (
          <sprite position={[0, 3.1, 0]} scale={[5.2, 0.76, 1]}>
            <spriteMaterial map={labelTexture} transparent depthTest={false} />
          </sprite>
        )}
      </group>

      {/* Secondary Backup Landing Pad Rings */}
      {alternatives.map((alt, i) => {
        const ay = sampleSurfaceHeight(siteId, alt.centerX, alt.centerZ, imageAnalysis);
        return (
          <mesh
            key={`alt-pad-${i}`}
            position={[alt.centerX, ay + 0.08, alt.centerZ]}
            rotation={[-Math.PI / 2, 0, 0]}
            material={materials.altHalo}
          >
            <ringGeometry args={[2.2, 2.42, 36]} />
          </mesh>
        );
      })}
    </>
  );
}
