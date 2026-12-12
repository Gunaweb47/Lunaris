import { Line, OrbitControls, Stars } from '@react-three/drei';
import { Canvas, ThreeEvent, useFrame, useThree } from '@react-three/fiber';
import { Component, ReactNode, useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import {
  BoulderRecord,
  HazardCell,
  ImageAnalysisResult,
  LunarSiteConfig,
  OptimalLandingSolution,
  RoverRouteResult,
  TerrainVisMode,
} from '../../types/lunar';
import {
  CELL_SIZE_M,
  GRID_DIM,
  TERRAIN_SIZE_M,
  sampleSurfaceHeight,
} from '../../engine/lunarTerrain';
import { formatHazardClassLabel } from '../../engine/hazardEngine';
import { LunarLander3D } from './LunarLander3D';
import { LunarRover3D } from './LunarRover3D';

export type CameraPresetId =
  | 'orbital'
  | 'oblique'
  | 'low-sun'
  | 'rover-chase'
  | 'lander-focus';

interface LunarTerrainCanvasProps {
  site: LunarSiteConfig;
  imageAnalysis?: ImageAnalysisResult | null;
  boulders: BoulderRecord[];
  cells: HazardCell[];
  visMode: TerrainVisMode;
  sunElevationDeg: number;
  sunAzimuthDeg: number;
  showGridOverlay: boolean;
  selectedBoulderId: string | null;
  selectedCellId: string | null;
  cameraPreset: CameraPresetId;
  cameraPresetTrigger: number;
  primaryRoute: RoverRouteResult | null;
  alternativeRoute: RoverRouteResult | null;
  roverProgress: number;
  roverPlaying: boolean;
  roverSpeed: number;
  onSelectBoulder: (boulder: BoulderRecord | null) => void;
  onSelectCell: (cell: HazardCell | null) => void;
  onCursorCoordsChange?: (coords: { x: number; z: number; elevation: number } | null) => void;
  onRoverProgressChange?: (p: number) => void;
  onRoverReachGoal?: () => void;
  cellPickMode?: 'inspect' | 'set-start' | 'set-goal';
  showRover?: boolean;
  optimalLanding?: OptimalLandingSolution | null;
  showOptimalZones?: boolean;
  showLander?: boolean;
  heightClassName?: string;
  interactive?: boolean;
}

function detectSoftwareWebGL(): boolean {
  if (typeof document === 'undefined') return false;
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) || '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return false;
  }
}

class CanvasErrorBoundary extends Component<
  { children: ReactNode; fallback: ReactNode },
  { hasError: boolean }
> {
  constructor(props: { children: ReactNode; fallback: ReactNode }) {
    super(props);
    this.state = { hasError: false };
  }
  static getDerivedStateFromError() {
    return { hasError: true };
  }
  render() {
    if (this.state.hasError) return this.props.fallback;
    return this.props.children;
  }
}

function createProceduralRegolithTexture(seed: number): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = '#5c6066';
  ctx.fillRect(0, 0, size, size);

  const imgData = ctx.getImageData(0, 0, size, size);
  const data = imgData.data;

  // Deterministic basaltic/anorthositic regolith grain
  let state = (seed * 7919) >>> 0;
  const rand = () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };

  for (let i = 0; i < data.length; i += 4) {
    const grain = (rand() - 0.5) * 34;
    const base = 98 + grain;
    data[i] = Math.max(40, Math.min(185, base));
    data[i + 1] = Math.max(40, Math.min(185, base + 1));
    data[i + 2] = Math.max(42, Math.min(190, base + 4));
    data[i + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);

  // Micro-pockmarks & faint ejecta streaks
  for (let c = 0; c < 140; c++) {
    const cx = rand() * size;
    const cy = rand() * size;
    const r = 2 + rand() * 9;
    const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
    grad.addColorStop(0, 'rgba(30, 34, 40, 0.45)');
    grad.addColorStop(0.7, 'rgba(130, 136, 144, 0.16)');
    grad.addColorStop(1, 'rgba(98, 102, 108, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 6);
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

function createOverlayTexture(
  cells: HazardCell[],
  visMode: TerrainVisMode
): THREE.CanvasTexture | null {
  if (
    visMode !== 'hazard-classification' &&
    visMode !== 'hidden-risk' &&
    visMode !== 'shadow-analysis'
  ) {
    return null;
  }

  const pxPerCell = 16;
  const size = GRID_DIM * pxPerCell; // 384x384
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, size, size);

  for (const cell of cells) {
    const x = cell.col * pxPerCell;
    const y = cell.row * pxPerCell;

    if (visMode === 'hazard-classification') {
      if (cell.hazardClass === 'NO_HAZARD_DETECTED') {
        ctx.fillStyle = 'rgba(16, 185, 129, 0.12)';
      } else if (cell.hazardClass === 'CAUTION') {
        ctx.fillStyle = 'rgba(245, 158, 11, 0.26)';
      } else if (cell.hazardClass === 'UNSAFE') {
        ctx.fillStyle = 'rgba(239, 68, 68, 0.38)';
      } else {
        ctx.fillStyle = 'rgba(51, 65, 85, 0.56)';
      }
      ctx.fillRect(x, y, pxPerCell, pxPerCell);

      if (cell.hazardClass === 'NO_DATA') {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + pxPerCell, y + pxPerCell);
        ctx.stroke();
      }
    } else if (visMode === 'hidden-risk') {
      if (!cell.hasData) {
        ctx.fillStyle = 'rgba(51, 65, 85, 0.56)';
      } else {
        const t = Math.min(1, cell.pHidden / 0.55);
        const r = Math.round(14 + t * 230);
        const g = Math.round(116 + (t < 0.5 ? t * 140 : (1 - t) * 180));
        const b = Math.round(144 * (1 - t));
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.14 + t * 0.36})`;
      }
      ctx.fillRect(x, y, pxPerCell, pxPerCell);
    } else if (visMode === 'shadow-analysis') {
      if (!cell.hasData) {
        ctx.fillStyle = 'rgba(6, 10, 18, 0.76)';
        ctx.fillRect(x, y, pxPerCell, pxPerCell);
      }
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.needsUpdate = true;
  return tex;
}

function createPurpleZonesTexture(
  optimalLanding: OptimalLandingSolution | null | undefined
): THREE.CanvasTexture | null {
  if (!optimalLanding || optimalLanding.optimalZones.length === 0) {
    return null;
  }

  const pxPerCell = 20;
  const size = GRID_DIM * pxPerCell; // 480x480
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, size, size);

  const primaryKey = `${optimalLanding.primary.landerCell[0]},${optimalLanding.primary.landerCell[1]}`;
  const zoneSet = new Set<string>();
  for (const pad of optimalLanding.optimalZones) {
    zoneSet.add(`${pad.landerCell[0]},${pad.landerCell[1]}`);
  }

  for (const pad of optimalLanding.optimalZones) {
    const [r, c] = pad.landerCell;
    const x = c * pxPerCell;
    const y = r * pxPerCell;
    const isPrimary = `${r},${c}` === primaryKey;

    // Smooth translucent royal-purple wash so regolith, boulders, craters & green/red shading stay legible underneath
    ctx.fillStyle = isPrimary
      ? 'rgba(192, 132, 252, 0.72)'
      : 'rgba(168, 85, 247, 0.30)';
    ctx.fillRect(x, y, pxPerCell, pxPerCell);

    // Faint internal cell hairline only
    if (!isPrimary) {
      ctx.strokeStyle = 'rgba(216, 180, 254, 0.16)';
      ctx.lineWidth = 0.7;
      ctx.strokeRect(x + 0.35, y + 0.35, pxPerCell - 0.7, pxPerCell - 0.7);
    }

    // Crisp luminous outer contour strictly along edges bordering non-purple (excluded) cells
    ctx.strokeStyle = 'rgba(221, 184, 255, 0.92)';
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    if (!zoneSet.has(`${r - 1},${c}`)) {
      ctx.moveTo(x, y + 0.9);
      ctx.lineTo(x + pxPerCell, y + 0.9);
    }
    if (!zoneSet.has(`${r + 1},${c}`)) {
      ctx.moveTo(x, y + pxPerCell - 0.9);
      ctx.lineTo(x + pxPerCell, y + pxPerCell - 0.9);
    }
    if (!zoneSet.has(`${r},${c - 1}`)) {
      ctx.moveTo(x + 0.9, y);
      ctx.lineTo(x + 0.9, y + pxPerCell);
    }
    if (!zoneSet.has(`${r},${c + 1}`)) {
      ctx.moveTo(x + pxPerCell - 0.9, y);
      ctx.lineTo(x + pxPerCell - 0.9, y + pxPerCell);
    }
    ctx.stroke();

    // Primary #1 pad highlight beacon
    if (isPrimary) {
      ctx.strokeStyle = '#faf5ff';
      ctx.lineWidth = 2.6;
      ctx.strokeRect(x + 1.5, y + 1.5, pxPerCell - 3, pxPerCell - 3);
      ctx.fillStyle = '#faf5ff';
      ctx.beginPath();
      ctx.arc(x + pxPerCell * 0.5, y + pxPerCell * 0.5, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.needsUpdate = true;
  return tex;
}

function BoulderTagSprite({
  id,
  hazardClass,
  yOffset,
}: {
  id: string;
  hazardClass: BoulderRecord['hazardClass'];
  yOffset: number;
}) {
  const texture = useMemo(() => {
    const label = formatHazardClassLabel(hazardClass);
    const statusColor =
      hazardClass === 'UNSAFE'
        ? '#fb7185'
        : hazardClass === 'CAUTION'
        ? '#fcd34d'
        : '#34d399';
    const canvas = document.createElement('canvas');
    canvas.width = 360;
    canvas.height = 56;
    const ctx = canvas.getContext('2d')!;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    ctx.fillStyle = 'rgba(8, 13, 22, 0.94)';
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
    ctx.lineWidth = 3;
    ctx.fillRect(4, 6, canvas.width - 8, canvas.height - 12);
    ctx.strokeRect(4, 6, canvas.width - 8, canvas.height - 12);

    ctx.font = '600 22px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#f1f5f9';
    const idText = `${id} · `;
    const fullWidth = ctx.measureText(idText + label).width;
    const startX = (canvas.width - fullWidth) * 0.5;
    ctx.fillText(idText, startX, canvas.height * 0.5 + 1);
    ctx.fillStyle = statusColor;
    ctx.fillText(label, startX + ctx.measureText(idText).width, canvas.height * 0.5 + 1);

    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
  }, [id, hazardClass]);

  useEffect(() => {
    return () => {
      texture.dispose();
    };
  }, [texture]);

  return (
    <sprite position={[0, yOffset, 0]} scale={[4.8, 0.75, 1]}>
      <spriteMaterial map={texture} transparent depthTest={false} />
    </sprite>
  );
}

function createBoulderGeometry(seed: number): THREE.BufferGeometry {
  const geo = new THREE.IcosahedronGeometry(0.5, 1);
  const pos = geo.attributes.position;
  let s = (seed * 9301 + 49297) >>> 0;
  const rand = () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };

  // Perturb vertices symmetrically by spatial hash so shared vertices stay watertight
  const vertexMap = new Map<string, number>();
  for (let i = 0; i < pos.count; i++) {
    const vx = pos.getX(i);
    const vy = pos.getY(i);
    const vz = pos.getZ(i);
    const key = `${vx.toFixed(3)},${vy.toFixed(3)},${vz.toFixed(3)}`;
    let factor = vertexMap.get(key);
    if (factor === undefined) {
      factor = 0.76 + rand() * 0.46;
      vertexMap.set(key, factor);
    }
    pos.setXYZ(i, vx * factor, vy * factor * 0.85, vz * factor);
  }
  geo.computeVertexNormals();
  return geo;
}

function SceneEnvironment() {
  const { gl, scene } = useThree();
  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl);
    const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = env;
    scene.environmentIntensity = 0.42;
    return () => {
      scene.environment = null;
      env.dispose();
      pmrem.dispose();
    };
  }, [gl, scene]);
  return null;
}

function CameraRig({
  preset,
  trigger,
  roverTarget,
  landerTarget,
  focusTarget,
  controlsRef,
}: {
  preset: CameraPresetId;
  trigger: number;
  roverTarget: THREE.Vector3 | null;
  landerTarget: THREE.Vector3 | null;
  focusTarget: THREE.Vector3 | null;
  controlsRef: React.RefObject<OrbitControlsImpl | null>;
}) {
  const { camera } = useThree();
  const isTransitioning = useRef(false);
  const targetPos = useRef(new THREE.Vector3(0, 48, 66));
  const targetLook = useRef(new THREE.Vector3(0, 0, 0));
  const prevFocusKey = useRef<string>('');

  useEffect(() => {
    if (!focusTarget) {
      prevFocusKey.current = '';
      return;
    }
    const key = `${focusTarget.x.toFixed(2)},${focusTarget.y.toFixed(2)},${focusTarget.z.toFixed(2)}`;
    if (key === prevFocusKey.current) return;
    prevFocusKey.current = key;
    targetPos.current.set(focusTarget.x + 8.5, focusTarget.y + 6.5, focusTarget.z + 10.5);
    targetLook.current.copy(focusTarget);
    isTransitioning.current = true;
  }, [focusTarget]);

  useEffect(() => {
    if (preset === 'orbital') {
      targetPos.current.set(0, 96, 26);
      targetLook.current.set(0, 0, 0);
    } else if (preset === 'oblique') {
      targetPos.current.set(44, 34, 54);
      targetLook.current.set(0, 0, 0);
    } else if (preset === 'low-sun') {
      targetPos.current.set(-56, 16, 38);
      targetLook.current.set(0, -1, 0);
    } else if (preset === 'rover-chase' && roverTarget) {
      targetPos.current.set(roverTarget.x - 16, roverTarget.y + 11, roverTarget.z + 18);
      targetLook.current.copy(roverTarget);
    } else if (preset === 'lander-focus' && landerTarget) {
      targetPos.current.set(landerTarget.x + 12, landerTarget.y + 9.5, landerTarget.z + 14);
      targetLook.current.copy(landerTarget);
    }
    isTransitioning.current = true;
  }, [preset, trigger, roverTarget, landerTarget]);

  useEffect(() => {
    const controls = controlsRef.current;
    if (!controls) return;
    const cancel = () => {
      isTransitioning.current = false;
    };
    controls.addEventListener('start', cancel);
    return () => controls.removeEventListener('start', cancel);
  }, [controlsRef]);

  useFrame((_, delta) => {
    if (!isTransitioning.current || !controlsRef.current) return;
    camera.position.x = THREE.MathUtils.damp(camera.position.x, targetPos.current.x, 5.5, delta);
    camera.position.y = THREE.MathUtils.damp(camera.position.y, targetPos.current.y, 5.5, delta);
    camera.position.z = THREE.MathUtils.damp(camera.position.z, targetPos.current.z, 5.5, delta);

    controlsRef.current.target.x = THREE.MathUtils.damp(
      controlsRef.current.target.x,
      targetLook.current.x,
      5.5,
      delta
    );
    controlsRef.current.target.y = THREE.MathUtils.damp(
      controlsRef.current.target.y,
      targetLook.current.y,
      5.5,
      delta
    );
    controlsRef.current.target.z = THREE.MathUtils.damp(
      controlsRef.current.target.z,
      targetLook.current.z,
      5.5,
      delta
    );
    controlsRef.current.update();

    if (camera.position.distanceTo(targetPos.current) < 0.25) {
      isTransitioning.current = false;
    }
  });

  return null;
}

function LunarTerrainScene({
  site,
  imageAnalysis = null,
  boulders,
  cells,
  visMode,
  sunElevationDeg,
  sunAzimuthDeg,
  showGridOverlay,
  selectedBoulderId,
  selectedCellId,
  cameraPreset,
  cameraPresetTrigger,
  primaryRoute,
  alternativeRoute,
  roverProgress,
  roverPlaying,
  roverSpeed,
  onSelectBoulder,
  onSelectCell,
  onCursorCoordsChange,
  onRoverProgressChange,
  onRoverReachGoal,
  showRover = false,
  optimalLanding = null,
  showOptimalZones = true,
  showLander = true,
  isSoftwareGl,
  interactive = true,
}: LunarTerrainCanvasProps & { isSoftwareGl: boolean }) {
  const { gl } = useThree();
  const maxAniso = useMemo(
    () => Math.min(8, gl.capabilities.getMaxAnisotropy()),
    [gl]
  );
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const [hoveredBoulderId, setHoveredBoulderId] = useState<string | null>(null);
  const [suppliedTex, setSuppliedTex] = useState<THREE.Texture | null>(null);
  const [dangerTex, setDangerTex] = useState<THREE.Texture | null>(null);

  useEffect(() => {
    if (!imageAnalysis?.imageUrl) {
      setSuppliedTex(null);
      return;
    }
    let active = true;
    const loader = new THREE.TextureLoader();
    let loadedTex: THREE.Texture | null = null;
    loader.load(
      imageAnalysis.imageUrl,
      (tex) => {
        if (!active) {
          tex.dispose();
          return;
        }
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = maxAniso;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
        tex.needsUpdate = true;
        loadedTex = tex;
        setSuppliedTex(tex);
      },
      undefined,
      () => {
        if (active) setSuppliedTex(null);
      }
    );
    return () => {
      active = false;
      loadedTex?.dispose();
    };
  }, [imageAnalysis?.imageUrl, maxAniso]);

  useEffect(() => {
    if (!imageAnalysis?.dangerMapDataUrl) {
      setDangerTex(null);
      return;
    }
    let active = true;
    const loader = new THREE.TextureLoader();
    let loadedTex: THREE.Texture | null = null;
    loader.load(
      imageAnalysis.dangerMapDataUrl,
      (tex) => {
        if (!active) {
          tex.dispose();
          return;
        }
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = maxAniso;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
        tex.needsUpdate = true;
        loadedTex = tex;
        setDangerTex(tex);
      },
      undefined,
      () => {
        if (active) setDangerTex(null);
      }
    );
    return () => {
      active = false;
      loadedTex?.dispose();
    };
  }, [imageAnalysis?.dangerMapDataUrl, maxAniso]);

  // Build terrain mesh geometry (120m x 120m, 128x128 subdivisions for silky relief + fast WebGL frame times)
  const terrainGeometry = useMemo(() => {
    const segs = 128;
    const geo = new THREE.PlaneGeometry(TERRAIN_SIZE_M, TERRAIN_SIZE_M, segs, segs);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i);
      const vz = pos.getZ(i);
      const vy = sampleSurfaceHeight(site.id, vx, vz, imageAnalysis);
      pos.setY(i, vy);
    }
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    return geo;
  }, [site.id, imageAnalysis]);

  useEffect(() => {
    return () => {
      terrainGeometry.dispose();
    };
  }, [terrainGeometry]);

  // Procedural regolith base texture
  const regolithTexture = useMemo(() => {
    return createProceduralRegolithTexture(site.id.length * 131 + site.craters.length * 17);
  }, [site.id, site.craters.length]);

  useEffect(() => {
    return () => {
      regolithTexture.dispose();
    };
  }, [regolithTexture]);

  // Dynamic scientific overlay canvas texture draped flush via polygonOffset (skipped when photorealistic dangerTex covers hazard-classification)
  const usePhotorealDangerMap = visMode === 'hazard-classification' && Boolean(dangerTex);
  const overlayTexture = useMemo(
    () => (usePhotorealDangerMap ? null : createOverlayTexture(cells, visMode)),
    [cells, visMode, usePhotorealDangerMap]
  );
  useEffect(() => {
    return () => {
      overlayTexture?.dispose();
    };
  }, [overlayTexture]);

  // Dedicated Purple Optimal Landing Zone Overlay draped across ALL qualifying safe landing cells
  const purpleZonesTexture = useMemo(
    () => (showOptimalZones ? createPurpleZonesTexture(optimalLanding) : null),
    [showOptimalZones, optimalLanding]
  );
  useEffect(() => {
    return () => {
      purpleZonesTexture?.dispose();
    };
  }, [purpleZonesTexture]);

  // Prebuild 4 distinct faceted boulder geometries
  const boulderGeometries = useMemo(
    () => [
      createBoulderGeometry(101),
      createBoulderGeometry(202),
      createBoulderGeometry(303),
      createBoulderGeometry(404),
    ],
    []
  );

  useEffect(() => {
    return () => {
      boulderGeometries.forEach((g) => g.dispose());
    };
  }, [boulderGeometries]);

  // Sun vector from elevation & azimuth
  const sunPosition = useMemo<[number, number, number]>(() => {
    const elevRad = (sunElevationDeg * Math.PI) / 180;
    const azRad = (sunAzimuthDeg * Math.PI) / 180;
    const dist = 110;
    const sx = Math.cos(elevRad) * Math.sin(azRad) * dist;
    const sy = Math.sin(elevRad) * dist;
    const sz = Math.cos(elevRad) * Math.cos(azRad) * dist;
    return [sx, sy, sz];
  }, [sunElevationDeg, sunAzimuthDeg]);

  // Opposite sun direction in XZ plane for shadow analysis wedges
  const shadowDirXZ = useMemo(() => {
    const azRad = (sunAzimuthDeg * Math.PI) / 180;
    return new THREE.Vector2(-Math.sin(azRad), -Math.cos(azRad)).normalize();
  }, [sunAzimuthDeg]);

  // Terrain-morphed 24x24 grid geometry hugging every crater, rim, and ridge
  const morphedGridGeo = useMemo(() => {
    if (!showGridOverlay) return null;
    const half = TERRAIN_SIZE_M / 2;
    const subSteps = 96;
    const vertices: number[] = [];

    for (let i = 0; i <= GRID_DIM; i++) {
      const coord = -half + i * CELL_SIZE_M;
      // Row line along X at Z = coord
      for (let s = 0; s < subSteps; s++) {
        const x0 = -half + (s / subSteps) * TERRAIN_SIZE_M;
        const x1 = -half + ((s + 1) / subSteps) * TERRAIN_SIZE_M;
        const y0 = sampleSurfaceHeight(site.id, x0, coord, imageAnalysis) + 0.06;
        const y1 = sampleSurfaceHeight(site.id, x1, coord, imageAnalysis) + 0.06;
        vertices.push(x0, y0, coord, x1, y1, coord);
      }
      // Col line along Z at X = coord
      for (let s = 0; s < subSteps; s++) {
        const z0 = -half + (s / subSteps) * TERRAIN_SIZE_M;
        const z1 = -half + ((s + 1) / subSteps) * TERRAIN_SIZE_M;
        const y0 = sampleSurfaceHeight(site.id, coord, z0, imageAnalysis) + 0.06;
        const y1 = sampleSurfaceHeight(site.id, coord, z1, imageAnalysis) + 0.06;
        vertices.push(coord, y0, z0, coord, y1, z1);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
    return geo;
  }, [showGridOverlay, site.id, imageAnalysis]);

  useEffect(() => {
    return () => {
      morphedGridGeo?.dispose();
    };
  }, [morphedGridGeo]);

  const selectedCellObj = useMemo(
    () => cells.find((c) => c.cellId === selectedCellId) ?? null,
    [cells, selectedCellId]
  );

  // Terrain-conformal outline for the selected 5m x 5m grid cell
  const morphedSelectedCellPoints = useMemo(() => {
    if (!selectedCellObj) return null;
    const halfCell = CELL_SIZE_M / 2;
    const cx = selectedCellObj.centerX;
    const cz = selectedCellObj.centerZ;
    const corners: [number, number][] = [
      [cx - halfCell, cz - halfCell],
      [cx + halfCell, cz - halfCell],
      [cx + halfCell, cz + halfCell],
      [cx - halfCell, cz + halfCell],
      [cx - halfCell, cz - halfCell],
    ];
    const pts: [number, number, number][] = [];
    const stepsPerEdge = 8;
    for (let e = 0; e < 4; e++) {
      const [xA, zA] = corners[e];
      const [xB, zB] = corners[e + 1];
      for (let s = 0; s < stepsPerEdge; s++) {
        const t = s / stepsPerEdge;
        const x = xA + (xB - xA) * t;
        const z = zA + (zB - zA) * t;
        const y = sampleSurfaceHeight(site.id, x, z, imageAnalysis) + 0.12;
        pts.push([x, y, z]);
      }
    }
    pts.push([
      corners[0][0],
      sampleSurfaceHeight(site.id, corners[0][0], corners[0][1], imageAnalysis) + 0.12,
      corners[0][1],
    ]);
    return pts;
  }, [selectedCellObj, site.id, imageAnalysis]);

  const buildTerrainRoutePoints = (route: RoverRouteResult | null, yLift: number) => {
    if (!route || !route.reachable || route.waypoints.length < 2) return null;
    const pts: [number, number, number][] = [];
    const sub = 4;
    for (let i = 0; i < route.waypoints.length - 1; i++) {
      const a = route.waypoints[i];
      const b = route.waypoints[i + 1];
      for (let s = 0; s < sub; s++) {
        const t = s / sub;
        const x = a.x + (b.x - a.x) * t;
        const z = a.z + (b.z - a.z) * t;
        const y = sampleSurfaceHeight(site.id, x, z, imageAnalysis) + yLift;
        pts.push([x, y, z]);
      }
    }
    const last = route.waypoints[route.waypoints.length - 1];
    pts.push([last.x, sampleSurfaceHeight(site.id, last.x, last.z, imageAnalysis) + yLift, last.z]);
    return pts;
  };

  const primaryLinePoints = useMemo(
    () => buildTerrainRoutePoints(primaryRoute, 0.24),
    [primaryRoute, site.id, imageAnalysis]
  );

  const altLinePoints = useMemo(
    () => buildTerrainRoutePoints(alternativeRoute, 0.18),
    [alternativeRoute, site.id, imageAnalysis]
  );

  const selectedBoulderObj = useMemo(
    () => boulders.find((b) => b.id === selectedBoulderId) ?? null,
    [boulders, selectedBoulderId]
  );

  const focusTargetVec = useMemo(() => {
    if (selectedBoulderObj) {
      const gy = sampleSurfaceHeight(site.id, selectedBoulderObj.x, selectedBoulderObj.z, imageAnalysis);
      return new THREE.Vector3(selectedBoulderObj.x, gy + 0.3, selectedBoulderObj.z);
    }
    return null;
  }, [selectedBoulderObj, site.id, imageAnalysis]);

  const selectionBoxGeo = useMemo(() => {
    const box = new THREE.BoxGeometry(1, 1, 1);
    const edges = new THREE.EdgesGeometry(box);
    box.dispose();
    return edges;
  }, []);

  useEffect(() => {
    return () => {
      selectionBoxGeo.dispose();
    };
  }, [selectionBoxGeo]);

  const roverTargetVec = useMemo(() => {
    if (!primaryRoute || primaryRoute.waypoints.length === 0) return null;
    const wp = primaryRoute.waypoints[0];
    return new THREE.Vector3(wp.x, wp.y + 0.5, wp.z);
  }, [primaryRoute]);

  const landerTargetVec = useMemo(() => {
    if (!optimalLanding) return null;
    const lp = optimalLanding.primary;
    const ly = sampleSurfaceHeight(site.id, lp.centerX, lp.centerZ, imageAnalysis);
    return new THREE.Vector3(lp.centerX, ly + 0.8, lp.centerZ);
  }, [optimalLanding, site.id, imageAnalysis]);

  const handleTerrainClick = (e: ThreeEvent<MouseEvent>) => {
    if (!interactive) return;
    e.stopPropagation();
    const px = e.point.x;
    const pz = e.point.z;
    const col = Math.max(0, Math.min(GRID_DIM - 1, Math.floor((px + TERRAIN_SIZE_M / 2) / CELL_SIZE_M)));
    const row = Math.max(0, Math.min(GRID_DIM - 1, Math.floor((pz + TERRAIN_SIZE_M / 2) / CELL_SIZE_M)));
    const clickedCell = cells.find((c) => c.row === row && c.col === col) ?? null;
    onSelectCell(clickedCell);
  };

  const handleTerrainMove = (e: ThreeEvent<PointerEvent>) => {
    if (!onCursorCoordsChange) return;
    onCursorCoordsChange({
      x: Number(e.point.x.toFixed(1)),
      z: Number(e.point.z.toFixed(1)),
      elevation: Number(e.point.y.toFixed(2)),
    });
  };

  return (
    <>
      <color attach="background" args={['#04060a']} />
      <SceneEnvironment />

      {/* Vacuum sky starfield — no atmospheric haze on the Moon */}
      <Stars radius={240} depth={60} count={1400} factor={2.5} saturation={0} fade={false} />

      {/* Crisp lunar directional sunlight + subtle earthshine fill */}
      <hemisphereLight args={['#a5b4fc', '#1e2229', 0.24]} />
      <directionalLight
        position={sunPosition}
        intensity={2.45}
        color="#fff9ed"
        castShadow={!isSoftwareGl}
        shadow-mapSize-width={2048}
        shadow-mapSize-height={2048}
        shadow-camera-near={10}
        shadow-camera-far={240}
        shadow-camera-left={-68}
        shadow-camera-right={68}
        shadow-camera-top={68}
        shadow-camera-bottom={-68}
        shadow-bias={-0.0004}
        shadow-normalBias={0.03}
      />

      {/* Base Lunar Regolith Surface with native-resolution bump relief */}
      <mesh
        geometry={terrainGeometry}
        receiveShadow={!isSoftwareGl}
        onClick={handleTerrainClick}
        onPointerMove={handleTerrainMove}
        onPointerOut={() => onCursorCoordsChange?.(null)}
      >
        <meshStandardMaterial
          map={usePhotorealDangerMap && dangerTex ? dangerTex : suppliedTex ?? regolithTexture}
          bumpMap={suppliedTex ?? regolithTexture}
          bumpScale={imageAnalysis ? 1.45 : 0.72}
          roughness={0.94}
          metalness={0.02}
          color={usePhotorealDangerMap || suppliedTex ? '#e5e9f0' : '#b9bfc7'}
        />
      </mesh>

      {/* Draped Scientific Layer Overlay (Hazard / Hidden Risk / Shadow Occlusion) */}
      {overlayTexture && (
        <mesh geometry={terrainGeometry} position={[0, 0.03, 0]}>
          <meshBasicMaterial
            map={overlayTexture}
            transparent
            opacity={0.78}
            depthWrite={false}
            polygonOffset
            polygonOffsetFactor={-1}
            polygonOffsetUnits={-1}
          />
        </mesh>
      )}

      {/* Draped Purple Optimal Landing Zones Overlay (ALL cells clear of >=0.06 m craters/boulders with rover egress path) */}
      {purpleZonesTexture && (
        <mesh geometry={terrainGeometry} position={[0, 0.065, 0]} renderOrder={2}>
          <meshBasicMaterial
            map={purpleZonesTexture}
            transparent
            opacity={0.94}
            depthWrite={false}
            polygonOffset
            polygonOffsetFactor={-2}
            polygonOffsetUnits={-2}
          />
        </mesh>
      )}

      {/* Terrain-Morphed Crater Rim Contours */}
      {(visMode === 'boulder-detection' || visMode === 'hazard-classification') &&
        imageAnalysis?.craters.map((cr) => {
          const craterColor =
            cr.hazardClass === 'UNSAFE'
              ? '#ef4444'
              : cr.hazardClass === 'CAUTION'
              ? '#f59e0b'
              : '#10b981';
          const r = Math.max(0.9, cr.diameterM * 0.55);
          const segs = 28;
          const pts: [number, number, number][] = [];
          for (let s = 0; s <= segs; s++) {
            const ang = (s / segs) * Math.PI * 2;
            const px = cr.worldX + Math.cos(ang) * r;
            const pz = cr.worldZ + Math.sin(ang) * r;
            const py = sampleSurfaceHeight(site.id, px, pz, imageAnalysis) + 0.1;
            pts.push([px, py, pz]);
          }
          return (
            <Line
              key={cr.id}
              points={pts}
              color={craterColor}
              lineWidth={1.6}
              transparent
              opacity={0.78}
            />
          );
        })}

      {/* Terrain-Morphed 24x24 Reference Grid */}
      {morphedGridGeo && (
        <lineSegments geometry={morphedGridGeo}>
          <lineBasicMaterial color="#38bdf8" transparent opacity={0.28} />
        </lineSegments>
      )}

      {/* Terrain-Morphed Selected Cell Highlight Frame */}
      {morphedSelectedCellPoints && (
        <Line points={morphedSelectedCellPoints} color="#22d3ee" lineWidth={2.4} />
      )}

      {/* Irregularly Faceted Lunar Boulders */}
      {boulders.map((b, idx) => {
        const isSelected = b.id === selectedBoulderId;
        const isHovered = b.id === hoveredBoulderId;
        const geo = boulderGeometries[b.seed % boulderGeometries.length];
        const showDetectionOutline =
          visMode === 'boulder-detection' ||
          visMode === 'hazard-classification' ||
          isSelected ||
          isHovered;

        let ringColor = '#22d3ee';
        if (b.hazardClass === 'UNSAFE') ringColor = '#ef4444';
        else if (b.hazardClass === 'CAUTION') ringColor = '#f59e0b';
        else ringColor = '#10b981';

        const shadowAngle = Math.atan2(shadowDirXZ.x, shadowDirXZ.y);
        const computedShadowLen = b.heightM / Math.tan((Math.max(4, sunElevationDeg) * Math.PI) / 180);
        const groundY = sampleSurfaceHeight(site.id, b.x, b.z, imageAnalysis);

        return (
          <group
            key={b.id}
            position={[b.x, groundY + b.heightM * 0.28, b.z]}
            onClick={(e) => {
              if (!interactive) return;
              e.stopPropagation();
              onSelectBoulder(b);
            }}
            onPointerOver={(e) => {
              if (!interactive) return;
              e.stopPropagation();
              setHoveredBoulderId(b.id);
              document.body.style.cursor = 'pointer';
            }}
            onPointerOut={() => {
              setHoveredBoulderId((prev) => (prev === b.id ? null : prev));
              document.body.style.cursor = 'auto';
            }}
          >
            <mesh
              geometry={geo}
              scale={[b.diameterM, b.heightM * 1.15, b.diameterM * 0.92]}
              rotation={[0.12 * (idx % 3), b.rotationY, 0.08 * (idx % 2)]}
              castShadow={!isSoftwareGl}
              receiveShadow={!isSoftwareGl}
            >
              <meshStandardMaterial
                color={idx % 3 === 0 ? '#787e87' : idx % 3 === 1 ? '#5f656e' : '#8c929c'}
                roughness={0.86}
                metalness={0.08}
                emissive={isSelected ? '#0891b2' : isHovered ? '#164e63' : '#000000'}
                emissiveIntensity={isSelected ? 0.45 : isHovered ? 0.25 : 0}
              />
            </mesh>

            {/* Selectable Detection Outline Ring */}
            {showDetectionOutline && (
              <mesh
                position={[0, -b.heightM * 0.24 + 0.14, 0]}
                rotation={[-Math.PI / 2, 0, 0]}
              >
                <ringGeometry
                  args={[
                    Math.max(0.55, b.diameterM * 0.62),
                    Math.max(0.7, b.diameterM * 0.62 + (isSelected ? 0.36 : 0.14)),
                    32,
                  ]}
                />
                <meshBasicMaterial
                  color={isSelected ? '#22d3ee' : ringColor}
                  side={THREE.DoubleSide}
                  transparent
                  opacity={isSelected ? 0.95 : b.isDetectedInSource ? 0.82 : 0.3}
                />
              </mesh>
            )}

            {/* 3D Wireframe Inspection Box + Floating ID/Status Tag (matches reference video) */}
            {isSelected && (
              <>
                <lineSegments
                  geometry={selectionBoxGeo}
                  position={[0, Math.max(0.6, b.heightM * 0.7), 0]}
                  scale={[
                    Math.max(3.6, b.diameterM * 2.2),
                    Math.max(1.8, b.heightM * 2.4),
                    Math.max(3.6, b.diameterM * 2.2),
                  ]}
                >
                  <lineBasicMaterial color="#38bdf8" transparent opacity={0.9} />
                </lineSegments>
                <BoulderTagSprite
                  id={b.id}
                  hazardClass={b.hazardClass}
                  yOffset={Math.max(2.1, b.heightM * 2.2 + 0.8)}
                />
              </>
            )}

            {/* Shadow Analysis Projection Vector */}
            {visMode === 'shadow-analysis' && b.isDetectedInSource && (
              <group rotation={[0, shadowAngle, 0]} position={[0, -b.heightM * 0.2 + 0.12, 0]}>
                <mesh position={[0, 0, computedShadowLen * 0.5]} rotation={[-Math.PI / 2, 0, 0]}>
                  <planeGeometry args={[b.diameterM * 0.72, computedShadowLen]} />
                  <meshBasicMaterial
                    color="#0284c7"
                    transparent
                    opacity={0.42}
                    side={THREE.DoubleSide}
                    depthWrite={false}
                  />
                </mesh>
              </group>
            )}
          </group>
        );
      })}

      {/* Rover Route Ribbons + Start/Goal Beacons + 3D Rover */}
      {(visMode === 'rover-route' || visMode === 'hazard-classification') && (
        <>
          {altLinePoints && (
            <Line
              points={altLinePoints}
              color="#f59e0b"
              lineWidth={2}
              dashed
              dashSize={1.2}
              gapSize={0.8}
            />
          )}
          {primaryLinePoints && (
            <Line points={primaryLinePoints} color="#22d3ee" lineWidth={3.5} />
          )}
        </>
      )}

      {(showRover || visMode === 'rover-route') && primaryRoute && primaryRoute.reachable && (
        <>
          {/* Start Beacon */}
          <mesh
            position={[
              primaryRoute.waypoints[0].x,
              primaryRoute.waypoints[0].y + 0.6,
              primaryRoute.waypoints[0].z,
            ]}
          >
            <cylinderGeometry args={[0.15, 0.15, 1.2, 12]} />
            <meshBasicMaterial color="#10b981" />
          </mesh>
          {/* Destination Beacon */}
          <mesh
            position={[
              primaryRoute.waypoints[primaryRoute.waypoints.length - 1].x,
              primaryRoute.waypoints[primaryRoute.waypoints.length - 1].y + 0.85,
              primaryRoute.waypoints[primaryRoute.waypoints.length - 1].z,
            ]}
          >
            <octahedronGeometry args={[0.65, 0]} />
            <meshBasicMaterial color="#22d3ee" wireframe />
          </mesh>
          <LunarRover3D
            siteId={site.id}
            imageAnalysis={imageAnalysis}
            waypoints={primaryRoute.waypoints}
            progress={roverProgress}
            isPlaying={roverPlaying}
            speedMultiplier={roverSpeed}
            onProgressChange={onRoverProgressChange}
            onReachGoal={onRoverReachGoal}
            scale={1.35}
          />
        </>
      )}

      {showLander && optimalLanding && (
        <>
          <LunarLander3D
            siteId={site.id}
            imageAnalysis={imageAnalysis}
            lander={optimalLanding.primary}
            alternatives={optimalLanding.alternatives}
            showLabel={true}
          />
          {primaryRoute &&
            primaryRoute.reachable &&
            primaryRoute.waypoints.length > 0 &&
            primaryRoute.waypoints[0].row === optimalLanding.primary.egressCell[0] &&
            primaryRoute.waypoints[0].col === optimalLanding.primary.egressCell[1] && (
              <Line
                points={[
                  [
                    optimalLanding.primary.centerX +
                      Math.sin(optimalLanding.primary.yawRad) * 2.4,
                    sampleSurfaceHeight(
                      site.id,
                      optimalLanding.primary.centerX +
                        Math.sin(optimalLanding.primary.yawRad) * 2.4,
                      optimalLanding.primary.centerZ +
                        Math.cos(optimalLanding.primary.yawRad) * 2.4,
                      imageAnalysis
                    ) + 0.16,
                    optimalLanding.primary.centerZ +
                      Math.cos(optimalLanding.primary.yawRad) * 2.4,
                  ],
                  [
                    primaryRoute.waypoints[0].x,
                    primaryRoute.waypoints[0].y + 0.24,
                    primaryRoute.waypoints[0].z,
                  ],
                ]}
                color="#10b981"
                lineWidth={3}
              />
            )}
        </>
      )}

      <OrbitControls
        ref={controlsRef}
        enabled={interactive}
        enableDamping={!isSoftwareGl}
        dampingFactor={0.07}
        enablePan
        panSpeed={0.95}
        zoomSpeed={1.15}
        rotateSpeed={0.85}
        maxPolarAngle={Math.PI / 2 - 0.04}
        minDistance={3.5}
        maxDistance={140}
      />

      <CameraRig
        preset={cameraPreset}
        trigger={cameraPresetTrigger}
        roverTarget={roverTargetVec}
        landerTarget={landerTargetVec}
        focusTarget={focusTargetVec}
        controlsRef={controlsRef}
      />
    </>
  );
}

export function LunarTerrainCanvas(props: LunarTerrainCanvasProps) {
  const isSoftwareGl = useMemo(() => detectSoftwareWebGL(), []);

  const fallbackUi = (
    <div className="w-full h-full flex flex-col items-center justify-center bg-[#070A10] border border-slate-800 text-center p-6">
      <p className="font-display text-base font-semibold text-slate-200">
        3D WebGL Terrain Viewport Unavailable
      </p>
      <p className="text-xs text-slate-400 mt-1 max-w-md">
        Hardware or software WebGL context could not be initialized. Use the 2D Danger Map in Mission
        Control.
      </p>
    </div>
  );

  return (
    <div
      data-testid="lunar-terrain-canvas"
      className={props.heightClassName ?? 'w-full h-full relative bg-[#04060a]'}
    >
      <CanvasErrorBoundary fallback={fallbackUi}>
        <Canvas
          shadows={!isSoftwareGl}
          dpr={isSoftwareGl ? 1 : [1, 2]}
          camera={{ position: [44, 34, 54], fov: 44, near: 0.5, far: 500 }}
          gl={{
            antialias: !isSoftwareGl,
            powerPreference: 'high-performance',
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.08,
          }}
        >
          <LunarTerrainScene {...props} isSoftwareGl={isSoftwareGl} />
        </Canvas>
      </CanvasErrorBoundary>
    </div>
  );
}
