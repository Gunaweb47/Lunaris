import { ArrowRight, Check, Compass, Download, Layers, Loader2, Route, ShieldCheck } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { ModuleId } from '../../types/lunar';

interface HomeScreenProps {
  onNavigate: (module: ModuleId) => void;
  optimalZoneCount: number;
  boulderCount: number;
  craterCount: number;
  onDownloadHtml?: () => void;
  downloadState?: 'idle' | 'loading' | 'done' | 'error';
  downloadError?: string | null;
  onDismissDownloadError?: () => void;
}

const _vec3A = new THREE.Vector3();
const _vec3B = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _mat4 = new THREE.Matrix4();
const _up = new THREE.Vector3(0, 1, 0);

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

function createSeededRand(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function createLunarTextures(maxAniso: number): {
  albedo: THREE.CanvasTexture;
  bump: THREE.CanvasTexture;
} {
  const width = 1024;
  const height = 512;

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = width;
  albedoCanvas.height = height;
  const aCtx = albedoCanvas.getContext('2d')!;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = width;
  bumpCanvas.height = height;
  const bCtx = bumpCanvas.getContext('2d')!;

  const rand = createSeededRand(7331);

  // Base highland anorthositic tone
  aCtx.fillStyle = '#9aa0aa';
  aCtx.fillRect(0, 0, width, height);
  bCtx.fillStyle = '#808080';
  bCtx.fillRect(0, 0, width, height);

  // Broad dark basaltic maria basins
  const mariaSpots = [
    [0.24, 0.36, 0.16],
    [0.37, 0.42, 0.13],
    [0.52, 0.32, 0.18],
    [0.68, 0.44, 0.14],
    [0.14, 0.56, 0.11],
    [0.82, 0.35, 0.15],
  ];
  for (const [mx, my, mr] of mariaSpots) {
    const cx = mx * width;
    const cy = my * height;
    const rad = mr * width;
    const grad = aCtx.createRadialGradient(cx, cy, rad * 0.12, cx, cy, rad);
    grad.addColorStop(0, 'rgba(54, 58, 66, 0.85)');
    grad.addColorStop(0.58, 'rgba(72, 76, 86, 0.48)');
    grad.addColorStop(1, 'rgba(154, 160, 170, 0)');
    aCtx.fillStyle = grad;
    aCtx.beginPath();
    aCtx.arc(cx, cy, rad, 0, Math.PI * 2);
    aCtx.fill();

    const bGrad = bCtx.createRadialGradient(cx, cy, rad * 0.1, cx, cy, rad);
    bGrad.addColorStop(0, 'rgba(62, 62, 62, 0.65)');
    bGrad.addColorStop(1, 'rgba(128, 128, 128, 0)');
    bCtx.fillStyle = bGrad;
    bCtx.beginPath();
    bCtx.arc(cx, cy, rad, 0, Math.PI * 2);
    bCtx.fill();
  }

  // Fine regolith grain
  const imgA = aCtx.getImageData(0, 0, width, height);
  const imgB = bCtx.getImageData(0, 0, width, height);
  for (let i = 0; i < imgA.data.length; i += 4) {
    const n = (rand() - 0.5) * 30;
    imgA.data[i] = Math.max(20, Math.min(240, imgA.data[i] + n));
    imgA.data[i + 1] = Math.max(20, Math.min(240, imgA.data[i + 1] + n));
    imgA.data[i + 2] = Math.max(24, Math.min(245, imgA.data[i + 2] + n + 2));

    const bn = (rand() - 0.5) * 36;
    const bv = Math.max(10, Math.min(245, imgB.data[i] + bn));
    imgB.data[i] = bv;
    imgB.data[i + 1] = bv;
    imgB.data[i + 2] = bv;
  }
  aCtx.putImageData(imgA, 0, 0);
  bCtx.putImageData(imgB, 0, 0);

  // Impact craters & bright ejecta rays
  for (let c = 0; c < 220; c++) {
    const cx = rand() * width;
    const cy = 24 + rand() * (height - 48);
    const isMajor = c < 18;
    const rad = isMajor ? 14 + rand() * 34 : 3 + rand() * 14;

    if (isMajor && c < 6) {
      aCtx.save();
      aCtx.translate(cx, cy);
      for (let ray = 0; ray < 10; ray++) {
        const ang = rand() * Math.PI * 2;
        const len = rad * (1.8 + rand() * 2.4);
        const rGrad = aCtx.createLinearGradient(0, 0, Math.cos(ang) * len, Math.sin(ang) * len);
        rGrad.addColorStop(0, 'rgba(218, 224, 235, 0.22)');
        rGrad.addColorStop(1, 'rgba(218, 224, 235, 0)');
        aCtx.strokeStyle = rGrad;
        aCtx.lineWidth = 1.5 + rand() * 3.5;
        aCtx.beginPath();
        aCtx.moveTo(0, 0);
        aCtx.lineTo(Math.cos(ang) * len, Math.sin(ang) * len);
        aCtx.stroke();
      }
      aCtx.restore();
    }

    const aGrad = aCtx.createRadialGradient(cx, cy, rad * 0.1, cx, cy, rad * 1.15);
    aGrad.addColorStop(0, 'rgba(42, 46, 54, 0.56)');
    aGrad.addColorStop(0.7, 'rgba(78, 84, 94, 0.24)');
    aGrad.addColorStop(0.86, 'rgba(195, 202, 214, 0.24)');
    aGrad.addColorStop(1, 'rgba(154, 160, 170, 0)');
    aCtx.fillStyle = aGrad;
    aCtx.beginPath();
    aCtx.arc(cx, cy, rad * 1.15, 0, Math.PI * 2);
    aCtx.fill();

    const bGrad = bCtx.createRadialGradient(cx, cy, rad * 0.05, cx, cy, rad * 1.25);
    bGrad.addColorStop(0, 'rgba(24, 24, 24, 0.85)');
    bGrad.addColorStop(0.68, 'rgba(72, 72, 72, 0.55)');
    bGrad.addColorStop(0.85, 'rgba(225, 225, 225, 0.72)');
    bGrad.addColorStop(1, 'rgba(128, 128, 128, 0)');
    bCtx.fillStyle = bGrad;
    bCtx.beginPath();
    bCtx.arc(cx, cy, rad * 1.25, 0, Math.PI * 2);
    bCtx.fill();
  }

  const albedo = new THREE.CanvasTexture(albedoCanvas);
  albedo.colorSpace = THREE.SRGBColorSpace;
  albedo.anisotropy = maxAniso;
  albedo.needsUpdate = true;

  const bump = new THREE.CanvasTexture(bumpCanvas);
  bump.anisotropy = maxAniso;
  bump.needsUpdate = true;

  return { albedo, bump };
}

function createEarthTexture(maxAniso: number): THREE.CanvasTexture {
  const w = 512;
  const h = 256;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  const rand = createSeededRand(90210);

  const oceanGrad = ctx.createLinearGradient(0, 0, 0, h);
  oceanGrad.addColorStop(0, '#c8d7eb');
  oceanGrad.addColorStop(0.14, '#1a4c8a');
  oceanGrad.addColorStop(0.5, '#0e3468');
  oceanGrad.addColorStop(0.86, '#184785');
  oceanGrad.addColorStop(1, '#d5e2f2');
  ctx.fillStyle = oceanGrad;
  ctx.fillRect(0, 0, w, h);

  // Subtle continental landmasses
  for (let i = 0; i < 24; i++) {
    const cx = rand() * w;
    const cy = 36 + rand() * (h - 72);
    const rx = 18 + rand() * 44;
    const ry = 10 + rand() * 24;
    ctx.fillStyle = rand() > 0.4 ? 'rgba(62, 112, 82, 0.55)' : 'rgba(130, 126, 98, 0.42)';
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, rand() * Math.PI, 0, Math.PI * 2);
    ctx.fill();
  }

  // Swirling cloud bands
  for (let i = 0; i < 90; i++) {
    const cx = rand() * w;
    const cy = rand() * h;
    const rx = 20 + rand() * 68;
    const ry = 3 + rand() * 9;
    ctx.fillStyle = `rgba(235, 244, 255, ${0.14 + rand() * 0.28})`;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, (rand() - 0.5) * 0.35, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAniso;
  tex.needsUpdate = true;
  return tex;
}

function buildHeroLander(): { group: THREE.Group; plume: THREE.Mesh; scanCone: THREE.Mesh } {
  const group = new THREE.Group();

  const kaptonGold = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e09e2f'),
    metalness: 0.9,
    roughness: 0.22,
    clearcoat: 0.45,
    clearcoatRoughness: 0.2,
  });
  const titanium = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#cbd5e1'),
    metalness: 0.82,
    roughness: 0.28,
  });
  const darkCarbon = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#182130'),
    metalness: 0.4,
    roughness: 0.62,
  });
  const solarMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#132f5e'),
    metalness: 0.5,
    roughness: 0.14,
    clearcoat: 0.9,
  });
  const purpleGlow = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#c084fc'),
    emissive: new THREE.Color('#9333ea'),
    emissiveIntensity: 1.5,
    metalness: 0.2,
    roughness: 0.2,
  });

  // 1. Octagonal Descent Stage
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.54, 0.6, 0.42, 8), kaptonGold);
  body.position.y = 0.52;
  body.rotation.y = Math.PI / 8;
  group.add(body);

  // 2. Upper Avionics Deck
  const upper = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.5, 0.18, 8), titanium);
  upper.position.y = 0.82;
  upper.rotation.y = Math.PI / 8;
  group.add(upper);

  // 3. Engine Bell Nozzle
  const nozzle = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.25, 0.26, 16), darkCarbon);
  nozzle.position.y = 0.22;
  group.add(nozzle);

  // 4. Ionized violet-amber descent thruster plume
  const plumeMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color('#a855f7'),
    transparent: true,
    opacity: 0.46,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const plume = new THREE.Mesh(new THREE.ConeGeometry(0.28, 1.45, 20, 1, true), plumeMat);
  plume.rotation.x = Math.PI;
  plume.position.y = -0.58;
  group.add(plume);

  // 5. Four Splayed Landing Legs & Footpads
  const legAngles = [Math.PI * 0.25, Math.PI * 0.75, Math.PI * 1.25, Math.PI * 1.75];
  for (const ang of legAngles) {
    const fx = Math.sin(ang) * 0.92;
    const fz = Math.cos(ang) * 0.92;

    const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.038, 0.62, 8), kaptonGold);
    strut.position.set(fx * 0.78, 0.26, fz * 0.78);
    strut.rotation.set(Math.cos(ang) * 0.4, 0, -Math.sin(ang) * 0.4);
    group.add(strut);

    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.055, 0.62), titanium);
    arm.position.set(fx * 0.62, 0.34, fz * 0.62);
    arm.rotation.y = ang;
    group.add(arm);

    const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.18, 0.04, 14), titanium);
    pad.position.set(fx, 0.02, fz);
    group.add(pad);
  }

  // 6. Dual Solar Wings
  for (const side of [-0.82, 0.82]) {
    const wing = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.03, 0.58), solarMat);
    wing.position.set(side, 0.72, -0.05);
    wing.rotation.set(0.28, 0, side < 0 ? 0.22 : -0.22);
    group.add(wing);
  }

  // 7. High-Gain Dish & Violet Beacon
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.028, 0.28, 8), titanium);
  mast.position.set(-0.16, 1.0, -0.14);
  group.add(mast);

  const dish = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.035, 0.08, 16, 1, true), titanium);
  dish.position.set(-0.16, 1.16, -0.14);
  dish.rotation.x = 0.5;
  group.add(dish);

  const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.042, 12, 12), purpleGlow);
  beacon.position.set(0.18, 0.96, 0.16);
  group.add(beacon);

  // 8. Volumetric downward purple landing-zone scanner cone
  const scanMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color('#a855f7'),
    transparent: true,
    opacity: 0.11,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const scanCone = new THREE.Mesh(new THREE.ConeGeometry(1.15, 2.8, 28, 1, true), scanMat);
  scanCone.position.y = -1.25;
  group.add(scanCone);

  return { group, plume, scanCone };
}

export function HomeScreen({
  onNavigate,
  optimalZoneCount,
  boulderCount,
  craterCount,
  onDownloadHtml,
  downloadState = 'idle',
  downloadError = null,
  onDismissDownloadError,
}: HomeScreenProps) {
  const mountRef = useRef<HTMLDivElement>(null);
  const [webglUnavailable, setWebglUnavailable] = useState(false);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareWebGL();
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: !isSoftwareGl,
        powerPreference: 'high-performance',
        alpha: false,
      });
    } catch {
      setWebglUnavailable(true);
      return;
    }

    const width = Math.max(320, container.clientWidth);
    const height = Math.max(320, container.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const onContextLost = (e: Event) => {
      e.preventDefault();
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost, false);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#03050a');

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 220);
    camera.position.set(-1.6, 1.35, 11.4);

    // Studio environment map for crisp metallic Kapton gold reflections
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;
    scene.environmentIntensity = 0.55;
    pmrem.dispose();

    const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());

    // Lighting rig: sharp solar key light + cool earthshine fill + subtle violet rim
    const hemi = new THREE.HemisphereLight('#9fb4ff', '#12151e', 0.28);
    scene.add(hemi);

    const sunLight = new THREE.DirectionalLight('#fff6e5', 2.85);
    sunLight.position.set(-16, 7, 11);
    scene.add(sunLight);

    const rimLight = new THREE.DirectionalLight('#a855f7', 1.1);
    rimLight.position.set(12, -5, -8);
    scene.add(rimLight);

    // Moon Assembly positioned slightly right so typography breathes cleanly on the left
    const moonGroup = new THREE.Group();
    moonGroup.position.set(2.35, -0.25, -1.2);
    scene.add(moonGroup);

    const { albedo: moonAlbedo, bump: moonBump } = createLunarTextures(maxAniso);
    const moonGeo = new THREE.SphereGeometry(3.35, 64, 64);
    const moonMat = new THREE.MeshStandardMaterial({
      map: moonAlbedo,
      bumpMap: moonBump,
      bumpScale: 0.16,
      roughness: 0.94,
      metalness: 0.02,
      color: 0xffffff,
    });
    const moonMesh = new THREE.Mesh(moonGeo, moonMat);
    moonGroup.add(moonMesh);

    // Subtle polar grid wireframe envelope hugging the Moon
    const gridGeo = new THREE.SphereGeometry(3.43, 28, 18);
    const gridMat = new THREE.MeshBasicMaterial({
      color: '#6366f1',
      wireframe: true,
      transparent: true,
      opacity: 0.08,
      depthWrite: false,
    });
    const gridShell = new THREE.Mesh(gridGeo, gridMat);
    moonGroup.add(gridShell);

    // Purple Optimal Landing Zone Hologram Nodes pinned flush onto the lunar surface
    const beaconGroup = new THREE.Group();
    moonMesh.add(beaconGroup);
    const nodeRingGeo = new THREE.RingGeometry(0.11, 0.17, 24);
    const nodeRingMat = new THREE.MeshBasicMaterial({
      color: '#c084fc',
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const nodePulseGeo = new THREE.RingGeometry(0.18, 0.21, 24);
    const nodeCoreGeo = new THREE.CircleGeometry(0.055, 16);
    const nodeCoreMat = new THREE.MeshBasicMaterial({
      color: '#f3e8ff',
      transparent: true,
      opacity: 0.95,
      depthWrite: false,
    });
    const pillarGeo = new THREE.CylinderGeometry(0.012, 0.032, 0.55, 8);
    const pillarMat = new THREE.MeshBasicMaterial({
      color: '#a855f7',
      transparent: true,
      opacity: 0.5,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const nodePulses: { mesh: THREE.Mesh; phase: number }[] = [];
    const rand = createSeededRand(2026);
    const siteCoords: [number, number][] = [
      [-1.18, 0.3],
      [-0.95, 1.4],
      [-1.32, -0.8],
      [-0.62, 2.2],
      [-0.35, -1.6],
      [0.42, 0.9],
      [0.12, -0.5],
      [0.85, 2.5],
      [-0.25, 0.8],
      [0.58, -2.1],
      [-0.82, 3.1],
      [0.15, 1.9],
    ];
    for (let i = 0; i < siteCoords.length; i++) {
      const [lat, lon] = siteCoords[i];
      const r = 3.38;
      const x = r * Math.cos(lat) * Math.sin(lon);
      const y = r * Math.sin(lat);
      const z = r * Math.cos(lat) * Math.cos(lon);

      const node = new THREE.Group();
      node.position.set(x, y, z);
      _vec3A.set(x, y, z).normalize();
      _quat.setFromUnitVectors(_up, _vec3A);
      node.quaternion.copy(_quat);

      const ring = new THREE.Mesh(nodeRingGeo, nodeRingMat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.02;
      node.add(ring);

      const core = new THREE.Mesh(nodeCoreGeo, nodeCoreMat);
      core.rotation.x = -Math.PI / 2;
      core.position.y = 0.025;
      node.add(core);

      const pulseMat = new THREE.MeshBasicMaterial({
        color: '#a855f7',
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.7,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const pulse = new THREE.Mesh(nodePulseGeo, pulseMat);
      pulse.rotation.x = -Math.PI / 2;
      pulse.position.y = 0.03;
      node.add(pulse);
      nodePulses.push({ mesh: pulse, phase: rand() * Math.PI * 2 });

      const pillar = new THREE.Mesh(pillarGeo, pillarMat);
      pillar.position.y = 0.28;
      node.add(pillar);

      beaconGroup.add(node);
    }

    // Counter-rotating Orbital Telemetry Rings (purple & cyan)
    const ring1 = new THREE.Mesh(
      new THREE.TorusGeometry(4.45, 0.014, 12, 128),
      new THREE.MeshBasicMaterial({
        color: '#a855f7',
        transparent: true,
        opacity: 0.58,
      })
    );
    ring1.rotation.set(1.18, 0.25, 0.2);
    moonGroup.add(ring1);

    const ring2 = new THREE.Mesh(
      new THREE.TorusGeometry(5.05, 0.011, 10, 128),
      new THREE.MeshBasicMaterial({
        color: '#22d3ee',
        transparent: true,
        opacity: 0.36,
      })
    );
    ring2.rotation.set(1.62, -0.45, 0.12);
    moonGroup.add(ring2);

    const ring3 = new THREE.Mesh(
      new THREE.TorusGeometry(3.98, 0.01, 10, 96, Math.PI * 1.15),
      new THREE.MeshBasicMaterial({
        color: '#e879f9',
        transparent: true,
        opacity: 0.65,
      })
    );
    ring3.rotation.set(0.85, 0.55, -0.4);
    moonGroup.add(ring3);

    // Hero Orbiting Composite 3D Lander
    const { group: lander, plume, scanCone } = buildHeroLander();
    lander.scale.setScalar(0.95);
    moonGroup.add(lander);

    // Distant Earthrise with atmospheric glow framed cleanly in open sky
    const earthGroup = new THREE.Group();
    earthGroup.position.set(11.6, 4.7, -15.5);
    scene.add(earthGroup);

    const earthTex = createEarthTexture(maxAniso);
    const earthMesh = new THREE.Mesh(
      new THREE.SphereGeometry(1.72, 48, 48),
      new THREE.MeshStandardMaterial({
        map: earthTex,
        roughness: 0.72,
        metalness: 0.05,
        color: 0xffffff,
      })
    );
    earthGroup.add(earthMesh);

    const atmoMat = new THREE.ShaderMaterial({
      uniforms: {},
      vertexShader: `
        varying vec3 vNormal;
        varying vec3 vViewDir;
        void main() {
          vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
          vNormal = normalize(normalMatrix * normal);
          vViewDir = normalize(-mvPos.xyz);
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: `
        varying vec3 vNormal;
        varying vec3 vViewDir;
        void main() {
          float rim = pow(1.0 - max(0.0, dot(vNormal, vViewDir)), 3.2);
          vec3 col = mix(vec3(0.22, 0.55, 1.0), vec3(0.68, 0.42, 1.0), 0.25);
          gl_FragColor = vec4(col, rim * 0.85);
        }
      `,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.FrontSide,
    });
    const atmoMesh = new THREE.Mesh(new THREE.SphereGeometry(1.88, 36, 36), atmoMat);
    earthGroup.add(atmoMesh);

    // Deep-Space Starfield
    const starCount = 1600;
    const starPos = new Float32Array(starCount * 3);
    const starColors = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      const dist = 28 + rand() * 90;
      const theta = rand() * Math.PI * 2;
      const phi = Math.acos(2 * rand() - 1);
      starPos[i * 3] = dist * Math.sin(phi) * Math.cos(theta);
      starPos[i * 3 + 1] = dist * Math.cos(phi);
      starPos[i * 3 + 2] = dist * Math.sin(phi) * Math.sin(theta);

      const tint = rand();
      if (tint > 0.85) {
        starColors[i * 3] = 0.82;
        starColors[i * 3 + 1] = 0.72;
        starColors[i * 3 + 2] = 1.0;
      } else if (tint > 0.7) {
        starColors[i * 3] = 0.72;
        starColors[i * 3 + 1] = 0.9;
        starColors[i * 3 + 2] = 1.0;
      } else {
        const b = 0.65 + rand() * 0.35;
        starColors[i * 3] = b;
        starColors[i * 3 + 1] = b;
        starColors[i * 3 + 2] = b;
      }
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    starGeo.setAttribute('color', new THREE.BufferAttribute(starColors, 3));
    const starMat = new THREE.PointsMaterial({
      size: 0.14,
      vertexColors: true,
      transparent: true,
      opacity: 0.9,
      sizeAttenuation: true,
    });
    const stars = new THREE.Points(starGeo, starMat);
    scene.add(stars);

    // Instanced orbital dust / micrometeorite stream
    const dustCount = 120;
    const dustGeo = new THREE.OctahedronGeometry(0.032, 0);
    const dustMat = new THREE.MeshBasicMaterial({
      color: '#c4b5fd',
      transparent: true,
      opacity: 0.65,
    });
    const dustMesh = new THREE.InstancedMesh(dustGeo, dustMat, dustCount);
    const dustSeeds: { angle: number; radius: number; speed: number; y: number; tilt: number }[] = [];
    for (let i = 0; i < dustCount; i++) {
      dustSeeds.push({
        angle: rand() * Math.PI * 2,
        radius: 3.9 + rand() * 2.8,
        speed: 0.16 + rand() * 0.34,
        y: (rand() - 0.5) * 3.4,
        tilt: (rand() - 0.5) * 0.55,
      });
    }
    moonGroup.add(dustMesh);

    // Pointer parallax targets
    const pointer = { x: 0, y: 0 };
    const onPointerMove = (e: PointerEvent) => {
      pointer.x = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1;
      pointer.y = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1;
    };
    window.addEventListener('pointermove', onPointerMove, { passive: true });

    const onResize = () => {
      const w = Math.max(320, container.clientWidth);
      const h = Math.max(320, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', onResize);

    // Pre-warm shaders on GPU
    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    let disposed = false;
    let frameId = 0;
    const startTime = performance.now();

    function afterDraw(cb: () => void) {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (!gl || typeof gl.fenceSync !== 'function') {
        frameId = window.setTimeout(cb, 80);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    }

    const animate = () => {
      if (disposed) return;
      const t = (performance.now() - startTime) * 0.001;

      // Rotate Moon & Earth gently
      moonMesh.rotation.y = t * 0.095;
      gridShell.rotation.y = -t * 0.03;
      earthMesh.rotation.y = t * 0.04;
      stars.rotation.y = t * 0.008;

      // Counter-rotating orbital scan rings
      ring1.rotation.z = 0.2 + t * 0.16;
      ring2.rotation.z = 0.12 - t * 0.12;
      ring3.rotation.y = 0.55 + t * 0.42;

      // Orbit the composite Chandrayaan-style lander smoothly around the foreground of the Moon
      const orbitA = t * 0.34 - 0.55;
      const lx = Math.cos(orbitA) * 4.55;
      const lz = Math.sin(orbitA) * 4.55;
      const ly = Math.sin(orbitA * 1.4 + 0.6) * 1.35 + 0.35;
      lander.position.set(lx, ly, lz);

      // Point lander base toward Moon center so scanner cone & plume track lunar terrain
      _vec3A.set(lx, ly, lz).normalize();
      _quat.setFromUnitVectors(_up, _vec3A);
      lander.quaternion.copy(_quat);
      lander.rotateY(t * 0.35);

      // Pulse thruster plume & scanner cone
      const plumeScale = 0.85 + Math.sin(t * 11) * 0.16;
      plume.scale.set(1, plumeScale, 1);
      (plume.material as THREE.MeshBasicMaterial).opacity = 0.38 + Math.sin(t * 9.5) * 0.14;
      (scanCone.material as THREE.MeshBasicMaterial).opacity = 0.09 + Math.sin(t * 3.8) * 0.05;

      // Animate purple surface landing zone pulses
      for (let i = 0; i < nodePulses.length; i++) {
        const p = nodePulses[i];
        const wave = (t * 0.85 + p.phase) % 1;
        const s = 1 + wave * 2.1;
        p.mesh.scale.set(s, s, 1);
        (p.mesh.material as THREE.MeshBasicMaterial).opacity = (1 - wave) * 0.78;
      }

      // Update instanced orbital dust particles
      for (let i = 0; i < dustCount; i++) {
        const d = dustSeeds[i];
        const ang = d.angle + t * d.speed;
        const px = Math.cos(ang) * d.radius;
        const pz = Math.sin(ang) * d.radius;
        const py = d.y + Math.sin(ang * 2) * d.tilt;
        _vec3B.set(px, py, pz);
        _mat4.makeTranslation(_vec3B.x, _vec3B.y, _vec3B.z);
        dustMesh.setMatrixAt(i, _mat4);
      }
      dustMesh.instanceMatrix.needsUpdate = true;

      // Smooth damped camera parallax
      const desiredX = -1.6 + pointer.x * 0.95 + Math.sin(t * 0.18) * 0.25;
      const desiredY = 1.35 - pointer.y * 0.55 + Math.cos(t * 0.22) * 0.18;
      camera.position.x += (desiredX - camera.position.x) * 0.05;
      camera.position.y += (desiredY - camera.position.y) * 0.05;
      camera.lookAt(1.35, -0.1, -0.9);

      renderer.render(scene, camera);

      if (isSoftwareGl) {
        afterDraw(animate);
      } else {
        frameId = requestAnimationFrame(animate);
      }
    };

    animate();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      window.removeEventListener('resize', onResize);
      window.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      moonGeo.dispose();
      moonMat.dispose();
      moonAlbedo.dispose();
      moonBump.dispose();
      gridGeo.dispose();
      gridMat.dispose();
      earthTex.dispose();
      atmoMat.dispose();
      starGeo.dispose();
      starMat.dispose();
      dustGeo.dispose();
      dustMat.dispose();
      envTex.dispose();
      renderer.dispose();
    };
  }, []);

  return (
    <div className="min-h-screen bg-[#F6F8FB] text-[#0B1526] flex flex-col">
      {/* Deep-Navy Animated 3D Hero Section */}
      <section
        className="relative w-full h-[88vh] min-h-[620px] max-h-[900px] overflow-hidden bg-[#060C18] text-slate-100"
        aria-label="LUNARIS animated 3D hero"
      >
        {/* Dedicated isolated WebGL canvas mount (animation preserved) */}
        <div
          ref={mountRef}
          data-testid="home-3d-canvas"
          className="absolute inset-0 w-full h-full"
        />

        {webglUnavailable && (
          <div className="absolute inset-0 bg-[radial-gradient(circle_at_72%_45%,rgba(124,58,237,0.22),transparent_48%),radial-gradient(circle_at_25%_30%,rgba(2,132,199,0.14),transparent_45%),#060C18]" />
        )}

        {/* Measured contrast scrim so typography reads clearly over the 3D scene */}
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              'linear-gradient(98deg, rgba(6,12,24,0.90) 0%, rgba(6,12,24,0.62) 38%, rgba(6,12,24,0.14) 70%, rgba(6,12,24,0.06) 100%)',
          }}
        />

        {/* Refined Minimal Top Navigation Bar */}
        <header className="relative z-10 h-16 px-6 sm:px-10 flex items-center justify-between gap-6 max-w-[1440px] mx-auto border-b border-white/10">
          <span className="font-display text-base font-bold tracking-[0.12em] text-white whitespace-nowrap shrink-0">
            LUNARIS
          </span>

          <nav className="flex items-center gap-6 text-xs font-medium text-slate-200">
            <a
              href="#capabilities"
              className="hover:text-white transition-colors whitespace-nowrap"
            >
              Capabilities
            </a>
          </nav>
        </header>

        {/* Hero Copy & Primary Actions */}
        <div className="relative z-10 max-w-[1440px] mx-auto h-[calc(100%-64px)] px-6 sm:px-10 flex items-center">
          <div className="max-w-xl space-y-6 animate-lunaris-enter">
            <div className="font-mono-tabular text-xs uppercase tracking-[0.16em] text-sky-300">
              Lunar Terrain Intelligence Platform
            </div>

            <h1
              className="font-display font-bold tracking-tight text-white leading-[1.02]"
              style={{ fontSize: 'clamp(3.2rem, 7.2vw, 5.8rem)' }}
            >
              LUNARIS
            </h1>

            <p className="text-base sm:text-xl text-slate-200/95 leading-relaxed max-w-lg font-medium">
              Clock every crater. Dodge every rock. Stick the lunar landing.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <button
                onClick={() => onNavigate('mission-control')}
                className="flex items-center gap-2.5 px-6 py-3 bg-[#0284C7] hover:bg-[#0369A1] text-white text-sm font-semibold rounded-md transition-colors cursor-pointer whitespace-nowrap shadow-sm"
              >
                <span>Launch Mission Control</span>
                <ArrowRight className="w-4 h-4" />
              </button>

              <button
                onClick={() => onNavigate('rover-simulator')}
                className="flex items-center gap-2 px-5 py-3 bg-[#0B1526]/85 hover:bg-[#132238] border border-slate-500/50 text-slate-100 text-sm font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap"
              >
                <Compass className="w-4 h-4 text-sky-300" />
                <span>Open Rover Simulator</span>
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* Light-First Aerospace Overview Section */}
      <section
        id="capabilities"
        className="bg-[#F6F8FB] border-b border-[#DCE3EC] py-16 sm:py-20 px-6 sm:px-10"
      >
        <div className="max-w-[1280px] mx-auto space-y-12">
          <div className="max-w-2xl space-y-3">
            <div className="font-mono-tabular text-[11px] uppercase tracking-[0.16em] text-[#0284C7] font-medium">
              Core Engineering Workflow
            </div>
            <h2 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-[#0B1526]">
              From raw orbital imagery to verified touchdown and traverse paths.
            </h2>
            <p className="text-sm sm:text-base text-[#475569] leading-relaxed">
              Built for scientific clarity, LUNARIS unites photometric surface segmentation,
              strict lander footprint clearance checks, and incremental rover path planning.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <div className="bg-white border border-[#DCE3EC] rounded-md p-6 space-y-3 shadow-[0_1px_2px_rgba(11,21,38,0.04)]">
              <div className="w-9 h-9 rounded-md bg-[#F0F9FF] border border-[#BAE6FD] flex items-center justify-center">
                <Layers className="w-4 h-4 text-[#0284C7]" />
              </div>
              <h3 className="font-display text-base font-semibold text-[#0B1526]">
                Terrain &amp; Boulder Detection
              </h3>
              <p className="text-sm text-[#475569] leading-relaxed">
                Upload PNG, JPG, WEBP, GeoTIFF, or full ZIP folders of real Moon imagery to map
                highlights, cast shadows, boulder heights, and crater bowls.
              </p>
            </div>

            <div className="bg-white border border-[#DCE3EC] rounded-md p-6 space-y-3 shadow-[0_1px_2px_rgba(11,21,38,0.04)]">
              <div className="w-9 h-9 rounded-md bg-[#F5F3FF] border border-[#DDD6FE] flex items-center justify-center">
                <ShieldCheck className="w-4 h-4 text-[#7C3AED]" />
              </div>
              <h3 className="font-display text-base font-semibold text-[#0B1526]">
                Safe Landing Pad Verification
              </h3>
              <p className="text-sm text-[#475569] leading-relaxed">
                Highlights Chandrayaan-3 qualified landing pads in purple, classifying boulder
                diameter (&lt;20 cm / 20–25 cm), crater diameter (&lt;0.6 m / 0.6–1.2 m), and slope
                (&lt;5° / 5°–10°).
              </p>
            </div>

            <div className="bg-white border border-[#DCE3EC] rounded-md p-6 space-y-3 shadow-[0_1px_2px_rgba(11,21,38,0.04)]">
              <div className="w-9 h-9 rounded-md bg-[#ECFDF5] border border-[#A7F3D0] flex items-center justify-center">
                <Route className="w-4 h-4 text-[#047857]" />
              </div>
              <h3 className="font-display text-base font-semibold text-[#0B1526]">
                Rover Mobility Simulation
              </h3>
              <p className="text-sm text-[#475569] leading-relaxed">
                Verify an unobstructed egress ramp and simulate incremental D* Lite traversal routes
                with Safety-First, Balanced, and Shortest cost weightings in 3D.
              </p>
            </div>
          </div>

          {/* Live Active Dataset Metrics Strip */}
          <div className="bg-white border border-[#DCE3EC] rounded-md px-6 py-5 grid grid-cols-2 lg:grid-cols-4 gap-6 shadow-[0_1px_2px_rgba(11,21,38,0.04)]">
            <div className="space-y-1">
              <div className="text-xs font-medium text-[#64748B]">Qualified Purple Pads</div>
              <div className="font-mono-tabular text-2xl font-semibold text-[#6D28D9]">
                {optimalZoneCount}
              </div>
              <div className="text-[11px] text-[#64748B]">Active site clearance verified</div>
            </div>
            <div className="space-y-1">
              <div className="text-xs font-medium text-[#64748B]">Mapped Boulders</div>
              <div className="font-mono-tabular text-2xl font-semibold text-[#0B1526]">
                {boulderCount}
              </div>
              <div className="text-[11px] text-[#64748B]">Detected surface rocks</div>
            </div>
            <div className="space-y-1">
              <div className="text-xs font-medium text-[#64748B]">Profiled Craters</div>
              <div className="font-mono-tabular text-2xl font-semibold text-[#0B1526]">
                {craterCount}
              </div>
              <div className="text-[11px] text-[#64748B]">Depth &amp; rim geometry checked</div>
            </div>
            <div className="space-y-1">
              <div className="text-xs font-medium text-[#64748B]">Chandrayaan-3 Safe Limit</div>
              <div className="font-mono-tabular text-2xl font-semibold text-[#0369A1]">
                &lt;20 cm · &lt;5°
              </div>
              <div className="text-[11px] text-[#64748B]">Boulder Ø &amp; slope · Crater &lt;0.6 m</div>
            </div>
          </div>
        </div>
      </section>

      {/* Restrained Aerospace Footer */}
      <footer className="bg-white py-8 px-6 sm:px-10 mt-auto">
        <div className="max-w-[1280px] mx-auto flex flex-wrap items-center justify-between gap-4 text-xs text-[#64748B]">
          <div className="flex items-center gap-3">
            <span className="font-display font-bold tracking-[0.1em] text-[#0B1526]">
              LUNARIS
            </span>
            <span aria-hidden="true">·</span>
            <span>Lunar Terrain Intelligence &amp; Rover Mobility Platform</span>
          </div>
          <div className="flex flex-wrap items-center gap-4">
            <div className="text-[11px] text-[#64748B]">
              Chandrayaan-3 safety classification · Real-image photometric analysis
            </div>
            {!__LUNARIS_STANDALONE__ && onDownloadHtml && (
              <button
                type="button"
                onClick={onDownloadHtml}
                disabled={downloadState === 'loading'}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded border text-[11px] font-semibold transition-colors whitespace-nowrap cursor-pointer disabled:opacity-70 disabled:cursor-wait ${
                  downloadState === 'done'
                    ? 'border-[#86EFAC] bg-[#F0FDF4] text-[#15803D]'
                    : downloadState === 'error'
                    ? 'border-[#FCA5A5] bg-[#FEF2F2] text-[#B91C1C]'
                    : 'border-[#CBD5E1] bg-white hover:bg-[#F8FAFC] hover:border-[#0284C7] text-[#0B1526]'
                }`}
                title="Download standalone single-file LUNARIS.html"
              >
                {downloadState === 'loading' ? (
                  <>
                    <Loader2 className="w-3.5 h-3.5 text-[#0284C7] animate-spin" />
                    <span>Preparing…</span>
                  </>
                ) : downloadState === 'done' ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-[#15803D]" />
                    <span>Saved</span>
                  </>
                ) : (
                  <>
                    <Download className="w-3.5 h-3.5 text-[#0284C7]" />
                    <span>Download HTML</span>
                  </>
                )}
              </button>
            )}
          </div>
        </div>
        {downloadError && (
          <div
            role="alert"
            className="max-w-[1280px] mx-auto mt-3 flex items-center justify-between gap-3 rounded border border-[#FECACA] bg-[#FEF2F2] px-3 py-2 text-[11px] text-[#991B1B]"
          >
            <span>{downloadError}</span>
            {onDismissDownloadError && (
              <button
                type="button"
                onClick={onDismissDownloadError}
                className="font-semibold hover:underline cursor-pointer"
              >
                Dismiss
              </button>
            )}
          </div>
        )}
      </footer>
    </div>
  );
}
