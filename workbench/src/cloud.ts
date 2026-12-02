import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import type { Project, State, XY, XYZ, Ruler } from './types.ts';
import { COLORS } from './types.ts';
import { lift, resolvePixel } from './geometry.ts';
import { t } from './i18n.ts';
import { CLOUD_PIXELS, spritePixelScale } from './cloud-metrics.ts';

export class CloudView {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(50, 1, .01, 1000);
  controls: OrbitControls;
  cloud: THREE.Points | null = null;
  overlay = new THREE.Group();
  sprites: { sprite: THREE.Sprite; width: number; height: number }[] = [];
  dashedLines: { material: LineMaterial; start: THREE.Vector3; end: THREE.Vector3 }[] = [];
  raycaster = new THREE.Raycaster();
  uv: XY[] = [];
  radius = 1;
  focusDepth = 1;
  state: State | null = null;
  project: Project | null = null;
  depth: Float32Array | null = null;
  selected = 'P';
  drag: string | null = null;
  pointer = new THREE.Vector2();
  onMove: (id: string, pixel: XY, finish: boolean) => void;
  onSelect: (id: string) => void;
  onBegin: () => void;
  locked = false;
  constructor(public host: HTMLElement, handlers: {
    move: CloudView['onMove']; select: CloudView['onSelect']; begin: () => void;
  }) {
    this.onMove = handlers.move;
    this.onSelect = handlers.select;
    this.onBegin = handlers.begin;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setClearColor('#111518');
    this.renderer.domElement.setAttribute('aria-label', t('cloudAlt'));
    this.renderer.domElement.dataset.testid = 'cloud-canvas';
    host.append(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = .09;
    this.scene.add(this.overlay);
    const resize = () => {
      const w = host.clientWidth, h = host.clientHeight;
      if (!w || !h) return;
      this.renderer.setSize(w, h);
      this.camera.aspect = w / h;
      this.updateProjection();
    };
    new ResizeObserver(resize).observe(host);
    this.renderer.setAnimationLoop(() => {
      if (!host.clientWidth || !host.clientHeight) return;
      this.controls.update();
      this.updateScreenSizes();
      this.renderer.render(this.scene, this.camera);
    });
    const canvas = this.renderer.domElement;
    canvas.addEventListener('pointerdown', event => {
      if (!this.project || !this.state || !this.depth || event.button !== 0) return;
      const candidates = this.hitControls(event.clientX, event.clientY);
      const id = candidates.includes(this.selected) ? this.selected : candidates[0];
      if (!id || (this.locked && ['R0', 'R1'].includes(id))) return;
      event.stopImmediatePropagation();
      this.drag = id;
      this.onSelect(id);
      this.onBegin();
      this.controls.enabled = false;
      canvas.setPointerCapture(event.pointerId);
    }, true);
    canvas.addEventListener('pointermove', event => {
      if (!this.drag) return;
      event.stopImmediatePropagation();
      const pixel = this.pickSurface(event.clientX, event.clientY);
      if (pixel) this.onMove(this.drag, pixel, false);
    }, true);
    const end = (event: PointerEvent) => {
      if (!this.drag) return;
      event.stopImmediatePropagation();
      const id = this.drag;
      this.drag = null;
      this.controls.enabled = true;
      const pixel = this.pickSurface(event.clientX, event.clientY)
        ?? (this.state ? resolvePixel(this.state, id) : null);
      if (pixel) this.onMove(id, pixel, true);
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    };
    canvas.addEventListener('pointerup', end, true);
    canvas.addEventListener('pointercancel', end, true);
    resize();
  }

  vector(p: XYZ) { return new THREE.Vector3(p[0], -p[1], -p[2]); }

  load(project: Project, image: HTMLImageElement, depth: Float32Array) {
    this.project = project;
    this.depth = depth;
    if (this.cloud) {
      this.scene.remove(this.cloud);
      this.cloud.geometry.dispose();
      (this.cloud.material as THREE.Material).dispose();
    }
    const canvas = document.createElement('canvas');
    canvas.width = project.width; canvas.height = project.height;
    const context = canvas.getContext('2d', { willReadFrequently: true })!;
    context.drawImage(image, 0, 0);
    const colors = context.getImageData(0, 0, canvas.width, canvas.height).data;
    const step = Math.max(1, Math.ceil(Math.sqrt(project.width * project.height / 110000)));
    const positions: number[] = [], rgb: number[] = [];
    this.uv = [];
    for (let y = 0; y < project.height; y += step) {
      for (let x = 0; x < project.width; x += step) {
        const p = lift([x, y], depth, project.width, project.height, project.intrinsics!);
        if (!p) continue;
        positions.push(p[0], -p[1], -p[2]);
        const index = (y * project.width + x) * 4;
        const color = new THREE.Color().setRGB(colors[index] / 255, colors[index + 1] / 255,
          colors[index + 2] / 255, THREE.SRGBColorSpace);
        rgb.push(color.r, color.g, color.b);
        this.uv.push([x, y]);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(rgb, 3));
    geometry.computeBoundingSphere();
    this.radius = Math.max(geometry.boundingSphere?.radius ?? 1, .01);
    const sortedZ = positions.filter((_, index) => index % 3 === 2).map(z => -z).sort((a, b) => a - b);
    this.focusDepth = sortedZ[Math.floor(sortedZ.length / 2)] ?? this.radius;
    this.cloud = new THREE.Points(geometry, new THREE.PointsMaterial({
      vertexColors: true, size: CLOUD_PIXELS.point, sizeAttenuation: false,
    }));
    this.scene.add(this.cloud);
    this.raycaster.params.Points!.threshold = this.radius * .009;
    this.reset();
    this.host.dataset.pointCount = String(this.uv.length);
  }

  updateProjection() {
    if (this.project) {
      const project = this.project;
      const fit = Math.max(1, (project.width / project.height) / this.camera.aspect) * 1.08;
      this.camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(project.height / (2 * project.intrinsics![1][1]) * fit));
    }
    this.camera.updateProjectionMatrix();
  }

  reset() {
    if (!this.cloud) return;
    if (this.host.clientWidth && this.host.clientHeight) {
      this.camera.aspect = this.host.clientWidth / this.host.clientHeight;
    }
    // Hidden panes retain the last valid aspect; the observer updates it when shown.
    this.camera.near = this.radius / 1000;
    this.camera.far = this.radius * 200;
    this.camera.position.set(0, 0, 0);
    this.camera.up.set(0, 1, 0);
    this.controls.target.set(0, 0, -this.focusDepth);
    this.controls.minDistance = this.radius * .05;
    this.controls.maxDistance = this.radius * 30;
    this.updateProjection();
    this.controls.update();
  }

  hitControls(x: number, y: number) {
    if (!this.state || !this.project || !this.depth) return [];
    const rect = this.renderer.domElement.getBoundingClientRect();
    const hits: { id: string; distance: number }[] = [];
    for (const [id, point] of Object.entries(this.state.points)) {
      if (!point || id === 'M') continue;
      const pixel = resolvePixel(this.state, id);
      const p = pixel && lift(pixel, this.depth, this.project.width, this.project.height, this.project.intrinsics!);
      if (!p) continue;
      const projected = this.vector(p).project(this.camera);
      const distance = Math.hypot(x - rect.left - (projected.x + 1) / 2 * rect.width,
        y - rect.top - (1 - projected.y) / 2 * rect.height);
      if (distance < 17 && Math.abs(projected.z) < 1) hits.push({ id, distance });
    }
    return hits.sort((a, b) => a.distance - b.distance).map(hit => hit.id);
  }

  pickSurface(x: number, y: number): XY | null {
    if (!this.cloud) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set((x - rect.left) / rect.width * 2 - 1, 1 - (y - rect.top) / rect.height * 2);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObject(this.cloud);
    const hit = hits[0];
    return hit?.index !== undefined ? this.uv[hit.index] : null;
  }

  update(state: State, target: Ruler | null, selected: string, companion: Ruler | null = null) {
    this.state = state; this.selected = selected; this.locked = state.reference_locked;
    this.sprites = [];
    this.dashedLines = [];
    for (const child of [...this.overlay.children]) {
      this.overlay.remove(child);
      const object = child as THREE.Mesh;
      // Three.js shares one geometry across all sprites.
      if (!(object instanceof THREE.Sprite)) object.geometry?.dispose();
      const materials = Array.isArray(object.material) ? object.material : [object.material];
      materials.forEach(material => material?.dispose());
    }
    if (!this.project || !this.depth) return;
    const xyz: Record<string, XYZ> = {};
    const groups: { ids: string[]; p: XYZ }[] = [];
    for (const [id, point] of Object.entries(state.points)) {
      if (!point || id === 'M') continue;
      const pixel = resolvePixel(state, id);
      const p = pixel && lift(pixel, this.depth, this.project.width, this.project.height, this.project.intrinsics!);
      if (!p) continue;
      xyz[id] = p;
      const group = groups.find(item => Math.hypot(...item.p.map((value, index) => value - p[index])) < 1e-8);
      if (group) group.ids.push(id); else groups.push({ ids: [id], p });
    }
    for (const { ids, p } of groups) {
      const id = ids.includes(selected) ? selected : ids[0];
      const text = ids.join(' / ');
      const markerCanvas = document.createElement('canvas');
      markerCanvas.width = markerCanvas.height = 64;
      const markerContext = markerCanvas.getContext('2d')!;
      markerContext.beginPath();
      markerContext.arc(32, 32, 28, 0, Math.PI * 2);
      markerContext.fillStyle = COLORS[id] ?? '#9ad1b0';
      markerContext.fill();
      markerContext.lineWidth = 6;
      markerContext.strokeStyle = '#151a20';
      markerContext.stroke();
      const diameter = ids.includes(selected) ? CLOUD_PIXELS.selectedMarker : CLOUD_PIXELS.marker;
      const marker = this.screenSprite(markerCanvas, diameter, diameter);
      marker.position.copy(this.vector(p));
      marker.renderOrder = 5;
      marker.userData.role = id;
      const labelCanvas = document.createElement('canvas');
      const measure = labelCanvas.getContext('2d')!;
      measure.font = `bold ${CLOUD_PIXELS.labelFont}px sans-serif`;
      const width = Math.ceil(measure.measureText(text).width) + 16;
      labelCanvas.width = width * 2;
      labelCanvas.height = CLOUD_PIXELS.labelHeight * 2;
      const ctx = labelCanvas.getContext('2d')!;
      ctx.scale(2, 2);
      ctx.fillStyle = '#151a20'; ctx.fillRect(0, 0, width, CLOUD_PIXELS.labelHeight);
      ctx.font = `bold ${CLOUD_PIXELS.labelFont}px sans-serif`;
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillStyle = COLORS[id] ?? '#9ad1b0';
      ctx.fillText(text, width / 2, CLOUD_PIXELS.labelHeight / 2);
      const label = this.screenSprite(labelCanvas, width, CLOUD_PIXELS.labelHeight);
      label.position.copy(marker.position);
      label.center.set(-CLOUD_PIXELS.labelOffsetX / width, -CLOUD_PIXELS.labelOffsetY / CLOUD_PIXELS.labelHeight);
      label.renderOrder = 6;
    }
    const line = (a: XYZ, b: XYZ, color: string, dashed = false) => {
      const material = new LineMaterial({
        color, linewidth: CLOUD_PIXELS.line, worldUnits: false, dashed,
        dashSize: CLOUD_PIXELS.dash, gapSize: CLOUD_PIXELS.gap,
        depthTest: false, depthWrite: false,
      });
      const start = this.vector(a), end = this.vector(b);
      const item = new Line2(new LineGeometry().setPositions([...start.toArray(), ...end.toArray()]), material);
      item.computeLineDistances();
      item.renderOrder = 4;
      this.overlay.add(item);
      if (dashed) this.dashedLines.push({ material, start, end });
    };
    if (xyz.R0 && xyz.R1) line(xyz.R0, xyz.R1, COLORS.R0);
    if (xyz.A && xyz.B) line(xyz.A, xyz.B, COLORS.A, true);
    for (const segment of Object.values(state.segments)) {
      if (segment && xyz[segment.start] && xyz[segment.end]) line(xyz[segment.start], xyz[segment.end], '#9ad1b0');
    }
    if (target) line(...target.endpoints, '#fff45c');
    if (companion) line(...companion.endpoints, '#80d5a9');
  }

  screenSprite(canvas: HTMLCanvasElement, width: number, height: number) {
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
      map: texture, sizeAttenuation: false, depthTest: false, depthWrite: false, toneMapped: false,
    }));
    // The world-space sprite bound does not describe its constant screen size.
    sprite.frustumCulled = false;
    sprite.material.addEventListener('dispose', () => texture.dispose());
    this.sprites.push({ sprite, width, height });
    this.overlay.add(sprite);
    return sprite;
  }

  updateScreenSizes() {
    const width = this.host.clientWidth, height = this.host.clientHeight;
    const scale = spritePixelScale(height, this.camera.projectionMatrix.elements[5]);
    for (const item of this.sprites) item.sprite.scale.set(item.width * scale, item.height * scale, 1);
    this.camera.updateMatrixWorld();
    for (const { material, start, end } of this.dashedLines) {
      const a = start.clone().project(this.camera), b = end.clone().project(this.camera);
      const pixels = Math.hypot((a.x - b.x) * width / 2, (a.y - b.y) * height / 2);
      material.dashScale = pixels / Math.max(start.distanceTo(end), 1e-8);
    }
  }
}
