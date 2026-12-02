import type { Project, State, XY, Ruler } from './types.ts';
import { COLORS } from './types.ts';
import { resolvePixel } from './geometry.ts';

export class ImageView {
  context: CanvasRenderingContext2D;
  image: HTMLImageElement | null = null;
  project: Project | null = null;
  state: State | null = null;
  target: Ruler | null = null;
  companion: Ruler | null = null;
  selected = 'R0';
  zoom = 1;
  pan: XY = [0, 0];
  tool = 'select';
  showControls = true;
  selectedIntent = '';
  private drag: { id: string | null; start: XY; pan: XY; moved: boolean;
    intent?: { id?: string; index: 0 | 1; pixels: [XY, XY] } } | null = null;
  onPlace: (xy: XY) => void;
  onMove: (id: string, pixel: XY, finish: boolean) => void;
  onSelect: (id: string) => void;
  onBegin: () => void;
  onZoom: (zoom: number) => void;
  onHover: (xy: XY | null) => void;
  onIntent: (pixels: [XY, XY]) => void;
  onIntentMove: (id: string, pixels: [XY, XY], finish: boolean) => void;
  onIntentSelect: (id: string) => void;
  constructor(public canvas: HTMLCanvasElement, handlers: {
    place: ImageView['onPlace']; move: ImageView['onMove']; select: ImageView['onSelect'];
    begin: ImageView['onBegin']; zoom: ImageView['onZoom']; hover: ImageView['onHover'];
    intent: ImageView['onIntent']; intentMove: ImageView['onIntentMove']; intentSelect: ImageView['onIntentSelect'];
  }) {
    this.context = canvas.getContext('2d')!;
    this.onPlace = handlers.place; this.onMove = handlers.move;
    this.onSelect = handlers.select; this.onBegin = handlers.begin;
    this.onZoom = handlers.zoom; this.onHover = handlers.hover;
    this.onIntent = handlers.intent; this.onIntentMove = handlers.intentMove; this.onIntentSelect = handlers.intentSelect;
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement!);
    canvas.addEventListener('wheel', event => {
      event.preventDefault();
      const rect = canvas.getBoundingClientRect();
      this.setZoom(this.zoom * Math.exp(-event.deltaY * .001), [event.clientX - rect.left, event.clientY - rect.top]);
    }, { passive: false });
    canvas.addEventListener('pointerdown', event => {
      if (!this.image || !this.state || !this.project) return;
      canvas.tabIndex = 0;
      canvas.focus({ preventScroll: true });
      const xy = this.local(event);
      if (event.button === 1 || event.button === 2 || this.tool === 'pan') {
        this.drag = { id: null, start: xy, pan: [...this.pan], moved: false };
      } else if (event.button === 0) {
        const pixel = this.toPixel(xy);
        if (this.tool === 'intent') {
          if (!this.inBounds(pixel)) return;
          this.drag = { id: null, start: xy, pan: [...this.pan], moved: false,
            intent: { index: 1, pixels: [[...pixel], [...pixel]] } };
          canvas.setPointerCapture(event.pointerId); return;
        }
        const hits = this.hit(xy);
        const intentHit = this.hitIntent(xy);
        if (this.tool === 'select' && intentHit && (!hits.length || intentHit.id === this.selectedIntent)) {
          this.onIntentSelect(intentHit.id); this.onBegin();
          this.drag = { id: null, start: xy, pan: [...this.pan], moved: false,
            intent: { ...intentHit, pixels: structuredClone(this.state.intent_segments[intentHit.id]!.pixels) } };
          canvas.setPointerCapture(event.pointerId); return;
        }
        let id = hits.includes(this.selected) ? this.selected : hits[0];
        if (this.tool === 'point' || this.tool === 'line' || (this.tool === 'place' && !hits.includes(this.selected))) {
          const pixel = this.toPixel(xy);
          if (this.inBounds(pixel)) this.onPlace(pixel);
          return;
        }
        if (id && !(this.state.reference_locked && ['R0', 'R1'].includes(id))) {
          this.onSelect(id); this.onBegin();
          this.drag = { id, start: xy, pan: [...this.pan], moved: false };
        } else if (this.tool === 'place') {
          const pixel = this.toPixel(xy);
          if (this.inBounds(pixel)) this.onPlace(pixel);
          return;
        } else {
          this.drag = { id: null, start: xy, pan: [...this.pan], moved: false };
        }
      }
      if (this.drag) canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener('pointermove', event => {
      const xy = this.local(event), pixel = this.toPixel(xy);
      this.onHover(this.inBounds(pixel) ? pixel : null);
      if (!this.drag) {
        canvas.style.cursor = ['place', 'point', 'line', 'intent'].includes(this.tool) ? 'crosshair'
          : this.hit(xy).length || this.hitIntent(xy) ? 'grab' : 'default';
        return;
      }
      if (Math.hypot(xy[0] - this.drag.start[0], xy[1] - this.drag.start[1]) > 2) this.drag.moved = true;
      if (this.drag.intent) {
        const intent = this.drag.intent;
        intent.pixels[intent.index] = this.clamp(pixel);
        if (intent.id && this.drag.moved && Math.hypot(intent.pixels[1][0] - intent.pixels[0][0],
          intent.pixels[1][1] - intent.pixels[0][1]) >= 1) this.onIntentMove(intent.id, intent.pixels, false);
        this.draw();
      } else if (this.drag.id) {
        if (this.drag.moved) this.onMove(this.drag.id, this.clamp(pixel), false);
      } else {
        this.pan = [this.drag.pan[0] + xy[0] - this.drag.start[0], this.drag.pan[1] + xy[1] - this.drag.start[1]];
        this.draw();
      }
    });
    const finish = (event: PointerEvent) => {
      if (!this.drag) return;
      const { id, moved, intent } = this.drag;
      this.drag = null;
      if (intent && moved) {
        intent.pixels[intent.index] = this.clamp(this.toPixel(this.local(event)));
        const length = Math.hypot(intent.pixels[1][0] - intent.pixels[0][0], intent.pixels[1][1] - intent.pixels[0][1]);
        if (intent.id) {
          if (length >= 1) this.onIntentMove(intent.id, intent.pixels, true);
        } else if (event.type !== 'pointercancel' && length * this.zoom >= 5 && length >= 1) this.onIntent(intent.pixels);
        this.draw();
      }
      if (id && moved) this.onMove(id, this.clamp(this.toPixel(this.local(event))), true);
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
    };
    canvas.addEventListener('pointerup', finish);
    canvas.addEventListener('pointercancel', finish);
    canvas.addEventListener('pointerleave', () => this.onHover(null));
    canvas.addEventListener('contextmenu', event => event.preventDefault());
  }

  resize() {
    const rect = this.canvas.parentElement!.getBoundingClientRect();
    const dpr = Math.min(devicePixelRatio, 2);
    this.canvas.width = Math.round(rect.width * dpr);
    this.canvas.height = Math.round(rect.height * dpr);
    this.draw();
  }
  local(event: PointerEvent): XY {
    const rect = this.canvas.getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  }
  toPixel(xy: XY): XY { return [(xy[0] - this.pan[0]) / this.zoom, (xy[1] - this.pan[1]) / this.zoom]; }
  toScreen(xy: XY): XY { return [xy[0] * this.zoom + this.pan[0], xy[1] * this.zoom + this.pan[1]]; }
  inBounds(p: XY) { return this.project && p[0] >= 0 && p[1] >= 0 && p[0] < this.project.width && p[1] < this.project.height; }
  clamp(p: XY): XY { return [Math.max(0, Math.min(this.project!.width - 1, p[0])), Math.max(0, Math.min(this.project!.height - 1, p[1]))]; }
  hit(xy: XY) {
    if (!this.state || !this.showControls) return [];
    return Object.keys(this.state.points).filter(id => {
      const p = resolvePixel(this.state!, id);
      if (!p) return false;
      const screen = this.toScreen(p);
      return Math.hypot(xy[0] - screen[0], xy[1] - screen[1]) < 15;
    }).sort((a, b) => a === this.selected ? -1 : b === this.selected ? 1 : 0);
  }
  hitIntent(xy: XY): { id: string; index: 0 | 1 } | null {
    if (!this.state || !this.showControls) return null;
    const entries = Object.entries(this.state.intent_segments).sort(([a], [b]) =>
      a === this.selectedIntent ? -1 : b === this.selectedIntent ? 1 : 0);
    for (const [id, intent] of entries) {
      if (!intent) continue;
      for (const index of [0, 1] as const) {
        const p = this.toScreen(intent.pixels[index]);
        if (Math.hypot(xy[0] - p[0], xy[1] - p[1]) < 12) return { id, index };
      }
    }
    return null;
  }
  cancelIntent() {
    if (this.drag?.intent && !this.drag.intent.id) { this.drag = null; this.draw(); }
  }
  fit() {
    if (!this.project) return;
    const { width, height } = this.canvas.getBoundingClientRect();
    this.zoom = Math.min((width - 64) / this.project.width, (height - 64) / this.project.height);
    this.pan = [(width - this.project.width * this.zoom) / 2, (height - this.project.height * this.zoom) / 2];
    this.onZoom(this.zoom); this.draw();
  }
  setZoom(value: number, center?: XY) {
    const rect = this.canvas.getBoundingClientRect();
    center ??= [rect.width / 2, rect.height / 2];
    const pixel = this.toPixel(center);
    this.zoom = Math.max(.05, Math.min(12, value));
    this.pan = [center[0] - pixel[0] * this.zoom, center[1] - pixel[1] * this.zoom];
    this.onZoom(this.zoom); this.draw();
  }
  update(state: State, target: Ruler | null, selected: string, companion: Ruler | null = null) {
    this.state = state; this.target = target; this.companion = companion; this.selected = selected; this.draw();
  }
  draw() {
    const ctx = this.context;
    const rect = this.canvas.getBoundingClientRect();
    const dpr = this.canvas.width / Math.max(1, rect.width);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);
    if (!this.image || !this.project) return;
    ctx.drawImage(this.image, ...this.pan, this.project.width * this.zoom, this.project.height * this.zoom);
    if (!this.state) return;
    const line = (first: XY, second: XY, color: string, width = 2, dash: number[] = []) => {
      const a = this.toScreen(first), b = this.toScreen(second);
      ctx.lineCap = 'round'; ctx.setLineDash(dash); ctx.lineWidth = width + 3; ctx.strokeStyle = '#0d1014bb';
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke(); ctx.setLineDash([]);
    };
    if (this.showControls) {
      const r0 = resolvePixel(this.state, 'R0'), r1 = resolvePixel(this.state, 'R1');
      const a = resolvePixel(this.state, 'A'), b = resolvePixel(this.state, 'B');
      if (r0 && r1) line(r0, r1, COLORS.R0, 2.5);
      if (a && b) line(a, b, COLORS.A, 1.5, [6, 5]);
      for (const segment of Object.values(this.state.segments)) {
        if (!segment) continue;
        const start = resolvePixel(this.state, segment.start), end = resolvePixel(this.state, segment.end);
        if (start && end) line(start, end, '#9ad1b0', 1.5);
      }
      const intents = Object.entries(this.state.intent_segments).filter(([, value]) => value);
      if (this.drag?.intent && !this.drag.intent.id) {
        intents.push(['', { pixels: this.drag.intent.pixels, label: '', kind: this.state.kind }]);
      }
      for (const [id, intent] of intents) {
        if (!intent) continue;
        const active = id === this.selectedIntent;
        line(...intent.pixels, '#e5a25c', active ? 2.5 : 2, [7, 5]);
        const a = this.toScreen(intent.pixels[0]), b = this.toScreen(intent.pixels[1]);
        const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
        ctx.save(); ctx.translate(...b); ctx.rotate(angle); ctx.setLineDash([]);
        ctx.beginPath(); ctx.moveTo(-10, -5); ctx.lineTo(0, 0); ctx.lineTo(-10, 5);
        ctx.strokeStyle = '#e5a25c'; ctx.lineWidth = 2; ctx.stroke(); ctx.restore();
        for (const [x, y] of [a, b]) {
          ctx.fillStyle = '#151a20'; ctx.fillRect(x - 4, y - 4, 8, 8);
          ctx.strokeStyle = '#e5a25c'; ctx.lineWidth = active ? 2 : 1; ctx.strokeRect(x - 4, y - 4, 8, 8);
        }
        if (id) {
          ctx.font = '600 11px system-ui'; ctx.textBaseline = 'middle';
          const label = `${id} · ${intent.kind.toUpperCase()}`, width = ctx.measureText(label).width + 10;
          const x = Math.max(2, Math.min(rect.width - width - 2, (a[0] + b[0]) / 2 + 8));
          const y = Math.max(12, Math.min(rect.height - 12, (a[1] + b[1]) / 2 - 14));
          ctx.fillStyle = '#151a20ee'; ctx.fillRect(x, y - 10, width, 20);
          ctx.fillStyle = '#e5a25c'; ctx.fillText(label, x + 5, y);
        }
      }
    }
    for (const [target, kind, color] of [
      [this.companion, this.state.companion?.kind, '#80d5a9'],
      [this.target, this.state.kind, '#fff45c'],
    ] as const) {
      if (!target) continue;
      line(...target.pixels, color, 2.5);
      const a = this.toScreen(target.pixels[0]), b = this.toScreen(target.pixels[1]);
      const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
      const arrow = (point: XY, direction: number) => {
        ctx.save(); ctx.translate(...point); ctx.rotate(direction);
        ctx.beginPath(); ctx.moveTo(-9, -4); ctx.lineTo(0, 0); ctx.lineTo(-9, 4);
        ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke(); ctx.restore();
      };
      arrow(b, angle);
      if (kind === 'resize') arrow(a, angle + Math.PI);
    }
    if (!this.showControls) return;
    const groups: { pixel: XY; ids: string[] }[] = [];
    for (const [id, point] of Object.entries(this.state.points)) {
      if (!point) continue;
      const pixel = resolvePixel(this.state, id);
      if (!pixel) continue;
      const group = groups.find(g => Math.hypot(g.pixel[0] - pixel[0], g.pixel[1] - pixel[1]) * this.zoom < 3);
      if (group) group.ids.push(id); else groups.push({ pixel, ids: [id] });
    }
    for (const group of groups) {
      const selected = group.ids.includes(this.selected);
      const [x, y] = this.toScreen(group.pixel);
      const color = COLORS[selected ? this.selected : group.ids[0]] ?? '#9ad1b0';
      ctx.fillStyle = '#10151bdd'; ctx.beginPath(); ctx.arc(x, y, selected ? 8 : 6.5, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = color; ctx.lineWidth = selected ? 2.5 : 2;
      ctx.beginPath(); ctx.arc(x, y, selected ? 6 : 4.5, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, 1.5, 0, Math.PI * 2); ctx.fill();
      if (selected) {
        ctx.globalAlpha = .35; ctx.beginPath(); ctx.arc(x, y, 12, 0, Math.PI * 2); ctx.stroke(); ctx.globalAlpha = 1;
      }
      const label = group.ids.join(' / ');
      ctx.font = '600 11px system-ui';
      const textWidth = ctx.measureText(label).width + 12;
      const lx = Math.min(rect.width - textWidth - 3, Math.max(3, x + 12));
      const ly = Math.max(3, Math.min(rect.height - 22, y - 25));
      ctx.strokeStyle = color; ctx.lineWidth = .8;
      ctx.beginPath(); ctx.moveTo(x + 4, y - 4); ctx.lineTo(lx, ly + 16); ctx.stroke();
      ctx.fillStyle = '#10151bea'; ctx.fillRect(lx, ly, textWidth, 21);
      ctx.fillStyle = color; ctx.textBaseline = 'middle'; ctx.fillText(label, lx + 6, ly + 10.5);
    }
  }
}
