import {
  createIcons, Ruler, Bot, Upload, Image, Columns2, Box, Undo2, Redo2, Eye, Scan,
  MousePointer2, Hand, MapPinPlus, Spline, Minus, Plus, ImagePlus,
  RotateCcw, Scaling, MoveRight, Unlink, ChevronDown, ChevronUp, Images, Download,
  Sparkles, X, Play, Square, Check, Link, MapPin, TriangleAlert, Wrench,
  LockKeyhole, Crosshair, Radio, MessageSquare, LoaderCircle, ChevronRight, ArrowDown, ScrollText,
  PenLine, ArrowLeftRight, Settings, Send,
} from 'lucide';
import { CloudView } from './cloud.ts';
import { ImageView } from './canvas.ts';
import { distance, lift, movePoint, resolvePixel, rulerPair } from './geometry.ts';
import { COLORS, initialState, ROLES } from './types.ts';
import type { AgentMessage, Change, Job, Project, Ruler as TargetRuler, State, XY } from './types.ts';
import { agentPromptForDisplay, locale, localeKey, projectName, serverText, t } from './i18n.ts';
import './styles.css';
import logoUrl from './logo.svg';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (value: unknown) => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
const icon = (name: string) => `<i data-lucide="${name}"></i>`;
const iconButton = (id: string, name: string, title: string) =>
  `<button id="${id}" class="icon-button" title="${title}" aria-label="${title}">${icon(name)}</button>`;
const icons = {
  Ruler, Bot, Upload, Image, Columns2, Box, Undo2, Redo2, Eye, Scan, MousePointer2,
  Hand, MapPinPlus, Spline, Minus, Plus, ImagePlus, RotateCcw, Scaling,
  MoveRight, Unlink, ChevronDown, ChevronUp, Images, Download, Sparkles, X, Play,
  Square, Check, Link, MapPin, TriangleAlert, Wrench, LockKeyhole, Crosshair, Radio,
  MessageSquare, LoaderCircle, ChevronRight, ArrowDown, ScrollText,
  PenLine, ArrowLeftRight, Settings, Send,
};
const refreshIcons = () => createIcons({ icons, attrs: { 'stroke-width': 1.65 } });
const apiPort = import.meta.env.VITE_RULER_API_PORT;
const siblingApi = apiPort ? new URL(`//${location.hostname}:${apiPort}`, location.href).origin : '';
const API = (new URLSearchParams(location.search).get('api') ?? siblingApi).replace(/\/+$/, '');
const url = (path: string) => `${API}${path}`;
async function request<T = any>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url(path), {
    ...init,
    headers: init?.body instanceof FormData ? init.headers : { 'Content-Type': 'application/json', ...init?.headers },
  });
  if (!response.ok) {
    let detail = '';
    try { detail = (await response.json()).detail; } catch { detail = response.statusText; }
    throw new Error(typeof detail === 'string' ? serverText(detail) : t('invalidRequest'));
  }
  return response.json();
}

document.documentElement.lang = locale === 'zh' ? 'zh-CN' : 'en';
document.title = `RulerEdit · ${t('workbench')}`;
document.getElementById('app')!.innerHTML = `
  <header class="app-header">
    <div class="brand"><img src="${logoUrl}" alt="RulerEdit" width="32" height="32"><span><b>RulerEdit</b></span><span class="workspace-label">${t('workbench')}</span></div>
    <div class="header-actions">
      <button id="locale" type="button" class="secondary" title="${t('language')}" aria-label="${t('language')}">${t('languageButton')}</button>
      ${iconButton('api-settings-open', 'settings', t('apiSettings'))}
      <select id="projects" aria-label="${t('openProject')}"><option value="">${t('openProjectOption')}</option></select>
      <button id="agent-open" class="secondary">${icon('bot')}<span>${t('aiRuler')}</span></button>
      <button id="upload-top" class="primary">${icon('upload')}<span>${t('upload')}</span></button>
      <input id="file" type="file" accept="image/png,image/jpeg,image/webp,image/bmp" hidden>
    </div>
  </header>
  <main class="app-layout">
    <section class="workspace">
      <div class="workspace-bar">
        <div class="view-tabs" role="tablist" aria-label="${t('views')}">
          <button data-view="image" class="active" role="tab" aria-selected="true">${icon('image')}${t('image')}</button>
          <button data-view="split" role="tab" aria-selected="false">${icon('columns-2')}${t('splitView')}</button>
          <button data-view="cloud" role="tab" aria-selected="false">${icon('box')}${t('cloud')}</button>
        </div>
        <div class="workspace-tools">
          ${iconButton('undo', 'undo-2', t('undo'))}${iconButton('redo', 'redo-2', t('redo'))}
          <span class="separator"></span>
          ${iconButton('visibility', 'eye', t('visibility'))}
          ${iconButton('fit', 'scan', t('fit'))}
        </div>
      </div>
      <div id="stage" class="stage" data-view="image">
        <div id="image-pane" class="image-pane">
          <canvas id="image-canvas" aria-label="${t('canvasAlt')}" data-testid="image-canvas"></canvas>
          <div id="image-badge" class="pane-badge" hidden>${icon('image')}<span>${t('source')}</span><span id="image-size"></span></div>
          <div id="tool-rail" class="tool-rail" hidden>
            <button data-tool="select" class="icon-button active" title="${t('selectControl')}" aria-label="${t('selectControl')}">${icon('mouse-pointer-2')}</button>
            <button data-tool="pan" class="icon-button" title="${t('pan')}" aria-label="${t('pan')}">${icon('hand')}</button>
            <span class="rail-separator"></span>
            <button data-tool="point" class="icon-button" title="${t('placeAuxPoint')}" aria-label="${t('placeAuxPoint')}">${icon('map-pin-plus')}</button>
            <button data-tool="line" class="icon-button" title="${t('drawAuxLine')}" aria-label="${t('drawAuxLine')}">${icon('spline')}</button>
            <button data-tool="intent" class="icon-button" title="${t('drawIntent')}" aria-label="${t('drawIntent')}">${icon('pen-line')}</button>
          </div>
          <div id="zoom-tools" class="zoom-tools" hidden>
            ${iconButton('zoom-out', 'minus', t('zoomOut'))}<output id="zoom-value">100%</output>${iconButton('zoom-in', 'plus', t('zoomIn'))}
          </div>
          <div id="empty" class="empty-state">
            <div class="upload-symbol">${icon('image-plus')}</div>
            <h1>${t('upload')}</h1>
            <button id="upload-center" class="primary">${icon('upload')}${t('chooseImage')}</button>
            <span class="file-types">PNG · JPG · WEBP</span>
          </div>
          <div id="drop-target" class="drop-target" hidden>${icon('upload')}${t('upload')}</div>
        </div>
        <div id="cloud-pane" class="cloud-pane">
          <div id="cloud-host"></div>
          <div class="pane-badge">${icon('box')}<span>${t('depthCloud')}</span><span id="point-count"></span></div>
          <div id="cloud-message" class="cloud-message">${t('waitingDepth')}</div>
          ${iconButton('cloud-reset', 'rotate-ccw', t('resetCloud'))}
        </div>
        <div id="depth-progress" class="depth-progress" hidden><span class="spinner"></span><span id="depth-text"></span><button id="depth-retry" class="text-button" hidden>${t('retry')}</button></div>
      </div>
      <div class="metrics-bar">
        <div><span class="swatch cyan"></span><span>${t('reference')}</span><strong id="reference-metric">—</strong></div>
        <div><span class="swatch pink"></span><span>${t('axis')}</span><strong id="axis-metric">—</strong></div>
        <div><span class="swatch yellow"></span><span id="target-label">${t('targetLength')}</span><strong id="target-metric">—</strong></div>
        <span id="cursor-metric" class="cursor-metric"></span>
      </div>
      <footer class="workspace-footer"><span id="project-name">${t('noImage')}</span><span id="geometry-status">${t('waitingImage')}</span></footer>
    </section>
    <aside class="sidebar">
      <div class="sidebar-title"><h2>${t('editControls')}</h2><span id="save-status" class="save-status">${t('noProject')}</span></div>
      <div class="sidebar-scroll">
        <section class="control-section">
          <div class="section-heading"><h3>${t('operation')}</h3><span id="operation-caption">${t('finalSize')}</span></div>
          <div class="segmented" id="kind-controls">
            <button data-kind="resize" class="active">${icon('scaling')}${t('resize')}</button>
            <button data-kind="move">${icon('move-right')}${t('move')}</button>
          </div>
          <div id="dual-controls" hidden><div class="section-heading"><span class="unit-tag">${t('moveResize')}</span><button id="keep-single" class="text-button">${icon('unlink')}${t('keepSingle')}</button></div><p id="dual-correspondence" class="diagnostic-summary"></p></div>
        </section>
        <section class="control-section">
          <div class="section-heading"><h3>${t('controls')}</h3>${iconButton('clear-points', 'rotate-ccw', t('clearPoints'))}</div>
          <div class="point-table-head"><span>${t('role')}</span><span>X</span><span>Y</span><span></span></div>
          <div id="point-list"></div>
          <div class="point-options">
            <label><input type="checkbox" id="snap" checked>${t('snap')}</label>
            <label><input type="checkbox" id="group-drag">${t('groupDrag')}</label>
          </div>
          <div class="point-options">
            <label><input type="checkbox" id="lock-reference">${t('lockReference')}</label>
            <button id="detach" class="text-button" disabled>${icon('unlink')}${t('detach')}</button>
          </div>
          <div id="merged-points" class="merged-points" hidden></div>
        </section>
        <section class="control-section">
          <div class="section-heading"><h3>${t('targetRuler')}</h3><span class="unit-tag">${t('relativeReference')}</span></div>
          <label class="field-row" for="ratio"><span>${t('scale')}</span><div class="number-stepper">
            ${iconButton('ratio-minus', 'minus', t('scaleDown'))}<input id="ratio" type="number" min="0.001" max="10000" step="0.05" value="1" aria-label="${t('targetScale')}">${iconButton('ratio-plus', 'plus', t('scaleUp'))}
          </div></label>
          <div class="field-row"><label for="alpha">${t('anchorFraction')}</label><div class="percent-input"><input id="alpha-number" type="number" min="0" max="100" step="0.1" value="0" aria-label="${t('anchorPercent')}"><span>%</span></div></div>
          <input id="alpha" class="range" type="range" min="0" max="100" step="0.1" value="0" aria-label="${t('anchorPosition')}">
          <div class="range-labels"><span>0%</span><span>25</span><span>50</span><span>75</span><span>100%</span></div>
          <div id="ruler-error" class="inline-status">${t('waitingPoints')}</div>
          <button id="agent-compose" class="secondary agent-compose">${icon('bot')}${t('autoRuler')}</button>
        </section>
        <section class="control-section">
          <div class="section-heading"><h3>${t('rulerIntent')}</h3><div class="inline-actions"><span class="unit-tag">${t('sketch2D')}</span>${iconButton('add-intent', 'pen-line', t('drawIntent'))}</div></div>
          <div id="intent-list" class="intent-list"><span class="muted">—</span></div>
        </section>
        <section class="control-section">
          <div class="section-heading"><h3>${t('auxMeasurements')}</h3><div class="inline-actions">${iconButton('add-point', 'map-pin-plus', t('addAuxPoint'))}${iconButton('add-line', 'spline', t('addAuxLine'))}</div></div>
          <div id="aux-list" class="aux-list"><span class="muted">—</span></div>
        </section>
        <section class="control-section">
          <div class="section-heading"><h3>${t('diagnostics')}</h3><button id="diagnostic-toggle" class="text-button">${t('expand')} ${icon('chevron-down')}</button></div>
          <div id="diagnostic-summary" class="diagnostic-summary"><span class="status-dot"></span><span>${t('waitingDepth')}</span></div>
          <div id="diagnostic-detail" hidden></div>
        </section>
        <section class="control-section prompt-section">
          <div class="section-heading"><h3>${t('editPrompt')}</h3><span class="unit-tag">${t('instruction')}</span></div>
          <textarea id="prompt" rows="4" maxlength="8000" aria-label="${t('editPrompt')}" placeholder="${t('promptPlaceholder')}"></textarea>
          <div class="prompt-actions"><button id="conditions" class="secondary">${icon('images')}${t('modelInputs')}</button><button id="export" class="icon-button" title="${t('export')}" aria-label="${t('export')}">${icon('download')}</button></div>
        </section>
      </div>
      <div class="sidebar-bottom"><button id="edit" class="primary">${icon('sparkles')}<span id="edit-label">${t('generate')}</span></button><button id="edit-latest" class="text-button" hidden>${icon('images')}${t('latestEdit')}</button><span id="edit-status">${t('editUnavailable')}</span></div>
    </aside>
  </main>
  <div id="toast" class="toast" hidden role="status"></div>
  <dialog id="conditions-dialog" class="large-dialog">
    <div class="dialog-header"><div><span class="eyebrow">${t('modelInputs')}</span><h2>${t('actualInputs')}</h2></div><div class="inline-actions"><button id="edit-stop" class="secondary" hidden>${icon('square')}${t('stop')}</button><a id="download-bundle" class="secondary" hidden>${icon('download')}${t('downloadBundle')}</a>${iconButton('conditions-close', 'x', t('closeConditions'))}</div></div>
    <div id="conditions-progress" class="dialog-progress"></div>
    <div class="condition-grid">
      <figure><figcaption><span>01</span>${t('markedSource')}</figcaption><img id="condition-source" alt="${t('sourceAlt')}"></figure>
      <figure><figcaption><span>02</span>${t('geometryReference')}</figcaption><img id="condition-reference" alt="${t('referenceAlt')}"></figure>
      <figure id="resize-condition-figure" hidden><figcaption><span>03</span>${t('resizeSpan')}</figcaption><img id="condition-resize" alt="${t('resizeAlt')}"></figure>
    </div>
    <div id="output-section" hidden><h3>${t('editResult')}</h3><p id="inference-info"></p><img id="edit-output" alt="${t('outputAlt')}"></div>
    <details class="prompt-details"><summary>${t('fullPrompt')}</summary><p id="full-prompt"></p></details>
  </dialog>
  <dialog id="agent-dialog" class="agent-dialog">
    <div class="dialog-header"><div><span class="eyebrow">${t('agentEyebrow')}</span><h2>${t('autoRuler')}</h2></div><div class="inline-actions"><span id="agent-status">${t('agentIdle')}</span>${iconButton('agent-system-open', 'scroll-text', t('viewSystem'))}${iconButton('agent-close', 'x', t('closeAgent'))}</div></div>
    <div class="agent-body">
      <div class="agent-preview"><img id="agent-frame" alt="${t('frameAlt')}"><div id="agent-empty">${t('noFrame')}</div><div id="agent-frame-label" class="pane-badge" hidden></div><label class="agent-follow"><input id="agent-follow" type="checkbox" checked>${t('liveFollow')}</label></div>
      <div class="agent-panel">
        <div class="agent-transcript"><div id="agent-events" class="agent-events" role="log" aria-live="polite">
        <div id="agent-thinking" class="agent-thinking" hidden>${icon('loader-circle')}<span>${t('thinking')}</span></div>
        <div id="agent-result" class="agent-result" hidden><p id="agent-summary"></p><select id="agent-edit-select" aria-label="${t('selectPlan')}"></select><div class="agent-editor-prompt"><label for="agent-edit-prompt">${t('editPrompt')}</label><textarea id="agent-edit-prompt" rows="2" maxlength="2000" aria-label="${t('agentPromptAlt')}"></textarea></div><div id="agent-plan-details"></div><button id="agent-apply" class="primary">${icon('check')}${t('apply')}</button></div>
        </div>${iconButton('agent-jump', 'arrow-down', t('latest'))}</div>
        <div class="agent-input">
          <section id="agent-followup" class="agent-followup" hidden aria-labelledby="agent-followup-title">
            <h3 id="agent-followup-title">${t('followupTitle')}</h3><p id="agent-question"></p>
            <div id="agent-options" class="agent-options" role="group" aria-labelledby="agent-question"></div>
          </section>
          <label id="agent-prompt-label" class="agent-prompt-label" for="agent-prompt">${t('agentRequest')}</label>
          <textarea id="agent-prompt" rows="3" maxlength="8000" aria-label="${t('agentRequest')}" placeholder="${t('agentPlaceholder')}"></textarea>
          <div class="agent-compose-tools">
            <select id="agent-mode" aria-label="${t('agentMode')}"><option value="auto">${t('autoMode')}</option><option value="move">${t('move')}</option><option value="resize">${t('resize')}</option><option value="move_resize">${t('moveResize')}</option></select>
            ${iconButton('agent-draw-intent', 'pen-line', t('drawIntent'))}<span id="agent-intent-count" class="unit-tag"></span>
          </div>
          <label class="agent-preserve"><input type="checkbox" id="agent-preserve">${t('preserveRuler')}</label>
          <div class="agent-controls"><label><input type="checkbox" id="agent-lock">${t('useLockedReference')}</label>
            <div class="agent-send-controls"><button id="agent-start" class="primary">${icon('play')}${t('start')}</button><button id="agent-resume" class="primary" hidden>${icon('send')}${t('followupSend')}</button><button id="agent-stop" class="secondary" disabled>${icon('square')}${t('stop')}</button></div>
          </div>
          <div id="agent-model" class="agent-model"></div>
        </div>
      </div>
    </div>
  </dialog>
  <dialog id="agent-system-dialog" class="agent-system-dialog"><div class="dialog-header"><h2>${t('systemPrompt')}</h2>${iconButton('agent-system-close', 'x', t('closeSystem'))}</div><pre id="agent-system-content"></pre></dialog>
  <dialog id="api-settings-dialog" class="api-settings-dialog" aria-labelledby="api-settings-title">
    <form id="api-settings-form" autocomplete="off">
      <div class="dialog-header"><h2 id="api-settings-title">${t('apiSettings')}</h2><button id="api-settings-close" type="button" class="icon-button" aria-label="${t('apiCancel')}">${icon('x')}</button></div>
      <div class="api-settings-body">
        <label for="api-key">${t('apiKey')}</label><input id="api-key" type="password" autocomplete="new-password" maxlength="8192">
        <p id="api-key-status"></p>
        <label for="api-base">${t('baseUrl')}</label><input id="api-base" type="url" required placeholder="https://provider.example/v1" autocomplete="off">
        <label for="api-model">${t('apiModel')}</label><input id="api-model" required maxlength="200" value="gpt-6-astra" autocomplete="off">
        <p>${t('apiPrivacy')}</p><p>${t('apiTransport')}</p>
        <p id="api-settings-error" role="alert"></p>
        <div class="api-settings-actions"><button id="api-settings-clear" type="button" class="text-button">${icon('rotate-ccw')}${t('apiClear')}</button><button id="api-settings-cancel" type="button" class="secondary">${t('apiCancel')}</button><button id="api-settings-save" type="submit" class="primary">${icon('check')}${t('apiSave')}</button></div>
      </div>
    </form>
  </dialog>
`;
refreshIcons();

let project: Project | null = null;
let state = initialState();
let depth: Float32Array | null = null;
let image: HTMLImageElement | null = null;
let cloud: CloudView | null = null;
let selected = 'R0';
let currentRuler: TargetRuler | null = null;
let companionRuler: TargetRuler | null = null;
let pending: Change[] = [];
let saving = false;
let saveTimer: ReturnType<typeof setTimeout>;
let geometryTimer: ReturnType<typeof setTimeout>;
let diagnostic: any = null;
let diagnosticOpen = false;
let view = 'image';
let loadingDepthFor = '';
let loadGeneration = 0;
let history: State[] = [], future: State[] = [];
let lineStart: string | null = null;
let groupMembers: string[] = [];
let dragOrigin: XY | null = null;
let groupOrigins: Record<string, XY> = {};
let agentJob: Job | null = null;
let agentEvents: EventSource | null = null;
let agentStarting = false;
let conditionGeneration = 0;
let conditionJob: Job | null = null;
let editJob: Job | null = null;
let conditionEvents: EventSource | null = null;
let conditionStarting = false;
let conditionRestoring = false;
const jobRunning = (job: Job | null) => !!job && ['queued', 'running'].includes(job.status);
let toastTimer: ReturnType<typeof setTimeout>;

function toast(message: string) {
  $('toast').textContent = message; $('toast').hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => $('toast').hidden = true, 6000);
}
function capture() {
  history.push(structuredClone(state));
  if (history.length > 80) history.shift();
  future = []; updateHistory();
}
function updateHistory() {
  ($('undo') as HTMLButtonElement).disabled = !history.length;
  ($('redo') as HTMLButtonElement).disabled = !future.length;
}
function queue(changes: Change[]) {
  if (!project) return;
  for (const change of changes) {
    const index = pending.findIndex(item => JSON.stringify(item.path) === JSON.stringify(change.path));
    if (index >= 0) pending[index] = structuredClone(change); else pending.push(structuredClone(change));
  }
  $('save-status').textContent = t('pending'); $('save-status').dataset.status = 'pending';
  clearTimeout(saveTimer);
  saveTimer = setTimeout(flush, 200);
}
async function flush() {
  if (saving || !pending.length || !project) return;
  saving = true;
  const batch = pending; pending = [];
  const id = project.id;
  $('save-status').textContent = t('saving');
  try {
    const doc = await request(`/api/projects/${id}/state`, {
      method: 'PATCH', body: JSON.stringify({ changes: batch }),
    });
    if (project?.id === id) {
      project.revision = doc.revision;
      if (!pending.length) {
        state = { ...initialState(), ...doc.data };
        render();
        $('save-status').textContent = t('saved'); $('save-status').dataset.status = 'saved';
      }
    }
  } catch (error) {
    if (project?.id === id) {
      const newer = pending;
      pending = batch;
      for (const change of newer) {
        const index = pending.findIndex(item => JSON.stringify(item.path) === JSON.stringify(change.path));
        if (index >= 0) pending[index] = change; else pending.push(change);
      }
      $('save-status').textContent = t('offline'); $('save-status').dataset.status = 'offline';
    }
  } finally {
    saving = false;
    if (pending.length) saveTimer = setTimeout(flush, 1500);
  }
}
function stateDiff(before: State, after: State): Change[] {
  if (after.companion) {
    for (const id of ['R0', 'R1']) {
      const pixel = resolvePixel(after, id);
      if (pixel) after.companion.pixels[id] = [...pixel];
    }
  }
  const changes: Change[] = [];
  for (const key of Object.keys(after) as (keyof State)[]) {
    if (key === 'points' || key === 'segments' || key === 'intent_segments') {
      for (const id of new Set([...Object.keys(before[key]), ...Object.keys(after[key])])) {
        if (JSON.stringify(before[key][id]) !== JSON.stringify(after[key][id])) {
          changes.push({ path: [key, id], value: after[key][id] ?? null });
        }
      }
    } else if (JSON.stringify(before[key]) !== JSON.stringify(after[key])) changes.push({ path: [key], value: after[key] });
  }
  return changes;
}
function change(edit: () => void, record = true) {
  if (!project) return;
  const before = structuredClone(state);
  if (record) capture();
  edit();
  if (state.companion) {
    for (const id of ['R0', 'R1']) {
      const pixel = resolvePixel(state, id);
      if (pixel) state.companion.pixels[id] = [...pixel];
    }
  }
  queue(stateDiff(before, state)); render(); scheduleGeometry();
}
function beginDrag() {
  capture();
  groupMembers = [];
  groupOrigins = {};
  dragOrigin = resolvePixel(state, selected);
}
function move(id: string, pixel: XY, finish: boolean) {
  if (!project) return;
  if (state.reference_locked && ['R0', 'R1'].includes(id)) return;
  const before = structuredClone(state);
  if (!dragOrigin) dragOrigin = resolvePixel(state, id);
  if (($('group-drag') as HTMLInputElement).checked && dragOrigin) {
    if (!groupMembers.length) {
      groupMembers = Object.keys(state.points).filter(key => {
        const xy = resolvePixel(state, key);
        return xy && Math.hypot(xy[0] - dragOrigin![0], xy[1] - dragOrigin![1]) < .001;
      });
      for (const key of groupMembers) groupOrigins[key] = [...resolvePixel(state, key)!];
    }
    if (!state.reference_locked || !groupMembers.some(key => ['R0', 'R1'].includes(key))) {
      const dx = pixel[0] - dragOrigin[0], dy = pixel[1] - dragOrigin[1];
      for (const key of groupMembers) {
        state.points[key] = { pixel: [
          Math.max(0, Math.min(project.width - 1, groupOrigins[key][0] + dx)),
          Math.max(0, Math.min(project.height - 1, groupOrigins[key][1] + dy)),
        ], bind: key === id ? null : id };
      }
    }
  } else {
    let snapTo: string | null = null;
    if (finish && state.snap) {
      let nearest = 12 / imageView.zoom;
      for (const key of Object.keys(state.points)) {
        if (key === id) continue;
        const xy = resolvePixel(state, key);
        if (!xy) continue;
        const distance = Math.hypot(xy[0] - pixel[0], xy[1] - pixel[1]);
        if (distance < nearest) { nearest = distance; snapTo = key; }
      }
    }
    movePoint(state, id, pixel, snapTo);
  }
  queue(stateDiff(before, state));
  render();
  if (finish) { dragOrigin = null; groupMembers = []; scheduleGeometry(); }
}
function select(id: string, placeMode = false) {
  imageView.cancelIntent(); imageView.selectedIntent = '';
  selected = id; imageView.tool = placeMode ? 'place' : 'select';
  render(); scheduleGeometry();
}
function nextPoint(prefix: string, object: Record<string, unknown>) {
  let number = 1;
  while (`${prefix}${number}` in object) number++;
  return `${prefix}${number}`;
}
function place(pixel: XY) {
  if (!project) return;
  if (imageView.tool === 'point') {
    const id = nextPoint('X', state.points);
    change(() => state.points[id] = { pixel });
    selected = id; render(); return;
  }
  if (imageView.tool === 'line') {
    const hits = imageView.hit(imageView.toScreen(pixel));
    const id = hits[0] ?? nextPoint('X', state.points);
    change(() => {
      if (!state.points[id]) state.points[id] = { pixel };
      if (!lineStart) { lineStart = id; }
      else {
        state.segments[nextPoint('L', state.segments)] = { start: lineStart, end: id };
        lineStart = null;
      }
    });
    selected = id; render(); return;
  }
  const id = selected;
  if (state.reference_locked && ['R0', 'R1'].includes(id)) { toast(t('referenceLocked')); return; }
  change(() => {
    movePoint(state, id, pixel);
    if (id === 'A' && !state.points.P) state.points.P = { pixel: [...pixel], bind: 'A' };
  });
  const next = ['R0', 'R1', 'A', 'B'].find(role => !state.points[role]);
  select(next ?? 'P', !!next);
}

const imageView = new ImageView($<HTMLCanvasElement>('image-canvas'), {
  place, move, select: id => select(id), begin: beginDrag,
  zoom: zoom => $('zoom-value').textContent = `${Math.round(zoom * 100)}%`,
  hover: pixel => {
    $('cursor-metric').textContent = pixel ? `${pixel[0].toFixed(0)}, ${pixel[1].toFixed(0)} px` : '';
  },
  intent: pixels => {
    if (Object.values(state.intent_segments).filter(Boolean).length >= 64) { toast(t('tooManySketches')); return; }
    const id = nextPoint('S', state.intent_segments);
    imageView.selectedIntent = id;
    change(() => state.intent_segments[id] = { pixels: structuredClone(pixels), label: '', kind: state.kind });
    setTool('select');
  },
  intentMove: (id, pixels, finish) => {
    if (!state.intent_segments[id]) return;
    change(() => state.intent_segments[id]!.pixels = structuredClone(pixels), false);
    if (finish) dragOrigin = null;
  },
  intentSelect: id => { imageView.selectedIntent = id; render(); },
});

function ensureCloud() {
  if (cloud || !project || !depth || !image) return;
  try {
    cloud = new CloudView($('cloud-host'), { move, select: id => select(id), begin: beginDrag });
    cloud.load(project, image, depth);
    $('point-count').textContent = t('pointCount', cloud.uv.length.toLocaleString());
    $('cloud-message').hidden = true;
    cloud.update(state, currentRuler, selected, companionRuler);
  } catch (error) {
    $('cloud-message').textContent = t('noWebGL');
    $('cloud-message').hidden = false;
  }
}

function updateRuler() {
  let message = project ? t('waitingDepth') : t('waitingImage');
  currentRuler = null;
  companionRuler = null;
  if (project && depth && project.intrinsics) {
    try {
      const pair = rulerPair(state, depth, project.width, project.height, project.intrinsics);
      currentRuler = pair.primary; companionRuler = pair.companion;
      message = t('validGeometry');
    } catch (error) { message = (error as Error).message; }
  }
  $('ruler-error').textContent = message;
  $('ruler-error').classList.toggle('valid', !!currentRuler);
  $('reference-metric').textContent = currentRuler ? '1.000 d' : '—';
  $('axis-metric').textContent = currentRuler ? `${(distance(currentRuler.xyz.A, currentRuler.xyz.B) / currentRuler.referenceLength).toFixed(3)} d` : '—';
  $('target-metric').textContent = currentRuler ? `${state.ratio.toFixed(3)} d` : '—';
  $('geometry-status').textContent = currentRuler ? t('geometryReady') : message;
  imageView.update(state, currentRuler, selected, companionRuler);
  cloud?.update(state, currentRuler, selected, companionRuler);
}

function render() {
  updateRuler();
  updateHistory();
  const points = $('point-list');
  if (!points.children.length) {
    points.innerHTML = ROLES.map(id => {
      const pixel = resolvePixel(state, id);
      const bound = state.points[id]?.bind;
      const locked = state.reference_locked && ['R0', 'R1'].includes(id);
      return `<div class="point-row ${id === selected ? 'selected' : ''}" data-role="${id}" style="--point-color:${COLORS[id]}">
        <button class="role-button" data-select="${id}" aria-label="${t('select', id)}" title="${t('selectOrPlace', id)}"><span class="point-symbol"></span>${id}</button>
        <input aria-label="${id} X" data-coordinate="${id}" data-axis="0" type="number" step="0.1" min="0" max="${(project?.width ?? 1) - 1}" value="${pixel ? pixel[0].toFixed(1) : ''}" placeholder="—" ${locked || !pixel ? 'disabled' : ''}>
        <input aria-label="${id} Y" data-coordinate="${id}" data-axis="1" type="number" step="0.1" min="0" max="${(project?.height ?? 1) - 1}" value="${pixel ? pixel[1].toFixed(1) : ''}" placeholder="—" ${locked || !pixel ? 'disabled' : ''}>
        <button class="icon-button tiny" data-select="${id}" title="${bound ? t('boundTo', bound) : locked ? t('locked') : t('replacePoint')}" aria-label="${t('place', id)}">${icon(bound ? 'link' : locked ? 'lock-keyhole' : 'crosshair')}</button>
      </div>`;
    }).join('');
    points.querySelectorAll<HTMLButtonElement>('[data-select]').forEach(button => {
      button.onclick = () => select(button.dataset.select!, true);
    });
    points.querySelectorAll<HTMLInputElement>('[data-coordinate]').forEach(input => {
      let changed = false;
      input.onfocus = () => { changed = false; };
      input.oninput = () => {
        const id = input.dataset.coordinate!, pixel = resolvePixel(state, id);
        if (!pixel || !project) return;
        const value = input.valueAsNumber, axis = Number(input.dataset.axis);
        if (!Number.isFinite(value) || value < 0 || value >= (axis ? project.height : project.width)) return;
        const next: XY = [...pixel]; next[axis] = value;
        change(() => movePoint(state, id, next), !changed);
        changed = true;
      };
      input.onchange = () => {
        const id = input.dataset.coordinate!, pixel = resolvePixel(state, id);
        if (!pixel || !project) return;
        const value = input.valueAsNumber, axis = Number(input.dataset.axis);
        if (!Number.isFinite(value) || value < 0 || value >= (axis ? project.height : project.width)) {
          toast(t('pixelBounds')); input.value = pixel[axis].toFixed(1); return;
        }
      };
    });
  }
  for (const id of ROLES) {
    const row = points.querySelector<HTMLElement>(`[data-role="${id}"]`)!;
    const pixel = resolvePixel(state, id), bound = state.points[id]?.bind;
    const locked = state.reference_locked && ['R0', 'R1'].includes(id);
    row.classList.toggle('selected', id === selected);
    for (const input of row.querySelectorAll<HTMLInputElement>('[data-coordinate]')) {
      const axis = Number(input.dataset.axis);
      input.disabled = locked || !pixel;
      input.max = String(((axis ? project?.height : project?.width) ?? 1) - 1);
      if (document.activeElement !== input) input.value = pixel ? pixel[axis].toFixed(1) : '';
    }
    const placeButton = row.querySelector<HTMLButtonElement>('.icon-button')!;
    placeButton.title = bound ? t('boundTo', bound) : locked ? t('locked') : t('replacePoint');
    const glyph = bound ? 'link' : locked ? 'lock-keyhole' : 'crosshair';
    if (placeButton.dataset.glyph !== glyph) {
      placeButton.innerHTML = icon(glyph); placeButton.dataset.glyph = glyph;
    }
  }
  for (const [id, value] of [['ratio', state.ratio], ['alpha-number', state.alpha * 100], ['alpha', state.alpha * 100]] as const) {
    if (document.activeElement !== $(id)) $<HTMLInputElement>(id).value = String(Number(value.toFixed(3)));
  }
  if (document.activeElement !== $('prompt')) $<HTMLTextAreaElement>('prompt').value = state.prompt;
  if (!agentJob || !['running', 'queued'].includes(agentJob.status))
    $<HTMLSelectElement>('agent-mode').value = state.agent_mode;
  $('dual-controls').hidden = !state.companion;
  $('dual-correspondence').textContent = state.coupling?.description ?? '';
  $<HTMLInputElement>('snap').checked = state.snap;
  $<HTMLInputElement>('lock-reference').checked = state.reference_locked;
  $<HTMLInputElement>('alpha').disabled = state.kind === 'move';
  $<HTMLInputElement>('alpha-number').disabled = state.kind === 'move';
  $('operation-caption').textContent = state.kind === 'resize' ? t('finalSize') : t('translationDistance');
  $('target-label').textContent = state.kind === 'resize' ? t('targetLength') : t('moveDistance');
  document.querySelectorAll<HTMLButtonElement>('[data-kind]').forEach(button => button.classList.toggle('active', button.dataset.kind === state.kind));
  document.querySelectorAll<HTMLButtonElement>('[data-tool]').forEach(button => button.classList.toggle('active', button.dataset.tool === imageView.tool));
  $<HTMLButtonElement>('detach').disabled = !state.points[selected]?.bind
    && !Object.values(state.points).some(point => point?.bind === selected);
  const pixel = resolvePixel(state, selected);
  const merged = pixel ? Object.keys(state.points).filter(id => {
    const p = resolvePixel(state, id);
    return p && Math.hypot(p[0] - pixel[0], p[1] - pixel[1]) < .001;
  }) : [];
  $('merged-points').hidden = merged.length < 2;
  $('merged-points').innerHTML = `<span>${icon('link')}</span>${merged.map(id => `<button data-merged="${id}" class="${id === selected ? 'active' : ''}">${esc(id)}</button>`).join('')}`;
  $('merged-points').querySelectorAll<HTMLButtonElement>('[data-merged]').forEach(button => button.onclick = () => select(button.dataset.merged!));
  renderAux();
  renderIntents();
  renderDiagnostics();
  refreshIcons();
}

function renderIntents() {
  const entries = Object.entries(state.intent_segments).filter(([, segment]) => segment);
  $('agent-intent-count').textContent = entries.length ? t('sketchCount', entries.length) : t('noSketches');
  if ($('intent-list').contains(document.activeElement) && document.activeElement?.matches('input')) return;
  $('intent-list').innerHTML = entries.map(([id, segment]) => {
    const length = Math.hypot(segment!.pixels[1][0] - segment!.pixels[0][0], segment!.pixels[1][1] - segment!.pixels[0][1]);
    return `<div class="intent-row ${imageView.selectedIntent === id ? 'selected' : ''}" data-intent="${id}">
      <div class="intent-heading"><button class="text-button" data-intent-select="${id}">${icon('pen-line')}${id}</button>
        <select data-intent-kind="${id}" aria-label="${t('intentKind', id)}"><option value="resize" ${segment!.kind === 'resize' ? 'selected' : ''}>${t('finalSize')}</option><option value="move" ${segment!.kind === 'move' ? 'selected' : ''}>${t('displacement')}</option></select>
        <span>${length.toFixed(0)} px</span>
        <button class="icon-button tiny" data-intent-reverse="${id}" title="${t('reverse', id)}" aria-label="${t('reverse', id)}">${icon('arrow-left-right')}</button>
        <button class="icon-button tiny" data-intent-delete="${id}" title="${t('delete', id)}" aria-label="${t('delete', id)}">${icon('x')}</button></div>
      <input data-intent-label="${id}" aria-label="${t('intentObject', id)}" maxlength="160" value="${esc(segment!.label)}" placeholder="${t('objectPlaceholder')}">
    </div>`;
  }).join('') || '<span class="muted">—</span>';
  $('intent-list').querySelectorAll<HTMLButtonElement>('[data-intent-select]').forEach(button => button.onclick = () => {
    imageView.selectedIntent = button.dataset.intentSelect!; setTool('select');
  });
  $('intent-list').querySelectorAll<HTMLSelectElement>('[data-intent-kind]').forEach(input => input.onchange = () => {
    change(() => state.intent_segments[input.dataset.intentKind!]!.kind = input.value as State['kind']);
  });
  $('intent-list').querySelectorAll<HTMLInputElement>('[data-intent-label]').forEach(input => {
    let recorded = false;
    input.oninput = () => {
      change(() => state.intent_segments[input.dataset.intentLabel!]!.label = input.value, !recorded); recorded = true;
    };
  });
  $('intent-list').querySelectorAll<HTMLButtonElement>('[data-intent-reverse]').forEach(button => button.onclick = () => change(() => {
    const segment = state.intent_segments[button.dataset.intentReverse!]!;
    segment.pixels = [segment.pixels[1], segment.pixels[0]];
  }));
  $('intent-list').querySelectorAll<HTMLButtonElement>('[data-intent-delete]').forEach(button => button.onclick = () => change(() => {
    state.intent_segments[button.dataset.intentDelete!] = null;
    if (imageView.selectedIntent === button.dataset.intentDelete) imageView.selectedIntent = '';
  }));
}

function renderAux() {
  const entries: string[] = [];
  for (const id of Object.keys(state.points).filter(id => !ROLES.includes(id) && state.points[id])) {
    const pixel = resolvePixel(state, id)!;
    entries.push(`<div class="aux-row"><button class="text-button" data-aux-select="${id}">${icon('map-pin')}${esc(id)}</button><span>${pixel.map(x => x.toFixed(0)).join(', ')}</span><button class="icon-button tiny" data-delete-point="${id}" title="${t('delete', id)}" aria-label="${t('delete', id)}">${icon('x')}</button></div>`);
  }
  for (const [id, segment] of Object.entries(state.segments)) {
    if (!segment) continue;
    let length = t('missingDepth');
    if (project && depth && project.intrinsics) {
      const a = resolvePixel(state, segment.start), b = resolvePixel(state, segment.end);
      const x = a && lift(a, depth, project.width, project.height, project.intrinsics);
      const y = b && lift(b, depth, project.width, project.height, project.intrinsics);
      const r0 = resolvePixel(state, 'R0'), r1 = resolvePixel(state, 'R1');
      const p0 = r0 && lift(r0, depth, project.width, project.height, project.intrinsics);
      const p1 = r1 && lift(r1, depth, project.width, project.height, project.intrinsics);
      const ref = p0 && p1 ? distance(p0, p1) : 0;
      if (x && y && ref > 1e-8) length = `${(distance(x, y) / ref).toFixed(3)} d`;
    }
    entries.push(`<div class="aux-row"><span>${esc(id)} · ${esc(segment.start)}–${esc(segment.end)}</span><strong>${length}</strong><button class="icon-button tiny" data-delete-line="${id}" title="${t('delete', id)}" aria-label="${t('delete', id)}">${icon('x')}</button></div>`);
  }
  $('aux-list').innerHTML = entries.join('') || '<span class="muted">—</span>';
  $('aux-list').querySelectorAll<HTMLButtonElement>('[data-aux-select]').forEach(button => button.onclick = () => select(button.dataset.auxSelect!));
  $('aux-list').querySelectorAll<HTMLButtonElement>('[data-delete-line]').forEach(button => button.onclick = () => change(() => state.segments[button.dataset.deleteLine!] = null));
  $('aux-list').querySelectorAll<HTMLButtonElement>('[data-delete-point]').forEach(button => button.onclick = () => {
    const id = button.dataset.deletePoint!;
    change(() => {
      const old = resolvePixel(state, id);
      for (const [key, point] of Object.entries(state.points)) {
        if (point?.bind === id && old) state.points[key] = { pixel: [...old] };
      }
      state.points[id] = null;
      for (const [key, segment] of Object.entries(state.segments)) {
        if (segment?.start === id || segment?.end === id) state.segments[key] = null;
      }
    });
    selected = 'P'; render();
  });
}

const warningLabels: Record<string, string> = {
  neighborhood_clipped: t('clipped'), invalid_neighbors: t('invalidNeighbors'),
  center_depth_missing: t('noCenterDepth'), center_differs_from_median: t('differentMedian'),
  depth_dispersion: t('dispersion'), inverse_depth_nonplanarity: t('nonplanarity'),
  adjacent_depth_jump: t('depthJump'), possible_depth_layers: t('layers'),
  short_reference: t('shortReference'), very_short_axis: t('veryShortAxis'), short_axis: t('shortAxis'),
  segment_noncollinearity: t('segmentNoncollinear'), segment_missing_depth: t('segmentMissingDepth'),
  target_outside_image: t('targetOutside'), insufficient_plane_support: t('planeSupport'),
};
function renderDiagnostics() {
  const point = diagnostic?.points?.[selected];
  const quality = point?.quality;
  const allWarnings = diagnostic?.ruler?.warnings ?? quality?.warnings ?? [];
  const summary = !project || !depth ? t('waitingDepth')
    : selected === 'M' ? t('locatorDiagnostic')
    : !quality ? t('pointUnplaced', selected)
    : !point.xyz ? t('centerInvalid', selected)
    : allWarnings.length ? t('warningsCount', allWarnings.length)
    : t('centerValid', selected);
  $('diagnostic-summary').innerHTML = `<span class="status-dot ${allWarnings.length ? 'warning' : ''}"></span><span>${esc(summary)}</span>`;
  $('diagnostic-detail').hidden = !diagnosticOpen;
  if (!diagnosticOpen) return;
  if (!quality) { $('diagnostic-detail').innerHTML = '<span class="muted">—</span>'; return; }
  const matrix = quality.patch_depth as (number | null)[][];
  const center = quality.sample_pixel;
  const origin = quality.patch_origin;
  $('diagnostic-detail').innerHTML = `
    <div class="diagnostic-meta"><span>${esc(selected)} ${t('samplePixel', center.join(', '))}</span><span>${t('validDepthRate', (quality.valid_fraction * 100).toFixed(0))}</span></div>
    <div class="depth-matrix" style="grid-template-columns:repeat(${matrix[0].length},1fr)">${matrix.map((row, y) => row.map((z, x) => `<span class="${origin[0] + x === center[0] && origin[1] + y === center[1] ? 'center' : ''}">${z === null ? '—' : z.toFixed(2)}</span>`).join('')).join('')}</div>
    <dl class="depth-values"><dt>${t('centerZ')}</dt><dd>${quality.depth?.toFixed(4) ?? '—'}</dd><dt>${t('median')}</dt><dd>${quality.quantiles.median?.toFixed(4) ?? '—'}</dd><dt>${t('relativeMad')}</dt><dd>${quality.relative_mad?.toFixed(4) ?? '—'}</dd><dt>${t('inverseResidual')}</dt><dd>${quality.inverse_plane_residual?.toFixed(4) ?? '—'}</dd></dl>
    <div class="diagnostic-warnings">${allWarnings.map((warning: any) => `<div>${icon('triangle-alert')}<span>${esc(warning.control ? warning.control + ' · ' : '')}${esc(warningLabels[warning.code] ?? warning.code)}</span></div>`).join('')}</div>`;
}
function scheduleGeometry() {
  clearTimeout(geometryTimer);
  geometryTimer = setTimeout(async () => {
    if (!project || !depth) return;
    const id = project.id, snapshot = JSON.stringify(state);
    try {
      const result = await request(`/api/projects/${id}/geometry`, { method: 'POST', body: JSON.stringify({ state }) });
      if (project?.id === id && JSON.stringify(state) === snapshot) { diagnostic = result; renderDiagnostics(); refreshIcons(); }
    } catch (error) { if (project?.id === id) toast((error as Error).message); }
  }, 260);
}

async function refreshProjects() {
  const rows = await request<Project[]>('/api/projects');
  const value = project?.id ?? '';
  $('projects').innerHTML = `<option value="">${t('openProjectOption')}</option>${rows.map(row => `<option value="${row.id}">${esc(projectName(row.name))}</option>`).join('')}`;
  $<HTMLSelectElement>('projects').value = value;
}
async function openProject(data: Project) {
  const generation = ++loadGeneration;
  ++conditionGeneration;
  conditionEvents?.close(); conditionEvents = null;
  conditionJob = null; editJob = null; conditionStarting = false; conditionRestoring = true;
  agentEvents?.close(); agentEvents = null; agentJob = null;
  $<HTMLDialogElement>('conditions-dialog').close();
  $<HTMLDialogElement>('agent-dialog').close();
  project = data; state = { ...initialState(), ...data.state };
  updateConditionControls();
  depth = null; diagnostic = null; history = []; future = [];
  pending = []; loadingDepthFor = ''; selected = ['R0', 'R1', 'A', 'B'].find(id => !state.points[id]) ?? 'P';
  imageView.cancelIntent(); imageView.selectedIntent = '';
  imageView.tool = Object.keys(state.points).length ? 'select' : 'place';
  lineStart = null; currentRuler = null;
  image = new window.Image(); image.crossOrigin = 'anonymous';
  image.src = url(data.source_url);
  await image.decode();
  if (generation !== loadGeneration) return;
  imageView.project = data; imageView.image = image;
  imageView.fit();
  $('empty').hidden = true;
  for (const id of ['image-badge', 'tool-rail', 'zoom-tools']) $(id).hidden = false;
  $('image-size').textContent = `${data.width} × ${data.height}`;
  $('project-name').textContent = projectName(data.name);
  $('save-status').textContent = t('saved'); $('save-status').dataset.status = 'saved';
  const address = new URL(location.href);
  address.searchParams.set('project', data.id);
  window.history.replaceState(null, '', address);
  $<HTMLTextAreaElement>('agent-prompt').value = '';
  updateAgentControls();
  clearAgentTranscript();
  latestAgentFrame = null;
  $<HTMLImageElement>('agent-frame').removeAttribute('src');
  $('agent-empty').hidden = false; $('agent-frame-label').hidden = true;
  $('agent-result').hidden = true;
  $('agent-status').textContent = t('agentIdle');
  updateDepthStatus();
  if (data.depth_status === 'ready') await loadDepth();
  if (generation !== loadGeneration) return;
  try {
    const job = await request<Job | null>(`/api/projects/${data.id}/jobs/latest?kind=edit`);
    if (generation !== loadGeneration) return;
    if (job) connectConditions({ ...job, project_id: data.id });
  } catch (error) {
    if (generation === loadGeneration) toast((error as Error).message);
  } finally {
    if (generation === loadGeneration) { conditionRestoring = false; updateConditionControls(); }
  }
  if (generation !== loadGeneration) return;
  if (data.latest_agent_job_id) {
    try {
      const job = await request<Job>(`/api/jobs/${data.latest_agent_job_id}`);
      if (generation === loadGeneration) connectAgent({ ...job, project_id: data.id });
    } catch { /* A missing historical run must not prevent opening its source image. */ }
  }
  render(); refreshProjects().catch(() => {});
}
function updateDepthStatus() {
  if (!project) return;
  const ready = project.depth_status === 'ready';
  $('depth-progress').hidden = ready;
  $('depth-text').textContent = serverText(project.depth_message);
  $('depth-retry').hidden = project.depth_status !== 'failed';
  $('depth-progress').classList.toggle('failed', project.depth_status === 'failed');
  $('cloud-message').textContent = serverText(project.depth_message);
  $('cloud-message').hidden = ready && !!cloud;
  $('cloud-host').hidden = !ready;
}
async function loadDepth() {
  if (!project?.depth_url || loadingDepthFor === project.id) return;
  const data = project; loadingDepthFor = data.id;
  try {
    const response = await fetch(url(data.depth_url!));
    if (!response.ok) throw new Error(t('depthReadFailed'));
    const buffer = await response.arrayBuffer();
    if (project?.id !== data.id) return;
    if (buffer.byteLength !== data.width * data.height * 4) throw new Error(t('depthSizeMismatch'));
    depth = new Float32Array(buffer);
    if (cloud && image) { cloud.load(data, image, depth); $('point-count').textContent = t('pointCount', cloud.uv.length.toLocaleString()); }
    if (view !== 'image') ensureCloud();
    updateDepthStatus(); render(); updateAgentControls(); scheduleGeometry();
  } catch (error) { loadingDepthFor = ''; toast((error as Error).message); }
}

async function switchProject(id: string) {
  if (agentStarting || conditionStarting) {
    toast(t('agentBusy')); return;
  }
  await flush();
  if (pending.length || saving) { toast(t('unsaved')); return; }
  await openProject(await request<Project>(`/api/projects/${id}`));
}
async function upload(file: File) {
  if (agentStarting || conditionStarting) {
    toast(t('agentBusy')); return;
  }
  if (saving || pending.length) {
    await flush();
    if (saving || pending.length) { toast(t('waitForSaveProject')); return; }
  }
  const form = new FormData(); form.append('file', file);
  $<HTMLButtonElement>('upload-top').disabled = true;
  try { await openProject(await request('/api/projects', { method: 'POST', body: form })); }
  catch (error) { toast((error as Error).message); }
  finally { $<HTMLButtonElement>('upload-top').disabled = false; $<HTMLInputElement>('file').value = ''; }
}
$('upload-top').onclick = $('upload-center').onclick = () => $('file').click();
$<HTMLInputElement>('file').onchange = () => { const file = $<HTMLInputElement>('file').files?.[0]; if (file) upload(file); };
$<HTMLSelectElement>('projects').onchange = event => {
  const id = (event.target as HTMLSelectElement).value;
  if (id) switchProject(id).catch(error => toast(error.message));
};
let dropDepth = 0;
window.addEventListener('dragenter', event => { event.preventDefault(); dropDepth++; $('drop-target').hidden = false; });
window.addEventListener('dragover', event => event.preventDefault());
window.addEventListener('dragleave', event => { event.preventDefault(); if (--dropDepth <= 0) $('drop-target').hidden = true; });
window.addEventListener('drop', event => {
  event.preventDefault(); dropDepth = 0; $('drop-target').hidden = true;
  const file = event.dataTransfer?.files[0]; if (file) upload(file);
});

document.querySelectorAll<HTMLButtonElement>('button[data-view]').forEach(button => button.onclick = () => {
  view = button.dataset.view!;
  $('stage').dataset.view = view;
  document.querySelectorAll<HTMLButtonElement>('button[data-view]').forEach(item => {
    item.classList.toggle('active', item === button); item.setAttribute('aria-selected', String(item === button));
  });
  if (view !== 'image') ensureCloud();
  requestAnimationFrame(() => { imageView.resize(); imageView.fit(); });
});
function setTool(tool: string) {
  imageView.cancelIntent();
  if (tool === 'intent') imageView.showControls = true;
  $('visibility').classList.toggle('active', !imageView.showControls);
  imageView.tool = tool; lineStart = null; render();
}
document.querySelectorAll<HTMLButtonElement>('[data-tool]').forEach(button => button.onclick = () => setTool(button.dataset.tool!));
$('add-point').onclick = () => setTool('point');
$('add-line').onclick = () => setTool('line');
function drawIntent() {
  if (!project) { toast(t('uploadFirst')); return; }
  if (view === 'cloud') document.querySelector<HTMLButtonElement>('[data-view="image"]')!.click();
  setTool('intent');
}
$('add-intent').onclick = drawIntent;
$('agent-draw-intent').onclick = () => { $<HTMLDialogElement>('agent-dialog').close(); drawIntent(); };
$('fit').onclick = () => { imageView.fit(); cloud?.reset(); };
$('cloud-reset').onclick = () => cloud?.reset();
$('zoom-in').onclick = () => imageView.setZoom(imageView.zoom * 1.2);
$('zoom-out').onclick = () => imageView.setZoom(imageView.zoom / 1.2);
$('visibility').onclick = () => {
  imageView.showControls = !imageView.showControls;
  $('visibility').classList.toggle('active', !imageView.showControls); imageView.draw();
};
document.querySelectorAll<HTMLButtonElement>('[data-kind]').forEach(button => button.onclick = () => change(() => {
  if (state.companion && button.dataset.kind !== state.kind) {
    const other = structuredClone(state.companion);
    state.companion = { kind: state.kind, pixels: Object.fromEntries(['R0', 'R1', 'A', 'B', 'P']
      .map(id => [id, resolvePixel(state, id)!])), target_length_ratio_d: state.ratio, anchor_fraction: state.alpha };
    for (const id of ['R0', 'R1', 'A', 'B', 'P']) state.points[id] = { pixel: other.pixels[id] };
    state.kind = other.kind; state.ratio = other.target_length_ratio_d; state.alpha = other.anchor_fraction;
    return;
  }
  state.kind = button.dataset.kind as State['kind'];
  if (state.kind === 'move') state.alpha = 0;
}));
$('keep-single').onclick = () => {
  if (state.kind === 'resize' && state.coupling?.transport_resize) {
    toast(t('keepMove')); return;
  }
  change(() => { state.companion = null; state.coupling = null; });
};
$('clear-points').onclick = () => {
  change(() => {
    const retained = state.reference_locked
      ? Object.fromEntries(['R0', 'R1'].map(id => [id, resolvePixel(state, id)])) : {};
    for (const id of Object.keys(state.points)) {
      if (!state.reference_locked || !['R0', 'R1'].includes(id)) state.points[id] = null;
      else if (retained[id]) state.points[id] = { pixel: retained[id]! };
    }
    for (const id of Object.keys(state.segments)) state.segments[id] = null;
    state.companion = null; state.coupling = null;
  });
  select(state.reference_locked ? 'A' : 'R0', true);
};
$<HTMLInputElement>('snap').onchange = event => change(() => state.snap = (event.target as HTMLInputElement).checked);
$<HTMLInputElement>('lock-reference').onchange = event => change(() => state.reference_locked = (event.target as HTMLInputElement).checked);
$('detach').onclick = () => change(() => {
  const pixel = resolvePixel(state, selected); if (pixel) movePoint(state, selected, [...pixel]);
});
function setRatio(value: number, record = true) {
  if (!Number.isFinite(value) || value <= 0 || value > 10000) { toast(t('scaleBounds')); render(); return; }
  change(() => state.ratio = value, record);
}
let ratioChanged = false;
$<HTMLInputElement>('ratio').onfocus = () => { ratioChanged = false; };
$<HTMLInputElement>('ratio').oninput = event => {
  const value = (event.target as HTMLInputElement).valueAsNumber;
  if (!Number.isFinite(value) || value <= 0 || value > 10000) return;
  setRatio(value, !ratioChanged); ratioChanged = true;
};
$<HTMLInputElement>('ratio').onchange = event => {
  const input = event.target as HTMLInputElement, value = input.valueAsNumber;
  if (!Number.isFinite(value) || value <= 0 || value > 10000) {
    toast(t('scaleBounds')); input.value = String(state.ratio);
  }
};
$('ratio-minus').onclick = () => setRatio(Math.max(.001, Math.round((state.ratio - .05) * 1000) / 1000));
$('ratio-plus').onclick = () => setRatio(Math.min(10000, Math.round((state.ratio + .05) * 1000) / 1000));
$<HTMLInputElement>('alpha').addEventListener('pointerdown', () => { if (project) capture(); });
$<HTMLInputElement>('alpha').oninput = event => {
  change(() => state.alpha = Number((event.target as HTMLInputElement).value) / 100, false);
};
$<HTMLInputElement>('alpha').addEventListener('keydown', event => {
  if (['ArrowLeft', 'ArrowRight', 'Home', 'End', 'PageUp', 'PageDown'].includes(event.key) && project) capture();
});
$<HTMLInputElement>('alpha-number').onchange = event => {
  const value = Number((event.target as HTMLInputElement).value);
  if (!Number.isFinite(value) || value < 0 || value > 100) { toast(t('fractionBounds')); render(); return; }
  change(() => state.alpha = value / 100);
};
$<HTMLTextAreaElement>('prompt').oninput = event => {
  state.prompt = (event.target as HTMLTextAreaElement).value;
  queue([{ path: ['prompt'], value: state.prompt }]);
};
$<HTMLSelectElement>('agent-mode').onchange = () => change(() => {
  state.agent_mode = $<HTMLSelectElement>('agent-mode').value as State['agent_mode'];
});
$('diagnostic-toggle').onclick = () => {
  diagnosticOpen = !diagnosticOpen;
  $('diagnostic-toggle').innerHTML = `${diagnosticOpen ? t('collapse') : t('expand')} ${icon(diagnosticOpen ? 'chevron-up' : 'chevron-down')}`;
  renderDiagnostics(); refreshIcons();
};
function undo(redo = false) {
  const from = redo ? future : history, to = redo ? history : future;
  const value = from.pop(); if (!value) return;
  const before = structuredClone(state); to.push(before); state = value;
  queue(stateDiff(before, state)); render(); scheduleGeometry();
}
$('undo').onclick = () => undo();
$('redo').onclick = () => undo(true);
window.addEventListener('keydown', event => {
  if (event.isComposing || event.altKey || (event.target as HTMLElement).matches('input,textarea,select,[contenteditable="true"]') || document.querySelector('dialog[open]')) return;
  if ((event.ctrlKey || event.metaKey) && ['z', 'y'].includes(event.key.toLowerCase())) {
    event.preventDefault();
    if (!event.repeat) undo(event.key.toLowerCase() === 'y' || event.shiftKey);
  }
  if (event.key === 'Escape') setTool('select');
});
$('depth-retry').onclick = async () => {
  if (!project) return;
  try {
    await request(`/api/projects/${project.id}/depth/retry`, { method: 'POST' });
    project.depth_status = 'queued'; project.depth_message = t('retryingDepth'); updateDepthStatus();
  } catch (error) { toast((error as Error).message); }
};

function openConditions() {
  const dialog = $<HTMLDialogElement>('conditions-dialog');
  if (!dialog.open) dialog.showModal();
}
function updateConditionControls() {
  const running = jobRunning(editJob);
  $('edit-label').textContent = t(running ? 'editProgress' : 'generate');
  $<HTMLButtonElement>('edit').disabled = !project || conditionRestoring;
  $('edit-latest').hidden = !editJob || running;
  for (const id of ['conditions', 'export'])
    $<HTMLButtonElement>(id).disabled = conditionStarting || conditionRestoring;
  $('edit-stop').hidden = !jobRunning(conditionJob);
}
function showConditions(job: Job) {
  for (const [id, path] of [
    ['condition-source', job.source_url], ['condition-reference', job.reference_url],
    ['condition-resize', job.resize_reference_url], ['edit-output', job.result_url],
  ]) {
    const image = $<HTMLImageElement>(id!);
    if (!path) image.removeAttribute('src');
    else if (image.src !== url(path)) image.src = url(path);
  }
  $('resize-condition-figure').hidden = !job.resize_reference_url;
  $('condition-reference').previousElementSibling!.innerHTML = `<span>02</span>${job.input_roles?.[1] === 'move' ? t('moveField') : t('resizeSpan')}`;
  $('full-prompt').textContent = job.prompt_model_en || '';
  $('conditions-progress').textContent = serverText(job.message ?? job.status);
  const bundle = $<HTMLAnchorElement>('download-bundle');
  bundle.hidden = !job.bundle_url;
  if (job.bundle_url) { bundle.href = url(job.bundle_url); bundle.download = 'metric-conditions.zip'; }
  else bundle.removeAttribute('href');
  $('output-section').hidden = !job.result_url;
  const info = job.inference;
  $('inference-info').textContent = info
    ? `RulerEdit · GPU ${(info.physical_gpus ?? [info.physical_gpu]).join(', ')} · ${info.wall_seconds.toFixed(1)} s`
    : '';
  updateConditionControls();
}
function connectConditions(job: Job, download = false) {
  conditionEvents?.close(); conditionEvents = null;
  conditionJob = job;
  if (job.kind === 'edit') editJob = job;
  showConditions(job);
  if (!jobRunning(job)) return;
  const generation = conditionGeneration;
  const stream = new EventSource(url(`/api/jobs/${job.id}/events`));
  conditionEvents = stream;
  const current = () => conditionEvents === stream && generation === conditionGeneration
    && project?.id === job.project_id;
  const receive = (event: MessageEvent) => {
    if (!current()) return;
    conditionJob = { ...JSON.parse(event.data), project_id: job.project_id };
    if (conditionJob!.kind === 'edit') editJob = conditionJob;
    showConditions(conditionJob!);
    if (!jobRunning(conditionJob)) {
      stream.close(); conditionEvents = null;
      if (download && conditionJob!.status === 'completed' && conditionJob!.bundle_url)
        $('download-bundle').click();
    }
  };
  stream.addEventListener('snapshot', receive as EventListener);
  stream.addEventListener('closed', receive as EventListener);
  stream.onerror = () => { if (current()) $('conditions-progress').textContent = t('reconnecting'); };
}
async function buildConditions(invokeEdit = false, download = false) {
  if (conditionStarting || jobRunning(conditionJob)) { openConditions(); return; }
  if (!project || conditionRestoring) return;
  const projectId = project.id, generation = conditionGeneration;
  conditionStarting = true; updateConditionControls();
  try {
    // Reattach a task submitted in another tab or after a lost POST response.
    const latest = await request<Job | null>(`/api/projects/${projectId}/jobs/latest?kind=edit`);
    if (generation !== conditionGeneration) return;
    if (latest && jobRunning(latest)) {
      connectConditions({ ...latest, project_id: projectId }); openConditions(); return;
    }
    if (!depth || !currentRuler) { toast(t('geometryFirst')); return; }
    if (!resolvePixel(state, 'M')) { toast(t('placeLocator')); select('M', true); return; }
    if (!state.prompt.trim()) { toast(t('enterPrompt')); $('prompt').focus(); return; }
    conditionJob = null;
    showConditions({ status: 'queued', message: t('buildingConditions'),
      input_roles: state.companion ? ['source', 'move', 'resize'] : ['source', state.kind] } as Job);
    openConditions();
    const started = await request<Job>(`/api/projects/${projectId}/conditions`, {
      method: 'POST', body: JSON.stringify({ state, invoke_edit: invokeEdit }),
    });
    if (generation !== conditionGeneration) return;
    connectConditions({ ...started, project_id: projectId }, download);
    if (download && started.status === 'completed' && started.bundle_url) $('download-bundle').click();
  } catch (error) {
    if (generation === conditionGeneration) {
      $('conditions-progress').textContent = (error as Error).message;
      toast((error as Error).message);
    }
  } finally {
    if (generation === conditionGeneration) { conditionStarting = false; updateConditionControls(); }
  }
}
$('edit-stop').onclick = async () => {
  if (!conditionJob || !jobRunning(conditionJob)) return;
  const id = conditionJob.id, projectId = project?.id, generation = conditionGeneration;
  try {
    const job = await request<Job>(`/api/jobs/${id}/cancel`, { method: 'POST' });
    if (generation === conditionGeneration && conditionJob?.id === id)
      connectConditions({ ...job, project_id: projectId });
  } catch (error) { toast((error as Error).message); }
};
$('edit-latest').onclick = () => {
  if (editJob) { connectConditions(editJob); openConditions(); }
};
$('conditions').onclick = () => buildConditions();
$('export').onclick = () => buildConditions(false, true);
$('edit').onclick = () => buildConditions(true);
$('conditions-close').onclick = () => $<HTMLDialogElement>('conditions-dialog').close();

const toolNames: Record<string, string> = {
  measure_points: t('measurePoints'), measure_relation: t('measureRelation'), calculate: t('calculate'),
  inspect_region: t('inspectRegion'), set_reference: t('setReference'), preview_edit: t('previewRuler'),
  write_file: t('writeFile'), read_file: t('readFile'), run_python: t('runPython'),
  list_files: t('listFiles'), remove_edit: t('removeEdit'), submit_plan: t('submitPlan'),
  ask_user: t('followupTitle'), run_bash: t('runBash'),
};
let latestAgentFrame: { url: string; label: string } | null = null;
const pendingAgentTools: { name: string; row: HTMLElement }[] = [];
function clearAgentTranscript() {
  $('agent-events').replaceChildren($('agent-thinking'), $('agent-result'));
  pendingAgentTools.length = 0;
  setAgentThinking(false);
  $('agent-jump').hidden = true;
}
function insertAgentRow(row: HTMLElement, order: number) {
  row.dataset.order = String(order);
  const next = Array.from($('agent-events').children).find(child =>
    child instanceof HTMLElement && Number(child.dataset.order) > order);
  $('agent-events').insertBefore(row, next ?? $('agent-thinking'));
}
function setChatMessage(row: HTMLElement, text: string, user: boolean) {
  row.className = `agent-event message ${user ? 'user' : 'assistant'}`;
  row.setAttribute('aria-label', t(user ? 'you' : 'agent'));
  row.innerHTML = `<span class="agent-message-author">${t(user ? 'you' : 'agent')}</span><p>${esc(text)}</p>`;
}
function syncAgentHistory() {
  const restore = (item: AgentMessage, key: string, user: boolean, order?: number) => {
    const timeline = $('agent-events');
    let row = timeline.querySelector<HTMLElement>(`[data-history="${key}"]`);
    const eventRow = item.event_id === undefined ? null
      : timeline.querySelector<HTMLElement>(`[data-event-id="${item.event_id}"]`);
    if (row && eventRow && row !== eventRow) eventRow.remove();
    row ??= eventRow;
    if (!row) row = document.createElement('div');
    row.dataset.history = key;
    if (item.event_id !== undefined) row.dataset.eventId = String(item.event_id);
    if (item.turn !== undefined) row.dataset.turn = String(item.turn);
    setChatMessage(row, item.text, user);
    insertAgentRow(row, order ?? item.event_id ?? (item.before_event_id ?? 0) - .25);
  };
  if (agentJob?.agent_instruction) restore({ text: agentJob.agent_instruction }, 'request', true, -1);
  agentJob?.agent_replies?.forEach((item, index) => restore(item, `reply-${index}`, true));
  agentJob?.agent_messages?.forEach((item, index) => restore(item, `assistant-${index}`, false));
}
function setAgentThinking(active: boolean, text = t('thinking')) {
  $('agent-thinking').hidden = !active;
  $('agent-thinking').querySelector('span')!.textContent = text;
}
function scrollAgentBottom() {
  $('agent-events').scrollTop = $('agent-events').scrollHeight;
  $('agent-jump').hidden = true;
}
function updateAgentScrollState() {
  const timeline = $('agent-events');
  $('agent-jump').hidden = timeline.scrollTop + timeline.clientHeight >= timeline.scrollHeight - 60;
}
$('agent-jump').onclick = scrollAgentBottom;
$('agent-jump').hidden = true;
$('agent-events').onscroll = updateAgentScrollState;
function followAgentAppend(sticky: boolean) {
  requestAnimationFrame(() => { if (sticky) scrollAgentBottom(); else updateAgentScrollState(); });
}
function showAgentFrame(frame: { url: string; label: string }) {
  $<HTMLImageElement>('agent-frame').src = url(frame.url);
  $('agent-empty').hidden = true; $('agent-frame-label').hidden = false;
  $('agent-frame-label').textContent = frame.label;
}
$<HTMLInputElement>('agent-follow').onchange = () => {
  if ($<HTMLInputElement>('agent-follow').checked && latestAgentFrame) showAgentFrame(latestAgentFrame);
};
function addAgentEvent(item: any) {
  const timeline = $('agent-events');
  const sticky = timeline.scrollTop + timeline.clientHeight >= timeline.scrollHeight - 60;
  if (item.kind === 'request') {
    setAgentThinking(true);
    followAgentAppend(sticky);
    return;
  }
  if (item.kind === 'status' || item.kind === 'done') return;
  if (item.id !== undefined && timeline.querySelector(`[data-event-id="${item.id}"]`)) return;
  // A trajectory snapshot can arrive before its corresponding SSE message.
  const recovered = item.kind === 'message' && item.role !== 'user' && item.turn !== undefined
    ? timeline.querySelector<HTMLElement>(`.assistant[data-turn="${item.turn}"]`) : null;
  if (recovered) {
    recovered.dataset.eventId = String(item.id);
    setChatMessage(recovered, item.text, false);
    insertAgentRow(recovered, item.id);
    followAgentAppend(sticky);
    return;
  }
  const row = document.createElement('div');
  row.className = `agent-event ${item.kind}`;
  if (item.id !== undefined) row.dataset.eventId = String(item.id);
  if (item.kind === 'tool_call') {
    setAgentThinking(false);
    let args: Record<string, any> = {};
    try { args = JSON.parse(item.arguments); } catch { /* Keep malformed arguments visible in details. */ }
    const detail = item.name === 'inspect_region' ? t('region', args.bounds?.join(', ') ?? '')
      : item.name === 'preview_edit' ? `${args.kind === 'move' ? t('move') : t('resize')} · ${args.description ?? args.object_id ?? ''}`
      : item.name === 'measure_points' ? t('measuredCount', args.points?.length ?? 0)
      : item.name === 'measure_relation' ? (args.axis_start ? t('projectedDistance') : t('pointDistance'))
      : item.name === 'set_reference' ? 'R0 / R1'
      : item.name === 'calculate' ? `${args.id ?? ''} = ${args.expression ?? ''}`
      : ['read_file', 'write_file', 'run_python'].includes(item.name) ? args.path ?? ''
      : args.id ?? '';
    row.innerHTML = `<details class="agent-tool"><summary><span class="agent-tool-icon">${icon('wrench')}</span><span class="agent-tool-label"><strong>${esc(toolNames[item.name] ?? item.name)}</strong><span class="agent-tool-context">${esc(detail)}</span></span><span class="agent-tool-status">${t('executing')}</span>${icon('chevron-right')}</summary><div class="agent-tool-content"><span class="tool-name">${esc(item.name)}</span><div class="agent-tool-arguments"><span>${t('arguments')}</span><pre>${esc(item.arguments)}</pre></div></div></details><div class="agent-tool-frames"></div>`;
    pendingAgentTools.push({ name: item.name, row });
    row.querySelector('details')!.ontoggle = updateAgentScrollState;
  } else if (item.kind === 'tool_result') {
    const index = pendingAgentTools.findIndex(tool => tool.name === item.name);
    let target = index >= 0 ? pendingAgentTools.splice(index, 1)[0].row : undefined;
    if (!target) {
      addAgentEvent({ ...item, kind: 'tool_call', arguments: JSON.stringify(item.arguments ?? {}) });
      target = pendingAgentTools.pop()!.row;
    }
    target.classList.add('tool_result');
    const ok = item.ok && item.result?.execution_ok !== false;
    target.classList.toggle('failed', !ok);
    target.querySelector('.agent-tool-icon')!.innerHTML = icon(ok ? 'check' : 'triangle-alert');
    target.querySelector('.agent-tool-status')!.textContent = ok ? t('done') : t('failed');
    const content = target.querySelector('.agent-tool-content')!;
    const result = document.createElement('div');
    result.innerHTML = `<span>${t('result')}</span><pre>${esc(JSON.stringify(item.result ?? item.error_details ?? item.error, null, 2))}</pre>`;
    content.append(result);
    if (item.error) {
      const error = document.createElement('p'); error.textContent = serverText(item.error); target.append(error);
    }
    const frames = item.frames?.length ? item.frames : item.frame_url ? [{ url: item.frame_url, kind: 'overview' }] : [];
    for (const [index, observation] of frames.entries()) {
      const frame = { url: observation.url, label: `${toolNames[item.name] ?? item.name} · ${t('revision', item.revision)} · ${observation.kind === 'detail' ? t('detail') : t('overview')}` };
      if (index === 0) {
        latestAgentFrame = frame;
        if ($<HTMLInputElement>('agent-follow').checked) showAgentFrame(frame);
      }
      const replay = document.createElement('button');
      replay.className = 'text-button event-frame';
      replay.innerHTML = `${icon('image')}${observation.kind === 'detail' ? t('viewDetail') : t('viewFrame')}`;
      replay.onclick = () => { $<HTMLInputElement>('agent-follow').checked = false; showAgentFrame(frame); };
      target.querySelector('.agent-tool-frames')!.append(replay);
    }
    refreshIcons();
    setAgentThinking(!!agentJob && ['queued', 'running'].includes(agentJob.status));
    followAgentAppend(sticky);
    return;
  } else {
    if (item.kind === 'error') setAgentThinking(false);
    if (item.kind === 'message') setChatMessage(row, item.text ?? '', item.role === 'user');
    else row.innerHTML = `<p>${esc(serverText(item.text))}</p>`;
  }
  insertAgentRow(row, item.id ?? Number.MAX_SAFE_INTEGER); refreshIcons();
  followAgentAppend(sticky);
}
function showAgentPlans() {
  const plans = agentJob?.status === 'completed' ? agentJob.editable_controls : undefined;
  $('agent-result').hidden = !plans || !Object.keys(plans).length;
  if (!plans) return;
  $('agent-summary').textContent = t('rulerReady');
  $('agent-edit-select').innerHTML = Object.entries(plans).map(([id, plan]) =>
    `<option value="${esc(id)}">${esc(plan.object_id)} · ${plan.companion ? t('moveResize') : t(plan.kind)}</option>`).join('');
  showAgentPlanDetails();
}
function showAgentPlanDetails() {
  const plan = agentJob?.editable_controls?.[$<HTMLSelectElement>('agent-edit-select').value];
  if (!plan) return;
  const displayedPrompt = agentPromptForDisplay(plan, state.prompt ?? agentJob?.agent_instruction ?? '');
  $<HTMLTextAreaElement>('agent-edit-prompt').value = displayedPrompt;
  $('agent-plan-details').innerHTML = `<div class="agent-plan-metrics"><span>${t('scale')} <b>${plan.target_length_ratio_d.toFixed(4)}</b></span><span>${t('anchorFraction')} <b>${(plan.anchor_fraction * 100).toFixed(1)}%</b></span></div>
    ${plan.companion ? `<p>${esc(plan.coupling?.description)}</p><div class="agent-plan-metrics"><span>${t(plan.companion.kind)} <b>${plan.companion.target_length_ratio_d.toFixed(4)} d</b></span></div>` : ''}
    <details><summary>${t('planDetails', plan.edit_prompt ? '' : t('legacyPrompt'))}</summary><p>${esc(agentJob?.message ?? '')}</p><pre>${esc(JSON.stringify({ ...plan.pixels, ...(plan.M ? { M: plan.M } : {}), ...(plan.companion ? { companion: plan.companion } : {}) }, null, 2))}</pre></details>`;
}
$('agent-edit-select').onchange = showAgentPlanDetails;
function updateAgentControls() {
  const running = !!agentJob && ['queued', 'running'].includes(agentJob.status);
  const waiting = agentJob?.status === 'needs_input';
  const busy = agentStarting || running;
  if (waiting) $('agent-status').textContent = t('followupTitle');
  $('agent-followup').hidden = !waiting;
  $('agent-question').textContent = waiting ? agentJob?.agent_question ?? '' : '';
  const options = waiting ? agentJob?.agent_options ?? [] : [];
  const choices = $('agent-options');
  if (choices.dataset.question !== (agentJob?.question_id ?? '') || choices.childElementCount !== options.length) {
    choices.dataset.question = agentJob?.question_id ?? '';
    choices.replaceChildren(...options.map(option => {
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'secondary agent-option'; button.textContent = option;
      button.onclick = () => { void sendAgentReply(option); };
      return button;
    }));
  }
  choices.hidden = !options.length;
  const prompt = $<HTMLTextAreaElement>('agent-prompt');
  const label = t(waiting ? 'followupReply' : 'agentRequest');
  $('agent-prompt-label').textContent = label;
  prompt.setAttribute('aria-label', label);
  prompt.placeholder = t(waiting ? (options.length ? 'followupOther' : 'followupReply') : 'agentPlaceholder');
  choices.querySelectorAll<HTMLButtonElement>('button').forEach(button => { button.disabled = busy; });
  $('agent-start').hidden = waiting;
  $('agent-resume').hidden = !waiting;
  $<HTMLButtonElement>('agent-resume').disabled = busy || !waiting;
  $<HTMLButtonElement>('agent-start').disabled = busy || !project || !depth;
  $<HTMLButtonElement>('agent-stop').disabled = agentStarting || !(running || waiting);
  $<HTMLButtonElement>('agent-apply').disabled = busy;
  prompt.disabled = agentStarting;
  $<HTMLSelectElement>('agent-mode').disabled = busy || waiting;
  $<HTMLButtonElement>('agent-draw-intent').disabled = busy || waiting;
  $<HTMLInputElement>('agent-preserve').disabled = busy || waiting || !!state.companion || !currentRuler;
  if (state.companion || !currentRuler) $<HTMLInputElement>('agent-preserve').checked = false;
  const lock = $<HTMLInputElement>('agent-lock');
  const hasReference = !!resolvePixel(state, 'R0') && !!resolvePixel(state, 'R1');
  if (!hasReference) lock.checked = false;
  if (state.reference_locked && hasReference) lock.checked = true;
  lock.disabled = busy || waiting || !hasReference || state.reference_locked;
}
function connectAgent(job: Job) {
  agentEvents?.close();
  agentJob = job;
  const id = job.id;
  let last = -1;
  clearAgentTranscript();
  syncAgentHistory();
  latestAgentFrame = null;
  $('agent-status').textContent = job.status === 'completed' ? t('submitted') : serverText(job.message ?? t('running'));
  $('agent-model').textContent = job.agent_model ?? '';
  if (job.agent_mode) $<HTMLSelectElement>('agent-mode').value = job.agent_mode;
  updateAgentControls();
  showAgentPlans();
  setAgentThinking(['queued', 'running'].includes(job.status));
  const stream = new EventSource(url(`/api/jobs/${id}/events`));
  agentEvents = stream;
  stream.onmessage = event => {
    if (agentJob?.id !== id || agentEvents !== stream) return;
    const item = JSON.parse(event.data);
    if (item.id <= last) return;
    last = item.id;
    addAgentEvent(item);
    if (item.kind === 'request') $('agent-status').textContent = t('thinking');
    else if (item.kind === 'tool_call') $('agent-status').textContent = toolNames[item.name] ?? item.name;
  };
  stream.addEventListener('closed', (event: MessageEvent) => {
    stream.close();
    if (agentJob?.id !== id || agentEvents !== stream) return;
    const timeline = $('agent-events');
    const atBottom = timeline.scrollTop + timeline.clientHeight >= timeline.scrollHeight - 60;
    agentJob = { ...JSON.parse(event.data), project_id: job.project_id };
    syncAgentHistory();
    $('agent-status').textContent = agentJob!.status === 'completed' ? t('submitted') : serverText(agentJob!.message ?? agentJob!.status);
    updateAgentControls();
    showAgentPlans();
    setAgentThinking(false);
    followAgentAppend(atBottom);
  });
  stream.onerror = () => { if (agentJob?.id === id && agentEvents === stream) $('agent-status').textContent = t('reconnecting'); };
}
function openAgent() {
  if (!agentJob && !providerSettings.configured) { void openApiSettings(); return; }
  const dialog = $<HTMLDialogElement>('agent-dialog');
  if (!dialog.open) {
    dialog.showModal(); requestAnimationFrame(scrollAgentBottom);
  }
  if (project && !$<HTMLImageElement>('agent-frame').src) $<HTMLImageElement>('agent-frame').src = url(project.source_url);
  updateAgentControls();
}
$('agent-open').onclick = $('agent-compose').onclick = openAgent;
$('agent-close').onclick = () => $<HTMLDialogElement>('agent-dialog').close();
$('agent-resume').onclick = () => {
  const reply = $<HTMLTextAreaElement>('agent-prompt').value.trim();
  if (!reply) { $('agent-prompt').focus(); return; }
  void sendAgentReply(reply);
};
async function sendAgentReply(reply: string) {
  if (agentStarting || !project || agentJob?.project_id !== project.id || agentJob.status !== 'needs_input') return;
  const projectId = project.id;
  const jobId = agentJob.id;
  agentStarting = true; updateAgentControls();
  try {
    const job = await request<Job>(`/api/projects/${projectId}/agent/${jobId}/resume`, {
      method: 'POST', body: JSON.stringify({ reply, question_id: agentJob.question_id }),
    });
    if (project?.id !== projectId || agentJob?.id !== jobId) return;
    $<HTMLTextAreaElement>('agent-prompt').value = '';
    connectAgent({ ...job, project_id: projectId });
  } catch (error) { toast((error as Error).message); }
  finally { agentStarting = false; updateAgentControls(); }
}
$('agent-system-open').onclick = async () => {
  $<HTMLDialogElement>('agent-system-dialog').showModal();
  $('agent-system-content').textContent = t('loading');
  try {
    const prompt = await request('/api/agent/system-prompt');
    $('agent-system-content').textContent = prompt.combined;
  } catch (error) { $('agent-system-content').textContent = (error as Error).message; }
};
$('agent-system-close').onclick = () => $<HTMLDialogElement>('agent-system-dialog').close();
$('agent-start').onclick = async () => {
  if (!providerSettings.configured) { await openApiSettings(); return; }
  if (agentStarting || (agentJob && ['queued', 'running', 'needs_input'].includes(agentJob.status))) return;
  if (!project || !depth) { toast(t('depthFirst')); return; }
  const instruction = $<HTMLTextAreaElement>('agent-prompt').value.trim();
  if (!instruction) { $('agent-prompt').focus(); return; }
  agentStarting = true;
  updateAgentControls();
  try {
    const projectId = project.id;
    const job = await request<Job>(`/api/projects/${projectId}/agent`, {
      method: 'POST', body: JSON.stringify({
        instruction, lock_reference: $<HTMLInputElement>('agent-lock').checked, state,
        mode: $<HTMLSelectElement>('agent-mode').value,
        preserve_current: $<HTMLInputElement>('agent-preserve').checked,
        locale,
      }),
    });
    if (project?.id !== projectId) return;
    project.latest_agent_job_id = job.id;
    $<HTMLTextAreaElement>('agent-prompt').value = '';
    $<HTMLInputElement>('agent-follow').checked = true;
    $<HTMLImageElement>('agent-frame').src = url(project.source_url);
    $('agent-empty').hidden = false; $('agent-frame-label').hidden = true;
    connectAgent({ ...job, project_id: projectId });
  } catch (error) { toast((error as Error).message); updateAgentControls(); }
  finally { agentStarting = false; updateAgentControls(); }
};
$('agent-stop').onclick = async () => {
  if (!agentJob || agentStarting) return;
  const jobId = agentJob.id;
  const projectId = agentJob.project_id;
  try {
    const job = await request<Job>(`/api/jobs/${jobId}/cancel`, { method: 'POST' });
    if (agentJob?.id === jobId) connectAgent({ ...job, project_id: projectId });
  }
  catch (error) { toast((error as Error).message); }
};
$('agent-apply').onclick = async () => {
  if (!project || agentJob?.project_id !== project.id) { toast(t('planSourceMismatch')); return; }
  const id = $<HTMLSelectElement>('agent-edit-select').value;
  const plan = agentJob?.editable_controls?.[id];
  if (!plan) return;
  const editPrompt = $<HTMLTextAreaElement>('agent-edit-prompt').value.trim();
  if (!editPrompt) { $('agent-edit-prompt').focus(); toast(t('fillPrompt')); return; }
  $<HTMLButtonElement>('agent-apply').disabled = true;
  try {
    await flush();
    if (saving || pending.length) throw new Error(t('waitForSaveApply'));
    const doc = await request(`/api/projects/${project.id}/agent/${agentJob!.id}/apply`, {
      method: 'POST', body: JSON.stringify({ edit_id: id, expected_revision: project.revision, edit_prompt: editPrompt }),
    });
    capture();
    state = { ...initialState(), ...doc.data };
    project.revision = doc.revision; project.state = doc.data;
    selected = 'P'; imageView.tool = 'select';
    render(); scheduleGeometry();
    toast(t('rulerApplied'));
    $<HTMLDialogElement>('agent-dialog').close();
  } catch (error) { toast((error as Error).message); }
  finally { $<HTMLButtonElement>('agent-apply').disabled = false; }
};

setInterval(async () => {
  if (!project || saving || pending.length) return;
  const id = project.id;
  try {
    const remote = await request<Project>(`/api/projects/${id}`);
    if (project?.id !== id || saving || pending.length) return;
    const different = remote.revision > project.revision;
    project = { ...remote, revision: Math.max(remote.revision, project.revision) };
    imageView.project = project;
    updateDepthStatus();
    if (remote.depth_status === 'ready' && !depth) await loadDepth();
    if (different) { state = { ...initialState(), ...remote.state }; render(); scheduleGeometry(); }
  } catch { $('save-status').textContent = t('connectionLost'); $('save-status').dataset.status = 'offline'; }
}, 2500);
window.addEventListener('beforeunload', event => {
  if (pending.length || saving) { event.preventDefault(); event.returnValue = ''; }
});

$<HTMLButtonElement>('locale').onclick = async () => {
  if (conditionStarting) { toast(t('jobBusy')); return; }
  const button = $<HTMLButtonElement>('locale');
  button.disabled = true;
  try {
    await flush();
    if (saving || pending.length || agentStarting) { toast(t('unsaved')); return; }
    localStorage.setItem(localeKey, locale === 'en' ? 'zh' : 'en');
    location.reload();
  } catch { toast(t('localeStorage')); }
  finally { button.disabled = false; }
};

type ProviderSettings = { configured: boolean; key_configured: boolean; base_url: string; model: string };
let providerSettings: ProviderSettings = { configured: false, key_configured: false, base_url: '', model: 'gpt-6-astra' };
function showProviderSettings(value: ProviderSettings) {
  providerSettings = value;
  $<HTMLInputElement>('api-key').value = '';
  $<HTMLInputElement>('api-key').required = !value.key_configured;
  $<HTMLInputElement>('api-base').value = value.base_url;
  $<HTMLInputElement>('api-model').value = value.model;
  $('api-key-status').textContent = t(value.key_configured ? 'apiKeyKept' : 'apiKeyNeeded');
  $('agent-model').textContent = value.configured ? value.model : t('agentUnavailable');
}
async function openApiSettings() {
  $('api-settings-error').textContent = '';
  const dialog = $<HTMLDialogElement>('api-settings-dialog');
  try { showProviderSettings(await request('/api/agent/settings')); }
  catch {
    showProviderSettings(providerSettings);
    $('api-settings-error').textContent = t('apiUnavailable');
  }
  if (!dialog.open) dialog.showModal();
}
$('api-settings-open').onclick = () => { void openApiSettings(); };
$('api-settings-close').onclick = $('api-settings-cancel').onclick = () => $<HTMLDialogElement>('api-settings-dialog').close();
$<HTMLDialogElement>('api-settings-dialog').addEventListener('close', () => { $<HTMLInputElement>('api-key').value = ''; });
$<HTMLFormElement>('api-settings-form').onsubmit = async event => {
  event.preventDefault();
  $<HTMLButtonElement>('api-settings-save').disabled = true;
  try {
    const value = await request<ProviderSettings>('/api/agent/settings', {
      method: 'POST', body: JSON.stringify({
        key: $<HTMLInputElement>('api-key').value,
        base_url: $<HTMLInputElement>('api-base').value.trim(),
        model: $<HTMLInputElement>('api-model').value.trim(),
      }),
    });
    showProviderSettings(value);
    $<HTMLDialogElement>('api-settings-dialog').close();
  } catch { $('api-settings-error').textContent = t('apiInvalid'); }
  finally { $<HTMLButtonElement>('api-settings-save').disabled = false; }
};
$('api-settings-clear').onclick = async () => {
  try {
    showProviderSettings(await request('/api/agent/settings', { method: 'DELETE' }));
    $('api-settings-error').textContent = '';
  } catch { $('api-settings-error').textContent = t('apiUnavailable'); }
};

render();
request<ProviderSettings>('/api/agent/settings').then(value => {
  showProviderSettings(value);
  if (!value.configured && !new URLSearchParams(location.search).has('project')) void openApiSettings();
}).catch(() => toast(t('apiUnavailable')));
request('/api/health').then(result => {
  $('agent-model').textContent = result.agent_available ? result.agent_service.model : t('agentUnavailable');
  $('edit-status').textContent = result.edit_service
    ? `${serverText(result.edit_service.model)} · ${result.edit_service.status === 'ready' ? t('gpuReady', (result.edit_service.physical_gpus ?? [result.edit_service.physical_gpu]).join(', ')) : t('inferenceOffline')}`
    : result.edit_configured ? t('adapterReady') : t('editUnavailable');
}).catch(() => toast(t('apiUnavailable')));
refreshProjects().catch(() => {});
const openingId = new URLSearchParams(location.search).get('project');
async function restoreProject() {
  if (openingId) await switchProject(openingId);
}
restoreProject().catch(error => toast(error.message));
