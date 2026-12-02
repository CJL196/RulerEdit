export type XY = [number, number];
export type XYZ = [number, number, number];
export type Point = { pixel: XY; bind?: string | null };
export type Segment = { start: string; end: string };
export type IntentSegment = { pixels: [XY, XY]; label: string; kind: 'resize' | 'move' };
export type RulerControls = {
  kind: 'move' | 'resize'; pixels: Record<string, XY>;
  target_length_ratio_d: number; anchor_fraction: number;
};
export type Coupling = {
  type: 'final_extent' | 'translated_span'; source_start: XY; source_end: XY;
  transport_resize: boolean; description: string;
};
export type State = {
  points: Record<string, Point | null>;
  segments: Record<string, Segment | null>;
  intent_segments: Record<string, IntentSegment | null>;
  kind: 'resize' | 'move';
  ratio: number;
  alpha: number;
  prompt: string;
  reference_locked: boolean;
  snap: boolean;
  companion: RulerControls | null;
  coupling: Coupling | null;
  agent_mode: 'auto' | 'move' | 'resize' | 'move_resize';
};
export type Project = {
  id: string;
  name: string;
  width: number;
  height: number;
  depth_status: 'queued' | 'running' | 'ready' | 'failed';
  depth_message: string;
  source_url: string;
  depth_url?: string;
  intrinsics?: number[][];
  frame?: Record<string, unknown>;
  created_at: string;
  state: Partial<State>;
  revision: number;
  native_size?: number[];
  latest_agent_job_id?: string;
  latest_edit_job_id?: string;
};
export type Ruler = {
  xyz: Record<string, XYZ>;
  endpoints: [XYZ, XYZ];
  pixels: [XY, XY];
  referenceLength: number;
  length: number;
  direction: XYZ;
};
export type Change = { path: string[]; value: unknown };
export type AgentMessage = { text: string; event_id?: number; before_event_id?: number; turn?: number };
export type Job = {
  id: string;
  project_id?: string;
  kind: string;
  status: string;
  message?: string;
  agent_instruction?: string;
  agent_replies?: AgentMessage[];
  agent_messages?: AgentMessage[];
  agent_question?: string;
  agent_options?: string[];
  question_id?: string;
  agent_model?: string;
  agent_reference?: { R0: XY; R1: XY } | null;
  agent_mode?: State['agent_mode'];
  agent_preserved_ruler?: RulerControls | null;
  result_url?: string;
  bundle_url?: string;
  source_url?: string;
  reference_url?: string;
  resize_reference_url?: string;
  input_roles?: string[];
  prompt_model_en?: string;
  instruction_en?: string;
  model_canvas?: { model_size: number[]; source_size: number[] };
  edit_progress?: { stage?: string; step?: number; steps?: number; message?: string };
  inference?: {
    lora: string; physical_gpu: number; physical_gpus?: number[];
    wall_seconds: number; peak_reserved_mib: number;
  };
  editable_controls?: Record<string, {
    object_id: string; kind: 'move' | 'resize'; pixels: Record<string, XY>;
    target_length_ratio_d: number; anchor_fraction: number;
    reference_locked: boolean; M?: XY;
    edit_prompt?: string;
    edit_prompt_en?: string;
    companion?: RulerControls;
    coupling?: Coupling;
  }>;
};
export const ROLES = ['R0', 'R1', 'A', 'B', 'P', 'M'];
export const COLORS: Record<string, string> = {
  R0: '#2fd9d0', R1: '#2fd9d0', A: '#ed83bc', B: '#ed83bc',
  P: '#f4be4d', M: '#2080ff',
};
export const initialState = (): State => ({
  points: {}, segments: {}, intent_segments: {}, kind: 'resize', ratio: 1, alpha: 0,
  prompt: '', reference_locked: false, snap: true,
  companion: null, coupling: null, agent_mode: 'auto',
});
