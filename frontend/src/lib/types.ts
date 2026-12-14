export interface HardwareProfile {
  selected_backend: string;
  torch_device: string;
  device_name: string;
  kernel_mode: string;
  torch_available: boolean;
  cuda_available: boolean;
  triton_available: boolean;
  mps_available: boolean;
  xpu_available: boolean;
  openvino_available: boolean;
  openvino_devices: string[];
  vram_total_mb: number | null;
  cpu_count: number;
  available_backends: string[];
  notes: string[];
}

export interface ShowcaseItem {
  file: string;
  pair_id: string;
  tag: string;
  outcome_hint?: string;
  title: string;
}

export interface PerturbationItem {
  id: string;
  label: string;
}

export interface MetaResponse {
  mode: string;
  hardware: HardwareProfile;
  gpu: string;
  kernel_mode: string;
  checkpoint_shas: Record<string, string | null>;
  det_sha12: string;
  cap_sha12: string;
  sample_count: number;
  test_pair_count: number;
  showcase: ShowcaseItem[];
  perturbations: PerturbationItem[];
  operational_scope: {
    gsd_meters: number;
    tile_size_px: number;
    tile_footprint_m2: number;
    in_scope_classes: string[];
    deferred_out_of_ontology: string[];
    small_change_advisory_px: number;
    small_change_advisory_m2: number;
    summary: string;
  };
}

export interface StatusResponse {
  status: string;
  mode: string;
  framework: string;
  hardware: HardwareProfile;
  loaded_models: Record<string, unknown>;
  checkpoint_shas: Record<string, string | null>;
  checkpoints_present: Record<string, boolean>;
  sample_count: number;
  levir_test_count: number;
  samples_source: string;
  active_capabilities: string[];
  uptime_sec: number;
  audit_entry_count: number;
  reason?: string;
}

export interface ClaimDecision {
  outcome: "accept" | "reject" | "defer";
  probabilities: {
    accept: number;
    reject: number;
    defer: number;
  };
  route_reason: string;
  vlm_triggered: boolean;
  reason_codes?: string[];
}

export interface ClaimItem {
  plain_explanation?: string;
  claim_id: string;
  source_span: string;
  object: string | null;
  action: string | null;
  location: string | null;
  quantity: string | number | null;
  bbox: number[];
  mask_only_decision: string;
  decision: ClaimDecision;
  triggers: string[];
  mask_summary: {
    any_change_pixels?: number;
    class_change_pixels?: number;
    road_pixels?: number;
    building_pixels?: number;
  };
  witness: {
    visible_change: boolean | null;
    confidence?: number;
    state_transition?: string;
    observations?: string[];
    pmr: number;
    lab_delta: number;
    rectilinearity: number;
    ssim_score?: number;
    structural_edge_change?: number;
    crop_mean_diff?: number;
    quality_flags?: string[];
    visibility_flags?: string[];
  };
  crop_t1_b64: string;
  crop_t2_b64: string;
}

export interface AdvisoryItem {
  code: string;
  severity: "info" | "warning" | "caution";
  title: string;
  message: string;
}

export interface AnalyzeResponse {
  pair_id: string;
  source_file: string | null;
  mode: string;
  perturbation: string;
  generated_caption: string;
  verified_description: string;
  overall_outcome: "accept" | "reject" | "defer";
  telemetry: {
    device: string;
    device_name: string;
    gpu: string;
    kernel_mode: string;
    stage_a_ms: number;
    stage_b_ms: number;
    stage_c_ms: number;
    stage_d_ms: number;
    det_ms: number;
    cap_ms: number;
    hyb_ms: number;
    total_ms: number;
    road_px: number;
    bldg_px: number;
    changed_px: number;
    changed_m2: number;
    changed_pct: number;
    gsd_m: number;
    det_sha12: string;
    cap_sha12: string;
  };
  images: {
    t1_b64: string;
    t2_b64: string;
    mask_b64: string;
    overlay_b64: string;
    overlay_rgba_b64?: string;
  };
  claims: ClaimItem[];
  operational_advisories: AdvisoryItem[];
  ground_truth: null | {
    mask_b64: string;
    overlay_b64: string;
    metrics: {
      change_miou: number;
      binary_f1: number;
      road_iou: number | null;
      bldg_iou: number | null;
      gt_road_px: number;
      gt_bldg_px: number;
    };
    reference_captions: string[];
  };
}

export interface ReviewEntry {
  claim_id?: string;
  claim_text?: string;
  id: number;
  ts: string;
  pair_id: string;
  reviewer: string;
  model_verdict: string;
  human_action: string;
  notes: string;
  mode?: string;
  perturbation?: string;
}
