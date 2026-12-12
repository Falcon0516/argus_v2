export type EventKind =
  | "threat"
  | "search_match"
  | "identity_sighting"
  | "system"
  | "suppressed";

export type EventSeverity = "info" | "warning" | "critical";

export interface ArgusEvent {
  id: string;
  ts: string;
  camera_id: string;
  kind: EventKind;
  type: string;
  severity: EventSeverity;
  confidence: number;
  description: string;
  model: string;
  evidence: {
    frame: string | null;
    crop: string | null;
  };
  bbox: [number, number, number, number] | null;
  investigation_id: string | null;
  track_id: string | null;
  vlm: {
    stage: number;
    model: string;
    latency_ms: number;
    key_index: number;
  };
  count?: number;
}

export interface CameraStatus {
  id: string;
  name: string;
  url: string;
  connected: boolean;
  error: string | null;
  fps: number;
  person_count: number;
  vehicle_count: number;
  active_models: string[];
  description: string;
}

export interface PoolModelEntry {
  name: string;
  kind: string;
  severity: string;
  stateful: boolean;
  loaded: boolean;
  status: "loaded" | "ready";
}

export interface KeyStat {
  key_index: number;
  masked_key: string;
  pool: string;
  status: "healthy" | "cooldown" | "dead";
  calls_1m: number;
  cooldown_remaining_s: number;
  tokens_today: number;
  fails: number;
  dead: boolean;
  dead_reason: string | null;
  remaining_requests: number | null;
  remaining_tokens: number | null;
}

export interface RouterPoolStats {
  pool: string;
  size: number;
  healthy: number;
  cooldown: number;
  dead: number;
  calls_1m: number;
  total_calls: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  keys: KeyStat[];
}

export interface VLMStats {
  mock: boolean;
  primary_model: string;
  fallback_model: string;
  active_model: string;
  parser_model: string;
  fallback_active: boolean;
  fallback_reason: string | null;
  placeholder_keys_remaining: number;
  calls_per_min: number;
  total_calls: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  router_pool: RouterPoolStats;
  verify_pool: RouterPoolStats;
  keys: KeyStat[];
}

export interface ParsedTarget {
  kind: "vehicle" | "person" | "object";
  color: string | null;
  type: string | null;
  clothing: string | null;
  plate: string | null;
  extra: string | null;
}

export interface InvestigationSummary {
  id: string;
  created: string;
  status: "active" | "stopped";
  query_text: string;
  parsed_targets: {
    targets: ParsedTarget[];
    needs_face_match: boolean;
  };
  reference_images: string[];
  match_count?: number;
}

export interface IdentitySighting {
  ts: string;
  last_ts?: string;
  camera_id: string;
  confidence: number;
  evidence?: {
    frame: string | null;
    crop: string | null;
  };
  crop?: string | null;
  frame?: string | null;
}

export interface IdentityRecord {
  identity_id: string;
  investigation_id: string | null;
  label: string;
  first_seen: string;
  last_seen: string;
  last_camera: string;
  sightings: IdentitySighting[];
}

export interface InvestigationDetail extends InvestigationSummary {
  matches: ArgusEvent[];
  identities: IdentityRecord[];
}

export interface SystemSnapshot {
  ts: string;
  uptime_s: number;
  mock: boolean;
  fallback_active: boolean;
  fallback_reason: string | null;
  active_model: string;
  cameras: CameraStatus[];
  pool: {
    max_loaded: number;
    loaded_count: number;
    loaded_keys: string[];
    loaded: Record<string, string[]>;
    ready_count: number;
    spawned_total: number;
    evicted_total: number;
    models: PoolModelEntry[];
  };
  memory: {
    process_rss_mb: number;
    total_mb: number;
    used_mb: number;
    free_mb: number;
    pressure: string;
    device: string;
  };
  vlm: VLMStats;
  active_investigation: InvestigationSummary | null;
}

export function getApiBase(): string {
  if (process.env.NEXT_PUBLIC_API_BASE) {
    return process.env.NEXT_PUBLIC_API_BASE.replace(/\/+$/, "");
  }
  if (typeof window !== "undefined") {
    return `${window.location.protocol}//${window.location.hostname}:8000`;
  }
  return "http://localhost:8000";
}

export function getWsBase(): string {
  const api = getApiBase();
  return api.replace(/^http/, "ws");
}

export function resolveEvidenceUrl(path: string | null | undefined): string | null {
  if (!path) return null;
  if (path.startsWith("http://") || path.startsWith("https://") || path.startsWith("data:")) {
    return path;
  }
  const base = getApiBase();
  return `${base}${path.startsWith("/") ? "" : "/"}${path}`;
}

export function formatTimeShort(iso: string): string {
  try {
    const d = new Date(iso);
    return d.toLocaleTimeString([], {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return iso;
  }
}
