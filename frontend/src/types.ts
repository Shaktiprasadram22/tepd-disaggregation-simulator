export type Architecture = 'monolithic' | 'pd' | 'tepd';
export type ArrivalPattern = 'poisson' | 'steady' | 'burst';
export type RoutingPolicy = 'cache_aware' | 'round_robin';
export type StageName = 'tokenizer' | 'encoder' | 'prefill' | 'decode';
export type SweepParameter =
  | 'image_share'
  | 'cache_hit_share'
  | 'arrival_gap_ms'
  | 'requests';

export interface PoolOverrides {
  tokenizer: number | null;
  encoder: number | null;
  prefill: number | null;
  decode: number | null;
}

export interface RunConfig {
  requests: number;
  seed: number;
  image_share: number;
  cache_hit_share: number;
  arrival_gap_ms: number;
  arrival_pattern: ArrivalPattern;
  routing_policy: RoutingPolicy;
  chunked_prefill: boolean;
  continuous_batching: boolean;
  autoscaling: boolean;
  architectures: Architecture[];
  pool_overrides: PoolOverrides;
}

export interface CacheStats {
  l1_hit_tokens: number;
  l2_hit_tokens: number;
  l3_hit_tokens: number;
  recomputed_tokens: number;
  hit_rate: number;
}

export interface StageStats {
  workers: number;
  utilisation: number;
  avg_queue_depth: number;
  max_queue_depth: number;
  busy_ms: number;
}

/** Monolithic / PD results omit the `encoder` stage, hence Partial. */
export type StageMap = Partial<Record<StageName, StageStats>>;

export interface ScaleEvent {
  t_ms: number;
  stage: string;
  workers: number;
}

export interface TimeSeriesStagePoint {
  queue_depth: number;
  utilisation: number;
}

export interface TimeSeriesPoint {
  t_ms: number;
  stages: Partial<Record<StageName, TimeSeriesStagePoint>>;
}

export interface ArchitectureResult {
  architecture: Architecture;
  requests: number;
  ttft_p50_ms: number;
  ttft_p95_ms: number;
  ttft_p99_ms: number;
  total_p50_ms: number;
  total_p95_ms: number;
  prompt_tokens_per_sec: number;
  requests_per_sec: number;
  makespan_ms: number;
  cost_units: number;
  skipped_encodes: number;
  stale_retries: number;
  cache: CacheStats;
  stages: StageMap;
  scale_events: ScaleEvent[];
  time_series: TimeSeriesPoint[];
}

export interface RunResponse {
  id: number;
  created_at: string;
  config: RunConfig;
  results: ArchitectureResult[];
}

export interface RunSummary {
  id: number;
  created_at: string;
  config: Partial<RunConfig> & Record<string, unknown>;
  headline?: Record<string, number | undefined>;
}

export interface RunListResponse {
  runs: RunSummary[];
}

export interface SweepPoint {
  value: number;
  results: ArchitectureResult[];
}

export interface SweepResponse {
  parameter: SweepParameter;
  points: SweepPoint[];
}

export const DEFAULT_CONFIG: RunConfig = {
  requests: 300,
  seed: 7,
  image_share: 0.45,
  cache_hit_share: 0.35,
  arrival_gap_ms: 12,
  arrival_pattern: 'poisson',
  routing_policy: 'cache_aware',
  chunked_prefill: true,
  continuous_batching: true,
  autoscaling: false,
  architectures: ['monolithic', 'pd', 'tepd'],
  pool_overrides: { tokenizer: null, encoder: null, prefill: null, decode: null },
};

export const ARCHITECTURE_LABELS: Record<Architecture, string> = {
  monolithic: 'Monolithic',
  pd: 'PD (prefill/decode)',
  tepd: 'TEPD',
};

export const ARCHITECTURE_COLORS: Record<Architecture, string> = {
  monolithic: '#f0a35e',
  pd: '#5eb1f0',
  tepd: '#3fd68f',
};

export const STAGE_LABELS: Record<StageName, string> = {
  tokenizer: 'Tokenizer',
  encoder: 'Encoder',
  prefill: 'Prefill',
  decode: 'Decode',
};

export const STAGE_COLORS: Record<StageName, string> = {
  tokenizer: '#b78bf7',
  encoder: '#f76fb1',
  prefill: '#5eb1f0',
  decode: '#3fd68f',
};

export const STAGE_ORDER: StageName[] = ['tokenizer', 'encoder', 'prefill', 'decode'];
export const ARCHITECTURE_ORDER: Architecture[] = ['monolithic', 'pd', 'tepd'];
