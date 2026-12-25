import type {
  RunConfig,
  RunListResponse,
  RunResponse,
  SweepParameter,
  SweepResponse,
} from './types';

async function parseError(res: Response): Promise<string> {
  let detail = '';
  try {
    const body: unknown = await res.json();
    if (body && typeof body === 'object') {
      const b = body as Record<string, unknown>;
      if (typeof b.detail === 'string') detail = b.detail;
      else if (Array.isArray(b.detail)) {
        detail = b.detail
          .map((d) =>
            d && typeof d === 'object' && 'msg' in d
              ? String((d as Record<string, unknown>).msg)
              : JSON.stringify(d),
          )
          .join('; ');
      } else if (typeof b.message === 'string') detail = b.message;
    }
  } catch {
    // Non-JSON error body; fall through to status text.
  }
  return detail
    ? `Request failed (${res.status}): ${detail}`
    : `Request failed (${res.status} ${res.statusText})`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      headers: { 'Content-Type': 'application/json' },
      ...init,
    });
  } catch {
    throw new Error(
      'Could not reach the simulator backend. Is it running on port 8000?',
    );
  }
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as T;
}

export function checkHealth(): Promise<{ status: string }> {
  return request('/api/health');
}

export function createRun(config: RunConfig): Promise<RunResponse> {
  return request('/api/runs', {
    method: 'POST',
    body: JSON.stringify(config),
  });
}

export function listRuns(): Promise<RunListResponse> {
  return request('/api/runs');
}

export function getRun(id: number): Promise<RunResponse> {
  return request(`/api/runs/${id}`);
}

export function runSweep(
  config: RunConfig,
  parameter: SweepParameter,
  values: number[],
): Promise<SweepResponse> {
  return request('/api/sweeps', {
    method: 'POST',
    body: JSON.stringify({ config, parameter, values }),
  });
}

export function exportUrl(id: number, format: 'json' | 'csv'): string {
  return `/api/runs/${id}/export?format=${format}`;
}
