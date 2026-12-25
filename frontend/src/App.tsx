import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createRun, exportUrl, getRun, listRuns, runSweep } from './api';
import { GroupedBarChart, LineChart, StackedHorizontalBars } from './charts';
import type {
  Architecture,
  ArchitectureResult,
  RunConfig,
  RunResponse,
  RunSummary,
  StageName,
  SweepParameter,
  SweepResponse,
} from './types';
import {
  ARCHITECTURE_COLORS,
  ARCHITECTURE_LABELS,
  ARCHITECTURE_ORDER,
  DEFAULT_CONFIG,
  STAGE_COLORS,
  STAGE_LABELS,
  STAGE_ORDER,
} from './types';

const fmtMs = (v: number) =>
  v >= 1000 ? `${Math.round(v).toLocaleString()} ms` : `${v.toFixed(1)} ms`;
const fmtInt = (v: number) => Math.round(v).toLocaleString();
const fmtPct = (v: number) => `${(v * 100).toFixed(1)}%`;
const fmtDate = (iso: string) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
};

type PoolText = Record<StageName, string>;
const emptyPoolText = (): PoolText => ({
  tokenizer: '',
  encoder: '',
  prefill: '',
  decode: '',
});

function poolTextFromConfig(cfg: RunConfig): PoolText {
  const out = emptyPoolText();
  for (const s of STAGE_ORDER) {
    const v = cfg.pool_overrides?.[s];
    out[s] = v === null || v === undefined ? '' : String(v);
  }
  return out;
}

function sortResults(results: ArchitectureResult[]): ArchitectureResult[] {
  return [...results].sort(
    (a, b) =>
      ARCHITECTURE_ORDER.indexOf(a.architecture) -
      ARCHITECTURE_ORDER.indexOf(b.architecture),
  );
}

export default function App() {
  const [config, setConfig] = useState<RunConfig>(DEFAULT_CONFIG);
  const [poolText, setPoolText] = useState<PoolText>(emptyPoolText);
  const [run, setRun] = useState<RunResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<RunSummary[]>([]);
  const [loadingRunId, setLoadingRunId] = useState<number | null>(null);
  const [queueArch, setQueueArch] = useState<Architecture>('tepd');

  const [sweepParam, setSweepParam] = useState<SweepParameter>('image_share');
  const [sweepValues, setSweepValues] = useState('0.1, 0.3, 0.5, 0.7, 0.9');
  const [sweep, setSweep] = useState<SweepResponse | null>(null);
  const [sweepRunning, setSweepRunning] = useState(false);
  const [sweepError, setSweepError] = useState<string | null>(null);

  const startedRef = useRef(false);

  const refreshHistory = useCallback(async () => {
    try {
      const data = await listRuns();
      setHistory(Array.isArray(data.runs) ? data.runs : []);
    } catch {
      // History is secondary; the main error banner covers backend outages.
    }
  }, []);

  const buildConfig = useCallback((): RunConfig | null => {
    const overrides = { ...config.pool_overrides };
    for (const s of STAGE_ORDER) {
      const raw = poolText[s].trim();
      if (raw === '') {
        overrides[s] = null;
      } else {
        const n = Number(raw);
        if (!Number.isInteger(n) || n < 1) {
          setError(`Pool override for ${STAGE_LABELS[s]} must be a positive whole number, or blank for the default.`);
          return null;
        }
        overrides[s] = n;
      }
    }
    if (config.architectures.length === 0) {
      setError('Select at least one architecture to compare.');
      return null;
    }
    if (!Number.isFinite(config.requests) || config.requests < 1) {
      setError('Requests must be at least 1.');
      return null;
    }
    return { ...config, pool_overrides: overrides };
  }, [config, poolText]);

  const doRun = useCallback(
    async (cfg: RunConfig) => {
      setRunning(true);
      setError(null);
      try {
        const result = await createRun(cfg);
        setRun(result);
        if (result.results.length > 0) {
          const preferred = result.results.some((r) => r.architecture === 'tepd')
            ? 'tepd'
            : result.results[0].architecture;
          setQueueArch(preferred);
        }
        void refreshHistory();
      } catch (e) {
        setError(e instanceof Error ? e.message : 'The run failed unexpectedly.');
      } finally {
        setRunning(false);
      }
    },
    [refreshHistory],
  );

  // Run a default comparison on first load so the dashboard isn't empty.
  useEffect(() => {
    if (startedRef.current) return;
    startedRef.current = true;
    void doRun(DEFAULT_CONFIG);
    void refreshHistory();
  }, [doRun, refreshHistory]);

  const handleRun = () => {
    const cfg = buildConfig();
    if (cfg) void doRun(cfg);
  };

  const handleLoadRun = async (id: number) => {
    setLoadingRunId(id);
    setError(null);
    try {
      const loaded = await getRun(id);
      setRun(loaded);
      const merged: RunConfig = {
        ...DEFAULT_CONFIG,
        ...loaded.config,
        pool_overrides: {
          ...DEFAULT_CONFIG.pool_overrides,
          ...(loaded.config?.pool_overrides ?? {}),
        },
      };
      setConfig(merged);
      setPoolText(poolTextFromConfig(merged));
      if (loaded.results.length > 0) {
        setQueueArch(
          loaded.results.some((r) => r.architecture === 'tepd')
            ? 'tepd'
            : loaded.results[0].architecture,
        );
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : `Could not load run #${id}.`);
    } finally {
      setLoadingRunId(null);
    }
  };

  const handleSweep = async () => {
    const cfg = buildConfig();
    if (!cfg) return;
    const values = sweepValues
      .split(',')
      .map((s) => s.trim())
      .filter((s) => s !== '')
      .map(Number);
    if (values.length === 0 || values.some((v) => !Number.isFinite(v))) {
      setSweepError('Enter comma-separated numbers, e.g. 0.1, 0.3, 0.5');
      return;
    }
    setSweepRunning(true);
    setSweepError(null);
    try {
      setSweep(await runSweep(cfg, sweepParam, values));
    } catch (e) {
      setSweepError(e instanceof Error ? e.message : 'The sweep failed unexpectedly.');
    } finally {
      setSweepRunning(false);
    }
  };

  const results = useMemo(() => (run ? sortResults(run.results) : []), [run]);
  const bestTtft = useMemo(
    () =>
      results.length
        ? results.reduce((a, b) => (b.ttft_p95_ms < a.ttft_p95_ms ? b : a))
        : null,
    [results],
  );
  const queueResult =
    results.find((r) => r.architecture === queueArch) ?? results[0] ?? null;

  const patch = (p: Partial<RunConfig>) => setConfig((c) => ({ ...c, ...p }));
  const toggleArch = (arch: Architecture) =>
    setConfig((c) => ({
      ...c,
      architectures: c.architectures.includes(arch)
        ? c.architectures.filter((a) => a !== arch)
        : ARCHITECTURE_ORDER.filter(
            (a) => a === arch || c.architectures.includes(a),
          ),
    }));

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>TEPD Disaggregation Simulator</h1>
          <p className="subtitle">
            Compare monolithic, PD and TEPD (tokenize → encode → prefill → decode)
            LLM serving under the same workload — splitting tokenization and image
            encoding into their own autoscaling pools so they stop blocking prefill.
          </p>
        </div>
        <a
          className="article-link"
          href="https://blog.cloudflare.com/tepd-disaggregation"
          target="_blank"
          rel="noreferrer"
        >
          Cloudflare: TEPD disaggregation ↗
        </a>
      </header>

      {error && (
        <div className="banner banner-error" role="alert">
          <span>{error}</span>
          <button type="button" className="btn btn-small" onClick={handleRun} disabled={running}>
            {running ? 'Retrying…' : 'Retry'}
          </button>
        </div>
      )}

      <section className="panel">
        <h2>Workload</h2>
        <div className="form-grid">
          <label className="field">
            <span>Requests</span>
            <input type="number" min={1} max={100000} step={10} value={config.requests}
              onChange={(e) => patch({ requests: Number(e.target.value) })} />
          </label>
          <label className="field">
            <span>Seed</span>
            <input type="number" step={1} value={config.seed}
              onChange={(e) => patch({ seed: Number(e.target.value) })} />
          </label>
          <label className="field">
            <span>Arrival gap (ms)</span>
            <input type="number" min={0} step={1} value={config.arrival_gap_ms}
              onChange={(e) => patch({ arrival_gap_ms: Number(e.target.value) })} />
          </label>
          <label className="field">
            <span>Arrival pattern</span>
            <select value={config.arrival_pattern}
              onChange={(e) => patch({ arrival_pattern: e.target.value as RunConfig['arrival_pattern'] })}>
              <option value="poisson">Poisson</option>
              <option value="steady">Steady</option>
              <option value="burst">Burst</option>
            </select>
          </label>
          <label className="field">
            <span>Routing policy</span>
            <select value={config.routing_policy}
              onChange={(e) => patch({ routing_policy: e.target.value as RunConfig['routing_policy'] })}>
              <option value="cache_aware">Cache-aware</option>
              <option value="round_robin">Round-robin</option>
            </select>
          </label>
          <label className="field">
            <span>Image share — {fmtPct(config.image_share)}</span>
            <input type="range" min={0} max={1} step={0.05} value={config.image_share}
              onChange={(e) => patch({ image_share: Number(e.target.value) })} />
            <small>Share of requests carrying an image to encode.</small>
          </label>
          <label className="field">
            <span>Cache-hit share — {fmtPct(config.cache_hit_share)}</span>
            <input type="range" min={0} max={1} step={0.05} value={config.cache_hit_share}
              onChange={(e) => patch({ cache_hit_share: Number(e.target.value) })} />
            <small>Share of prompt tokens served from the KV cache.</small>
          </label>
        </div>

        <div className="form-row">
          <fieldset className="group">
            <legend>Architectures</legend>
            {ARCHITECTURE_ORDER.map((arch) => (
              <label key={arch} className="check">
                <input type="checkbox" checked={config.architectures.includes(arch)}
                  onChange={() => toggleArch(arch)} />
                <span className="legend-swatch" style={{ background: ARCHITECTURE_COLORS[arch] }} />
                {ARCHITECTURE_LABELS[arch]}
              </label>
            ))}
          </fieldset>

          <fieldset className="group">
            <legend>Serving features</legend>
            <Toggle label="Chunked prefill" checked={config.chunked_prefill}
              onChange={(v) => patch({ chunked_prefill: v })} />
            <Toggle label="Continuous batching" checked={config.continuous_batching}
              onChange={(v) => patch({ continuous_batching: v })} />
            <Toggle label="Autoscaling" checked={config.autoscaling}
              onChange={(v) => patch({ autoscaling: v })} />
          </fieldset>

          <fieldset className="group">
            <legend>Pool size overrides (blank = default)</legend>
            <div className="pool-grid">
              {STAGE_ORDER.map((stage) => (
                <label key={stage} className="field field-compact">
                  <span>{STAGE_LABELS[stage]}</span>
                  <input type="number" min={1} step={1} placeholder="default"
                    value={poolText[stage]}
                    onChange={(e) =>
                      setPoolText((p) => ({ ...p, [stage]: e.target.value }))
                    } />
                </label>
              ))}
            </div>
          </fieldset>
        </div>

        <div className="actions">
          <button type="button" className="btn btn-primary" onClick={handleRun} disabled={running}>
            {running ? 'Running simulation…' : 'Run comparison'}
          </button>
          {run && (
            <span className="run-meta">
              Showing run #{run.id} · {fmtDate(run.created_at)} ·{' '}
              <a href={exportUrl(run.id, 'json')} download>Export JSON</a>
              {' · '}
              <a href={exportUrl(run.id, 'csv')} download>Export CSV</a>
            </span>
          )}
        </div>
      </section>

      {running && !run && (
        <section className="panel panel-empty">Running the default comparison…</section>
      )}

      {results.length > 0 && (
        <>
          <section className="cards">
            {results.map((r) => (
              <article key={r.architecture} className="card"
                style={{ borderTopColor: ARCHITECTURE_COLORS[r.architecture] }}>
                <header>
                  <h3 style={{ color: ARCHITECTURE_COLORS[r.architecture] }}>
                    {ARCHITECTURE_LABELS[r.architecture]}
                  </h3>
                  {bestTtft?.architecture === r.architecture && results.length > 1 && (
                    <span className="badge">Fastest TTFT p95</span>
                  )}
                </header>
                <dl className="metrics">
                  <Metric label="TTFT p50" value={fmtMs(r.ttft_p50_ms)} />
                  <Metric label="TTFT p95" value={fmtMs(r.ttft_p95_ms)} />
                  <Metric label="TTFT p99" value={fmtMs(r.ttft_p99_ms)} />
                  <Metric label="Total p50" value={fmtMs(r.total_p50_ms)} />
                  <Metric label="Total p95" value={fmtMs(r.total_p95_ms)} />
                  <Metric label="Prompt tok/s" value={fmtInt(r.prompt_tokens_per_sec)} />
                  <Metric label="Requests/s" value={r.requests_per_sec.toFixed(1)} />
                  <Metric label="Makespan" value={fmtMs(r.makespan_ms)} />
                  <Metric label="Cost units" value={r.cost_units.toFixed(1)} />
                  <Metric label="Cache hit rate" value={fmtPct(r.cache.hit_rate)} />
                  <Metric label="Skipped encodes" value={fmtInt(r.skipped_encodes)} />
                  <Metric label="Stale retries" value={fmtInt(r.stale_retries)} />
                </dl>
                {r.scale_events.length > 0 && (
                  <p className="scale-events">
                    Scale events:{' '}
                    {r.scale_events
                      .map((e) => `${e.stage} → ${e.workers} workers @ ${fmtMs(e.t_ms)}`)
                      .join('; ')}
                  </p>
                )}
              </article>
            ))}
          </section>

          <div className="chart-grid">
            <section className="panel">
              <h2>Time to first token by architecture</h2>
              <GroupedBarChart
                categories={['p50', 'p95', 'p99']}
                series={results.map((r) => ({
                  label: ARCHITECTURE_LABELS[r.architecture],
                  color: ARCHITECTURE_COLORS[r.architecture],
                  values: [r.ttft_p50_ms, r.ttft_p95_ms, r.ttft_p99_ms],
                }))}
                yLabel="TTFT (ms)"
                formatValue={(v) => fmtInt(v)}
              />
            </section>

            <section className="panel">
              <h2>Stage utilisation</h2>
              <GroupedBarChart
                categories={STAGE_ORDER.map((s) => STAGE_LABELS[s])}
                series={results.map((r) => ({
                  label: ARCHITECTURE_LABELS[r.architecture],
                  color: ARCHITECTURE_COLORS[r.architecture],
                  values: STAGE_ORDER.map((s) => {
                    const st = r.stages[s];
                    return st ? st.utilisation * 100 : null;
                  }),
                }))}
                yLabel="Utilisation (%)"
                formatValue={(v) => `${v.toFixed(0)}%`}
                yMax={100}
              />
              <p className="hint">
                Monolithic and PD have no separate encoder pool — encoding runs
                inline with prefill.
              </p>
            </section>
          </div>

          <section className="panel">
            <div className="panel-head">
              <h2>Queue depth over time</h2>
              <div className="segmented" role="group" aria-label="Architecture">
                {results.map((r) => (
                  <button key={r.architecture} type="button"
                    className={queueResult?.architecture === r.architecture ? 'active' : ''}
                    onClick={() => setQueueArch(r.architecture)}>
                    {ARCHITECTURE_LABELS[r.architecture]}
                  </button>
                ))}
              </div>
            </div>
            {queueResult && (
              <LineChart
                series={STAGE_ORDER.filter((s) => queueResult.stages[s]).map((s) => ({
                  label: STAGE_LABELS[s],
                  color: STAGE_COLORS[s],
                  points: queueResult.time_series
                    .filter((p) => p.stages[s])
                    .map((p) => ({ x: p.t_ms, y: p.stages[s]!.queue_depth })),
                }))}
                xLabel="Time (ms)"
                yLabel="Queue depth"
                formatX={(v) => fmtInt(v)}
                formatY={(v) => v.toFixed(0)}
              />
            )}
          </section>

          <div className="chart-grid">
            <section className="panel">
              <h2>KV cache tiers (prompt tokens)</h2>
              <StackedHorizontalBars
                rows={results.map((r) => ({
                  label: ARCHITECTURE_LABELS[r.architecture],
                  color: ARCHITECTURE_COLORS[r.architecture],
                  segments: [
                    { label: 'L1 hit', color: '#3fd68f', value: r.cache.l1_hit_tokens },
                    { label: 'L2 hit', color: '#5eb1f0', value: r.cache.l2_hit_tokens },
                    { label: 'L3 hit', color: '#b78bf7', value: r.cache.l3_hit_tokens },
                    { label: 'Recomputed', color: '#475569', value: r.cache.recomputed_tokens },
                  ],
                }))}
              />
              <table className="table">
                <thead>
                  <tr>
                    <th>Architecture</th><th>L1</th><th>L2</th><th>L3</th>
                    <th>Recomputed</th><th>Hit rate</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map((r) => (
                    <tr key={r.architecture}>
                      <td style={{ color: ARCHITECTURE_COLORS[r.architecture] }}>
                        {ARCHITECTURE_LABELS[r.architecture]}
                      </td>
                      <td>{fmtInt(r.cache.l1_hit_tokens)}</td>
                      <td>{fmtInt(r.cache.l2_hit_tokens)}</td>
                      <td>{fmtInt(r.cache.l3_hit_tokens)}</td>
                      <td>{fmtInt(r.cache.recomputed_tokens)}</td>
                      <td>{fmtPct(r.cache.hit_rate)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>

            <section className="panel">
              <h2>Stage pools</h2>
              <table className="table">
                <thead>
                  <tr>
                    <th>Architecture</th><th>Stage</th><th>Workers</th>
                    <th>Util.</th><th>Avg queue</th><th>Max queue</th><th>Busy</th>
                  </tr>
                </thead>
                <tbody>
                  {results.flatMap((r) =>
                    STAGE_ORDER.filter((s) => r.stages[s]).map((s) => {
                      const st = r.stages[s]!;
                      return (
                        <tr key={`${r.architecture}-${s}`}>
                          <td style={{ color: ARCHITECTURE_COLORS[r.architecture] }}>
                            {ARCHITECTURE_LABELS[r.architecture]}
                          </td>
                          <td>{STAGE_LABELS[s]}</td>
                          <td>{st.workers}</td>
                          <td>{fmtPct(st.utilisation)}</td>
                          <td>{st.avg_queue_depth.toFixed(2)}</td>
                          <td>{st.max_queue_depth}</td>
                          <td>{fmtMs(st.busy_ms)}</td>
                        </tr>
                      );
                    }),
                  )}
                </tbody>
              </table>
            </section>
          </div>
        </>
      )}

      <section className="panel">
        <h2>Parameter sweep</h2>
        <p className="hint">
          Re-runs the current workload while varying one parameter, to see where
          each architecture starts to break down.
        </p>
        <div className="sweep-form">
          <label className="field">
            <span>Parameter</span>
            <select value={sweepParam}
              onChange={(e) => setSweepParam(e.target.value as SweepParameter)}>
              <option value="image_share">Image share</option>
              <option value="cache_hit_share">Cache-hit share</option>
              <option value="arrival_gap_ms">Arrival gap (ms)</option>
              <option value="requests">Requests</option>
            </select>
          </label>
          <label className="field field-grow">
            <span>Values (comma-separated)</span>
            <input type="text" value={sweepValues}
              onChange={(e) => setSweepValues(e.target.value)}
              placeholder="0.1, 0.3, 0.5, 0.7, 0.9" />
          </label>
          <button type="button" className="btn" onClick={handleSweep} disabled={sweepRunning}>
            {sweepRunning ? 'Sweeping…' : 'Run sweep'}
          </button>
        </div>
        {sweepError && <div className="banner banner-error" role="alert">{sweepError}</div>}
        {sweep && sweep.points.length > 0 && (
          <LineChart
            series={ARCHITECTURE_ORDER.map((arch) => ({
              label: ARCHITECTURE_LABELS[arch],
              color: ARCHITECTURE_COLORS[arch],
              points: sweep.points
                .map((p) => {
                  const r = p.results.find((x) => x.architecture === arch);
                  return r ? { x: p.value, y: r.ttft_p95_ms } : null;
                })
                .filter((p): p is { x: number; y: number } => p !== null)
                .sort((a, b) => a.x - b.x),
            })).filter((s) => s.points.length > 0)}
            xLabel={sweep.parameter}
            yLabel="TTFT p95 (ms)"
            formatX={(v) => (Number.isInteger(v) ? String(v) : v.toFixed(2))}
            formatY={(v) => fmtInt(v)}
          />
        )}
      </section>

      <section className="panel">
        <h2>Run history</h2>
        {history.length === 0 ? (
          <p className="hint">No previous runs yet — completed comparisons will appear here.</p>
        ) : (
          <ul className="history">
            {history.map((h) => {
              const headline = h.headline ?? {};
              const tepd = headline.tepd_ttft_p95_ms;
              const pd = headline.pd_ttft_p95_ms;
              const mono = headline.monolithic_ttft_p95_ms;
              return (
                <li key={h.id}>
                  <button type="button" className="history-item"
                    onClick={() => void handleLoadRun(h.id)}
                    disabled={loadingRunId === h.id}>
                    <span className="history-id">#{h.id}</span>
                    <span className="history-date">{fmtDate(h.created_at)}</span>
                    <span className="history-config">
                      {typeof h.config?.requests === 'number'
                        ? `${h.config.requests} requests`
                        : ''}
                      {typeof h.config?.image_share === 'number'
                        ? ` · ${fmtPct(h.config.image_share)} images`
                        : ''}
                      {typeof h.config?.arrival_pattern === 'string'
                        ? ` · ${h.config.arrival_pattern}`
                        : ''}
                    </span>
                    <span className="history-headline">
                      {typeof mono === 'number' && <>Mono p95 {fmtMs(mono)} </>}
                      {typeof pd === 'number' && <>· PD p95 {fmtMs(pd)} </>}
                      {typeof tepd === 'number' && <>· TEPD p95 {fmtMs(tepd)}</>}
                    </span>
                    {run?.id === h.id && <span className="badge">Viewing</span>}
                    {loadingRunId === h.id && <span className="hint">Loading…</span>}
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <footer className="footer">
        Discrete-event simulation of the architecture described in Cloudflare's
        TEPD article — numbers are model estimates for comparing designs, not
        production measurements.
      </footer>
    </div>
  );
}

function Toggle({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={checked}
        onChange={(e) => onChange(e.target.checked)} />
      <span className="toggle-track" aria-hidden="true" />
      {label}
    </label>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric">
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}
