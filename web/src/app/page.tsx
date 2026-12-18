'use client';

import { useCallback, useEffect, useState } from 'react';

interface Hypothesis {
  id: number;
  title: string;
  statement: string;
  null_hypothesis: string;
  alt_hypothesis: string;
  domain: string;
  metric_name: string | null;
  metric_value: number | null;
  p_value: number | null;
  status: string;
  summary_findings: string | null;
  pdf_path: string | null;
  similarity_score?: number;
  match?: string;
}

interface Table {
  id: string;
  title: string | null;
  domain: string | null;
  freq: string | null;
  rows: number | null;
  from: string | null;
  to: string | null;
  stale?: boolean | null;
}

interface Report {
  id: string;
  title: string;
  decision: string | null;
  pdf_path: string;
  size_kb: number;
  updated: string;
}

interface Preview {
  table: string;
  total: number | null;
  columns: string[];
  rows: Record<string, unknown>[] | unknown[][];
}

interface Status {
  version?: string;
  database?: { backend: string | null; reachable: boolean; dsn?: string; hypotheses?: number };
  vector?: { engine: string | null; available: boolean };
  embedding?: { model: string; cached: boolean; language: string };
  data_harness?: { available?: boolean };
  dh_url?: string;
  error?: string;
}

type Tab = 'hypotheses' | 'datasets' | 'reports';

async function getJson<T>(url: string): Promise<{ data?: T; error?: string }> {
  try {
    const res = await fetch(url);
    const body = await res.json();
    if (!res.ok) return { error: body?.error || `HTTP ${res.status}` };
    return { data: body as T };
  } catch (e) {
    return { error: e instanceof Error ? e.message : String(e) };
  }
}

const fmt = (v: unknown) => (v === null || v === undefined ? '' : typeof v === 'number' ? String(Math.round(v * 1e6) / 1e6) : String(v));

export default function HomePage() {
  const [tab, setTab] = useState<Tab>('hypotheses');
  const [status, setStatus] = useState<Status | null>(null);
  const [hyps, setHyps] = useState<Hypothesis[]>([]);
  const [statusFilter, setStatusFilter] = useState('');
  const [query, setQuery] = useState('');
  const [searched, setSearched] = useState('');
  const [tables, setTables] = useState<Table[]>([]);
  const [tablesError, setTablesError] = useState('');
  const [domainFilter, setDomainFilter] = useState('');
  const [preview, setPreview] = useState<Preview | null>(null);
  const [reports, setReports] = useState<Report[]>([]);
  const [pdf, setPdf] = useState<string | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const load = useCallback(async (q: string, st: string) => {
    setBusy(true);
    setError('');
    const params = new URLSearchParams();
    if (st) params.set('status', st);
    let res;
    if (q.trim()) {
      params.set('q', q.trim());
      res = await getJson<Hypothesis[]>(`/api/search?${params}`);
    } else {
      res = await getJson<Hypothesis[]>(`/api/hypotheses?${params}`);
    }
    setBusy(false);
    setSearched(q.trim());
    if (res.error) setError(res.error);
    else setHyps(res.data || []);
  }, []);

  useEffect(() => {
    load('', '');
    getJson<Status>('/api/status').then((r) => setStatus(r.data || { error: r.error }));
    getJson<Report[]>('/api/reports').then((r) => r.data && setReports(r.data));
    getJson<Table[]>('/api/datasets').then((r) => {
      if (r.data) setTables(r.data);
      else setTablesError(r.error || 'data-harness is not reachable');
    });
  }, [load]);

  const openPreview = async (id: string) => {
    setPreview(null);
    const r = await getJson<Preview>(`/api/dataset-preview?table=${encodeURIComponent(id)}&limit=20`);
    if (r.data) setPreview(r.data);
    else setTablesError(r.error || 'preview failed');
  };

  const domains = Array.from(new Set(tables.map((t) => t.domain).filter(Boolean))) as string[];
  const shownTables = tables.filter((t) => !domainFilter || t.domain === domainFilter);
  const ok = !!status?.database?.reachable;
  const dh = status?.dh_url;

  return (
    <div className="wrap">
      <div className="bar" aria-label="status">
        <span><span className={`dot ${ok ? 'ok' : ''}`} />hph {status?.version || ''}</span>
        <span>database <b>{status?.database?.backend ?? '?'}</b>{status?.database?.hypotheses !== undefined ? ` (${status.database.hypotheses} hypotheses)` : ''}</span>
        <span>vectors <b>{status?.vector?.engine ?? '?'}</b></span>
        <span>model <b>{status?.embedding?.model ?? '?'}</b> ({status?.embedding?.language ?? 'English only'})</span>
        {dh && (
          <span>
            data-harness{' '}
            <a href={dh} target="_blank" rel="noreferrer">
              {dh}
            </a>
          </span>
        )}
        {status?.error && <span style={{ color: 'var(--rejected)' }}>{status.error}</span>}
      </div>

      <header className="top">
        <div>
          <h1>hypo-harness</h1>
          <p>Autonomous quantitative research on top of data-harness</p>
        </div>
        <nav className="tabs">
          <button className={`btn ${tab === 'hypotheses' ? 'on' : ''}`} onClick={() => setTab('hypotheses')}>Hypotheses ({hyps.length})</button>
          <button className={`btn ${tab === 'datasets' ? 'on' : ''}`} onClick={() => setTab('datasets')}>Datasets ({tables.length})</button>
          <button className={`btn ${tab === 'reports' ? 'on' : ''}`} onClick={() => setTab('reports')}>Manuscripts ({reports.length})</button>
        </nav>
      </header>

      {error && <div className="err">{error}</div>}

      {tab === 'hypotheses' && (
        <section>
          <form
            className="search"
            onSubmit={(e) => {
              e.preventDefault();
              load(query, statusFilter);
            }}
          >
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Semantic search, in English: e.g. equity crash safe haven treasuries"
              aria-label="semantic search query"
              maxLength={500}
            />
            <select value={statusFilter} onChange={(e) => { setStatusFilter(e.target.value); load(query, e.target.value); }} aria-label="status filter">
              <option value="">all decisions</option>
              <option value="ACCEPTED">ACCEPTED</option>
              <option value="REJECTED">REJECTED</option>
              <option value="INCONCLUSIVE">INCONCLUSIVE</option>
            </select>
            <button className="btn on" type="submit" disabled={busy}>{busy ? 'Searching…' : 'Search'}</button>
          </form>
          <p className="hint">The search model is English only: translate other languages first. {searched ? `Results for “${searched}”, best match first.` : 'Showing all hypotheses.'}</p>
          {hyps.length === 0 && !busy && <p className="hint">No hypothesis found.</p>}
          {hyps.map((h) => (
            <article className="card" key={h.id}>
              <h3>#{h.id} {h.title}</h3>
              <div className="meta">
                <span className={`badge ${h.status}`}>{h.status}</span>
                <span>{h.domain}</span>
                {h.similarity_score !== undefined && <span>similarity {h.similarity_score.toFixed(3)}</span>}
                {h.match && <span className="badge match">{h.match}</span>}
                {h.metric_name && <span>{h.metric_name} = {fmt(h.metric_value)}</span>}
                {h.p_value !== null && h.p_value !== undefined && <span>p = {fmt(h.p_value)}</span>}
              </div>
              <p>{h.statement}</p>
              {h.summary_findings && <p style={{ marginTop: 8, color: 'var(--muted)' }}>{h.summary_findings}</p>}
              {h.pdf_path && (
                <button className="btn" style={{ marginTop: 10 }} onClick={() => { setPdf(h.pdf_path); setTab('reports'); }}>Open manuscript</button>
              )}
            </article>
          ))}
        </section>
      )}

      {tab === 'datasets' && (
        <section>
          <div className="search">
            <select value={domainFilter} onChange={(e) => setDomainFilter(e.target.value)} aria-label="domain filter">
              <option value="">all domains</option>
              {domains.map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
          </div>
          <p className="hint">
            Live from data-harness. {dh && <>Manage the lake in the <a style={{ color: 'var(--accent)' }} href={dh} target="_blank" rel="noreferrer">data-harness dashboard</a>.</>}
          </p>
          {tablesError && <div className="err">{tablesError}</div>}
          <div className="scroll">
            <table className="t">
              <thead><tr><th>table</th><th>domain</th><th>freq</th><th>rows</th><th>from</th><th>to</th></tr></thead>
              <tbody>
                {shownTables.map((t) => (
                  <tr className="pick" key={t.id} onClick={() => openPreview(t.id)} title={t.title || ''}>
                    <td>{t.id}</td><td>{t.domain}</td><td>{t.freq}</td><td>{fmt(t.rows)}</td><td>{fmt(t.from)}</td><td>{fmt(t.to)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {preview && (
            <div style={{ marginTop: 20 }}>
              <h3 style={{ color: 'var(--text-heading)', marginBottom: 8 }}>{preview.table} {preview.total !== null && `(${preview.total} rows)`}</h3>
              <div className="scroll">
                <table className="t">
                  <thead><tr>{preview.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
                  <tbody>
                    {preview.rows.map((r, i) => (
                      <tr key={i}>
                        {preview.columns.map((c, j) => (
                          <td key={c}>{fmt(Array.isArray(r) ? r[j] : (r as Record<string, unknown>)[c])}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}

      {tab === 'reports' && (
        <section>
          {pdf && (
            <div style={{ marginBottom: 20 }}>
              <button className="btn" style={{ marginBottom: 8 }} onClick={() => setPdf(null)}>Close viewer</button>
              <iframe className="pdf" title="manuscript" src={`/api/pdf?path=${encodeURIComponent(pdf)}`} />
            </div>
          )}
          {reports.map((r) => (
            <article className="card" key={r.id}>
              <h3>{r.title}</h3>
              <div className="meta">
                {r.decision && <span className={`badge ${r.decision}`}>{r.decision}</span>}
                <span>{r.id}</span><span>{r.size_kb} KB</span><span>{r.updated}</span>
              </div>
              <button className="btn" onClick={() => setPdf(r.pdf_path)}>View PDF</button>
            </article>
          ))}
        </section>
      )}
    </div>
  );
}
