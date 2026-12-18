import { execFile } from 'node:child_process';
import { NextResponse } from 'next/server';

export const TIMEOUT_MS = 60_000;

export interface Envelope<T> {
  ok: boolean;
  data?: T;
  error?: string;
}

/** Runs `hph api <endpoint> '<json>'`. The UI never reads the database or the data lake itself. */
export function hphApi<T = unknown>(endpoint: string, params: Record<string, unknown> = {}): Promise<Envelope<T>> {
  const bin = process.env['HPH_BIN'] || 'hph';
  return new Promise((resolve) => {
    execFile(/*turbopackIgnore: true*/
      bin,
      ['api', endpoint, JSON.stringify(params)],
      { timeout: TIMEOUT_MS, maxBuffer: 64 * 1024 * 1024, env: process.env },
      (err, stdout, stderr) => {
        const out = String(stdout || '').trim();
        if (out) {
          try {
            return resolve(JSON.parse(out) as Envelope<T>);
          } catch {
            /* fall through */
          }
        }
        const why = err ? (err as NodeJS.ErrnoException).code === 'ENOENT' ? `'${bin}' not found` : err.message : 'empty answer';
        resolve({ ok: false, error: `${why}${stderr ? `: ${String(stderr).slice(0, 300)}` : ''}` });
      },
    );
  });
}

export function respond<T>(res: Envelope<T>, failStatus = 502): NextResponse {
  if (res.ok) return NextResponse.json(res.data);
  const error = res.error || 'unknown error';
  const notFound = /not found|no hypothesis/i.test(error);
  return NextResponse.json({ error }, { status: notFound ? 404 : failStatus });
}

export function intParam(v: string | null, def: number, lo: number, hi: number): number {
  const n = v === null ? NaN : parseInt(v, 10);
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : def;
}
