export const dynamic = 'force-dynamic';

import { NextRequest, NextResponse } from 'next/server';
import { hphApi, intParam, respond } from '../../../lib/hph';

/** Semantic (English) search: embedding on the server through `hph api search`. */
export async function GET(request: NextRequest) {
  const sp = new URL(request.url).searchParams;
  const q = (sp.get('q') || '').trim();
  if (!q) return NextResponse.json({ error: "'q' (an English query) is required" }, { status: 400 });
  if (q.length > 500) return NextResponse.json({ error: 'query too long (500 characters max)' }, { status: 400 });
  const params: Record<string, unknown> = { q, limit: intParam(sp.get('limit'), 10, 1, 50) };
  for (const k of ['status', 'domain']) {
    const v = sp.get(k);
    if (v) params[k] = v;
  }
  return respond(await hphApi('search', params));
}
