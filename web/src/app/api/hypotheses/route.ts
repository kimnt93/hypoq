export const dynamic = 'force-dynamic';

import { NextRequest } from 'next/server';
import { hphApi, intParam, respond } from '../../../lib/hph';

export async function GET(request: NextRequest) {
  const sp = new URL(request.url).searchParams;
  const params: Record<string, unknown> = { limit: intParam(sp.get('limit'), 100, 1, 500) };
  for (const k of ['status', 'domain', 'q']) {
    const v = sp.get(k);
    if (v) params[k] = v;
  }
  return respond(await hphApi('hypotheses', params));
}
