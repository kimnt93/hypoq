export const dynamic = 'force-dynamic';

import { NextRequest, NextResponse } from 'next/server';
import { hphApi, intParam, respond } from '../../../lib/hph';

export async function GET(request: NextRequest) {
  const sp = new URL(request.url).searchParams;
  const table = sp.get('table') || '';
  if (!/^[A-Za-z0-9_]+$/.test(table)) return NextResponse.json({ error: 'invalid table id' }, { status: 400 });
  const params: Record<string, unknown> = { table, limit: intParam(sp.get('limit'), 20, 1, 200) };
  const market = sp.get('market');
  if (market) params.market = market;
  return respond(await hphApi('dataset_preview', params));
}
