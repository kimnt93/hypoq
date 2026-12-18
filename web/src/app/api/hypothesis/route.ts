export const dynamic = 'force-dynamic';

import { NextRequest, NextResponse } from 'next/server';
import { hphApi, respond } from '../../../lib/hph';

export async function GET(request: NextRequest) {
  const id = parseInt(new URL(request.url).searchParams.get('id') || '', 10);
  if (!Number.isFinite(id)) return NextResponse.json({ error: "'id' (integer) is required" }, { status: 400 });
  return respond(await hphApi('hypothesis', { id }));
}
