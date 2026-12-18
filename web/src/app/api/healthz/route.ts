export const dynamic = 'force-dynamic';

import { NextResponse } from 'next/server';
import { hphApi } from '../../../lib/hph';

export async function GET() {
  const res = await hphApi<{ status: string; version: string }>('healthz');
  if (!res.ok) {
    return NextResponse.json({ status: 'error', service: 'hypo-harness', error: res.error }, { status: 503 });
  }
  return NextResponse.json({ ...res.data, timestamp: new Date().toISOString() });
}
