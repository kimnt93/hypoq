export const dynamic = 'force-dynamic';

import { NextResponse } from 'next/server';
import { hphApi, respond } from '../../../lib/hph';

export async function GET() {
  const res = await hphApi('status');
  if (!res.ok) return respond(res);
  // NEXT_PUBLIC_* is read at run time (bracket access is not inlined at build time)
  const dhUrl = process.env['NEXT_PUBLIC_DH_URL'] || 'http://dh.equitysi.local';
  return NextResponse.json({ ...(res.data as object), dh_url: dhUrl });
}
