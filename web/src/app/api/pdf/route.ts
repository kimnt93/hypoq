export const dynamic = 'force-dynamic';

import { NextRequest, NextResponse } from 'next/server';
import fs from 'node:fs';
import path from 'node:path';
import { hphApi } from '../../../lib/hph';

/** `hph api report_file` validates the path (inside researches/, a .pdf); Node only streams the answer. */
export async function GET(request: NextRequest) {
  const rel = new URL(request.url).searchParams.get('path');
  if (!rel) return NextResponse.json({ error: 'Missing path parameter' }, { status: 400 });
  const res = await hphApi<{ path: string; name: string; size: number }>('report_file', { path: rel });
  if (!res.ok) return NextResponse.json({ error: 'PDF file not found' }, { status: 404 });
  try {
    const buf = fs.readFileSync(res.data.path);
    return new NextResponse(buf, {
      headers: {
        'Content-Type': 'application/pdf',
        'Content-Disposition': `inline; filename="${path.basename(res.data.path)}"`,
        'Content-Length': String(buf.length),
      },
    });
  } catch {
    return NextResponse.json({ error: 'PDF file not found' }, { status: 404 });
  }
}
