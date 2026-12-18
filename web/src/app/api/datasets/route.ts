export const dynamic = 'force-dynamic';

import { NextRequest } from 'next/server';
import { hphApi, respond } from '../../../lib/hph';

/** Live from data-harness (`dh api tables` behind `hph api datasets`). */
export async function GET(request: NextRequest) {
  const domain = new URL(request.url).searchParams.get('domain');
  return respond(await hphApi('datasets', domain ? { domain } : {}));
}
