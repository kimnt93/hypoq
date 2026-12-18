export const dynamic = 'force-dynamic';

import { hphApi, respond } from '../../../lib/hph';

export async function GET() {
  return respond(await hphApi('reports'));
}
