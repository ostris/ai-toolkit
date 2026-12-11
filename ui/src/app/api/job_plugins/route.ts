import { NextResponse } from 'next/server';
import { listExtensionPluginModules } from '@/server/extensionUi';

// Extension job page plugins (plugin.tsx) as transpiled CommonJS source,
// evaluated client-side by useJobPlugin. Read from disk per request so an
// edited plugin shows up on the next page load without a rebuild.
export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function GET() {
  try {
    const result = await listExtensionPluginModules();
    return NextResponse.json(result, { headers: { 'Cache-Control': 'no-store' } });
  } catch (e: any) {
    return NextResponse.json({ error: e?.message || String(e) }, { status: 500 });
  }
}
