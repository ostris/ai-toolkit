// middleware.ts (at the root of your project)
import { NextResponse } from 'next/server';
import type { NextRequest } from 'next/server';
import { isReadProtectionDisabled, isValidReadKey, READ_KEY_PARAM } from '@/server/readKey';

// if route starts with these, reads pass with the read key instead of the token
// album art is fetched by plain <img> tags, which cannot send the bearer token
const publicRoutes = ['/api/img/', '/api/files/', '/api/audio/art/'];
const SAFE_METHODS = new Set(['GET', 'HEAD', 'OPTIONS']);

function normalizeHost(rawHost: string, protocol: string): string | null {
  try {
    return new URL(`${protocol}//${rawHost}`).host;
  } catch {
    return null;
  }
}

function isCrossOriginMutation(request: NextRequest): boolean {
  if (SAFE_METHODS.has(request.method)) {
    return false;
  }

  // Trust Fetch Metadata when present; browsers set it from the page URL so proxy Host rewrites do not break it.
  const secFetchSite = request.headers.get('sec-fetch-site');
  if (secFetchSite) {
    return secFetchSite !== 'same-origin' && secFetchSite !== 'none';
  }

  // Fallback for plain-HTTP LAN origins and older browsers that omit Sec-Fetch-Site.
  const origin = request.headers.get('origin');
  if (!origin) {
    return false;
  }

  let originUrl: URL;
  try {
    originUrl = new URL(origin);
  } catch {
    return true;
  }
  if ((originUrl.protocol !== 'http:' && originUrl.protocol !== 'https:') || !originUrl.host) {
    return true;
  }

  const candidateHosts: string[] = [];
  const host = request.headers.get('host');
  if (host) candidateHosts.push(host);

  const forwardedHost = request.headers.get('x-forwarded-host');
  if (forwardedHost) {
    for (const part of forwardedHost.split(',')) {
      const trimmed = part.trim();
      if (trimmed) candidateHosts.push(trimmed);
    }
  }

  const forwarded = request.headers.get('forwarded');
  if (forwarded) {
    for (const match of forwarded.matchAll(/\bhost=([^;,\s]+)/gi)) {
      const val = match[1].replace(/^"|"$/g, '').trim();
      if (val) candidateHosts.push(val);
    }
  }

  if (candidateHosts.length === 0) {
    return false;
  }

  return !candidateHosts.some(h => normalizeHost(h, originUrl.protocol) === originUrl.host);
}

export async function middleware(request: NextRequest) {
  // check env var for AI_TOOLKIT_AUTH, if not set, approve all requests
  // if it is set make sure bearer token matches
  const tokenToUse = process.env.AI_TOOLKIT_AUTH || null;
  if (!tokenToUse) {
    if (isCrossOriginMutation(request)) {
      return new NextResponse(JSON.stringify({ error: 'Cross-origin request rejected' }), {
        status: 403,
        headers: { 'Content-Type': 'application/json' },
      });
    }
    return NextResponse.next();
  }

  // Get the token from the headers
  const token = request.headers.get('Authorization')?.split(' ')[1];

  // public routes pass with a live read key, reads only; otherwise the token check below applies
  const isRead = request.method === 'GET' || request.method === 'HEAD';
  if (isRead && publicRoutes.some(route => request.nextUrl.pathname.startsWith(route))) {
    if (isReadProtectionDisabled() || (await isValidReadKey(request.nextUrl.searchParams.get(READ_KEY_PARAM)))) {
      return NextResponse.next();
    }
  }

  // Check if the route should be protected
  // This will apply to all API routes that start with /api/
  if (request.nextUrl.pathname.startsWith('/api/')) {
    if (!token || token !== tokenToUse) {
      // Return a JSON response with 401 Unauthorized
      return new NextResponse(JSON.stringify({ error: 'Unauthorized' }), {
        status: 401,
        headers: { 'Content-Type': 'application/json' },
      });
    }

    // For authorized users, continue
    return NextResponse.next();
  }

  // For non-API routes, just continue
  return NextResponse.next();
}

// Configure which paths this middleware will run on
export const config = {
  matcher: [
    // Apply to all API routes
    '/api/:path*',
  ],
};
