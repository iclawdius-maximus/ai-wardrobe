/**
 * Minimal pure Web Crypto AWS Signature Version 4 presigner for Cloudflare R2.
 * Zero external dependencies — works identically in Deno Edge Functions and Node/Jest.
 */

const encoder = new TextEncoder();

function toHex(bytes: ArrayBuffer | Uint8Array): string {
  const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let out = '';
  for (let i = 0; i < view.length; i++) {
    out += view[i].toString(16).padStart(2, '0');
  }
  return out;
}

async function hmacSha256(
  keyBytes: ArrayBuffer | Uint8Array,
  message: string,
): Promise<Uint8Array> {
  const rawKey = keyBytes instanceof Uint8Array ? keyBytes : new Uint8Array(keyBytes);
  const cryptoKey = await crypto.subtle.importKey(
    'raw',
    rawKey as unknown as BufferSource,
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign'],
  );
  const sig = await crypto.subtle.sign('HMAC', cryptoKey, encoder.encode(message));
  return new Uint8Array(sig);
}

async function sha256Hex(message: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', encoder.encode(message));
  return toHex(digest);
}

/** RFC 3986 strict URI encoding (required by AWS SigV4). */
export function encodeRfc3986(value: string): string {
  return encodeURIComponent(value).replace(
    /[!'()*]/g,
    (ch) => `%${ch.charCodeAt(0).toString(16).toUpperCase()}`,
  );
}

export function encodeS3ObjectKey(key: string): string {
  return key
    .split('/')
    .map((segment) => encodeRfc3986(segment))
    .join('/');
}

function formatAmzDates(date: Date): { amzDate: string; dateStamp: string } {
  const iso = date.toISOString().replace(/[:-]|\.\d{3}/g, '');
  // e.g. 20261226T232500Z
  return {
    amzDate: iso,
    dateStamp: iso.slice(0, 8),
  };
}

export interface PresignR2Params {
  accountId: string;
  accessKeyId: string;
  secretAccessKey: string;
  bucket: string;
  key: string;
  method: 'GET' | 'PUT' | 'HEAD';
  expiresIn: number;
  now?: Date;
}

/**
 * Generate a SigV4 query-string presigned URL for a private Cloudflare R2 object.
 * Signs only the `host` header with `UNSIGNED-PAYLOAD` so mobile/browser PUTs
 * with arbitrary `Content-Type` headers succeed without header-mismatch errors.
 */
export async function presignR2Url(params: PresignR2Params): Promise<string> {
  const {
    accountId,
    accessKeyId,
    secretAccessKey,
    bucket,
    key,
    method,
    expiresIn,
    now = new Date(),
  } = params;

  const region = 'auto';
  const service = 's3';
  const host = `${accountId}.r2.cloudflarestorage.com`;
  const cleanKey = key.replace(/^\/+/, '');
  const canonicalUri = `/${encodeRfc3986(bucket)}/${encodeS3ObjectKey(cleanKey)}`;
  const { amzDate, dateStamp } = formatAmzDates(now);
  const credentialScope = `${dateStamp}/${region}/${service}/aws4_request`;
  const credential = `${accessKeyId}/${credentialScope}`;

  const queryParams: Array<[string, string]> = [
    ['X-Amz-Algorithm', 'AWS4-HMAC-SHA256'],
    ['X-Amz-Credential', credential],
    ['X-Amz-Date', amzDate],
    ['X-Amz-Expires', String(expiresIn)],
    ['X-Amz-SignedHeaders', 'host'],
  ];
  queryParams.sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));

  const canonicalQueryString = queryParams
    .map(([k, v]) => `${encodeRfc3986(k)}=${encodeRfc3986(v)}`)
    .join('&');

  const canonicalHeaders = `host:${host}\n`;
  const signedHeaders = 'host';
  const payloadHash = 'UNSIGNED-PAYLOAD';

  const canonicalRequest = [
    method,
    canonicalUri,
    canonicalQueryString,
    canonicalHeaders,
    signedHeaders,
    payloadHash,
  ].join('\n');

  const canonicalRequestHash = await sha256Hex(canonicalRequest);
  const stringToSign = [
    'AWS4-HMAC-SHA256',
    amzDate,
    credentialScope,
    canonicalRequestHash,
  ].join('\n');

  const kDate = await hmacSha256(encoder.encode(`AWS4${secretAccessKey}`), dateStamp);
  const kRegion = await hmacSha256(kDate, region);
  const kService = await hmacSha256(kRegion, service);
  const kSigning = await hmacSha256(kService, 'aws4_request');
  const signatureBytes = await hmacSha256(kSigning, stringToSign);
  const signature = toHex(signatureBytes);

  return `https://${host}${canonicalUri}?${canonicalQueryString}&X-Amz-Signature=${signature}`;
}

export async function headR2Object(
  params: Omit<PresignR2Params, 'method' | 'expiresIn'>,
  fetchImpl: typeof fetch = fetch,
): Promise<{ exists: boolean; status: number; contentLength?: number; contentType?: string }> {
  const headUrl = await presignR2Url({
    ...params,
    method: 'HEAD',
    expiresIn: 60,
  });
  const res = await fetchImpl(headUrl, { method: 'HEAD' });
  if (res.status === 200) {
    const lenRaw = res.headers.get('content-length');
    return {
      exists: true,
      status: res.status,
      contentLength: lenRaw ? Number(lenRaw) : undefined,
      contentType: res.headers.get('content-type') ?? undefined,
    };
  }
  return {
    exists: false,
    status: res.status,
  };
}
