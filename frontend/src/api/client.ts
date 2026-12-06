/**
 * HTTP client for the API.
 *
 * - The access token lives only in memory (never localStorage), so a script injected into
 *   the page cannot read a stored token. Reloading the page restores the session from the
 *   httpOnly refresh cookie instead.
 * - On a 401 the client refreshes once and retries. Concurrent requests share a single
 *   refresh, because each refresh token works only once (the server rotates it).
 */

import { API_BASE_URL } from '../config'
import type { ErrorBody, TokenResponse } from './types'

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly details: Record<string, unknown>

  constructor(status: number, code: string, message: string, details: Record<string, unknown> = {}) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.details = details
  }
}

let accessToken: string | null = null
let refreshing: Promise<boolean> | null = null
const sessionListeners = new Set<() => void>()

export function setAccessToken(token: string | null): void {
  accessToken = token
}

export function hasAccessToken(): boolean {
  return accessToken !== null
}

/** Called when the session can no longer be renewed (user must sign in again). */
export function onSessionExpired(listener: () => void): () => void {
  sessionListeners.add(listener)
  return () => sessionListeners.delete(listener)
}

async function toApiError(response: Response): Promise<ApiError> {
  try {
    const body = (await response.json()) as Partial<ErrorBody>
    if (body.error) {
      return new ApiError(response.status, body.error.code, body.error.message, body.error.details)
    }
  } catch {
    // not JSON: fall through
  }
  return new ApiError(response.status, 'HTTP_ERROR', `Request failed (${response.status}).`)
}

/** Exchange the refresh cookie for a new access token. Returns false if there is no session. */
export function refreshSession(): Promise<boolean> {
  refreshing ??= (async () => {
    try {
      const response = await fetch(`${API_BASE_URL}/auth/refresh`, {
        method: 'POST',
        credentials: 'include',
      })
      if (!response.ok) {
        accessToken = null
        return false
      }
      const tokens = (await response.json()) as TokenResponse
      accessToken = tokens.access_token
      return true
    } catch {
      return false
    } finally {
      refreshing = null
    }
  })()
  return refreshing
}

export interface RequestOptions {
  method?: 'GET' | 'POST' | 'PATCH' | 'DELETE'
  json?: unknown
  body?: FormData
  signal?: AbortSignal
  /** Send cookies (only the auth endpoints need them). */
  withCredentials?: boolean
  /** Retry once after refreshing on 401 (default true). */
  retryOnUnauthorized?: boolean
}

export async function request(path: string, options: RequestOptions = {}): Promise<Response> {
  const { method = 'GET', json, body, signal, withCredentials = false } = options
  const retry = options.retryOnUnauthorized ?? true

  const send = (): Promise<Response> => {
    const headers: Record<string, string> = {}
    if (accessToken) headers.Authorization = `Bearer ${accessToken}`
    if (json !== undefined) headers['Content-Type'] = 'application/json'
    return fetch(`${API_BASE_URL}${path}`, {
      method,
      headers,
      body: json !== undefined ? JSON.stringify(json) : body,
      signal,
      credentials: withCredentials ? 'include' : 'same-origin',
    })
  }

  let response = await send()
  if (response.status === 401 && retry) {
    if (await refreshSession()) {
      response = await send()
    } else {
      sessionListeners.forEach((listener) => listener())
    }
  }
  if (!response.ok) throw await toApiError(response)
  return response
}

export async function requestJson<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const response = await request(path, options)
  return (await response.json()) as T
}
