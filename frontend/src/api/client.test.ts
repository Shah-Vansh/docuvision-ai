import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError, onSessionExpired, requestJson, setAccessToken } from './client'

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const unauthorized = () =>
  json(401, { error: { code: 'UNAUTHORIZED', message: 'Expired', details: {}, request_id: 'r1' } })

describe('request client', () => {
  const fetchMock = vi.fn<typeof fetch>()

  beforeEach(() => {
    vi.stubGlobal('fetch', fetchMock)
    setAccessToken('old-token')
  })

  afterEach(() => {
    fetchMock.mockReset()
    vi.unstubAllGlobals()
    setAccessToken(null)
  })

  it('sends the access token', async () => {
    fetchMock.mockResolvedValueOnce(json(200, { ok: true }))

    await requestJson('/documents')

    const init = fetchMock.mock.calls[0]?.[1]
    expect(new Headers(init?.headers).get('Authorization')).toBe('Bearer old-token')
  })

  it('refreshes once on 401 and retries with the new token', async () => {
    fetchMock
      .mockResolvedValueOnce(unauthorized())
      .mockResolvedValueOnce(json(200, { access_token: 'new-token', expires_in: 900 }))
      .mockResolvedValueOnce(json(200, { items: [] }))

    const result = await requestJson<{ items: unknown[] }>('/documents')

    expect(result.items).toEqual([])
    expect(fetchMock.mock.calls[1]?.[0]).toMatch(/\/auth\/refresh$/)
    expect(fetchMock.mock.calls[1]?.[1]?.credentials).toBe('include')
    const retry = fetchMock.mock.calls[2]?.[1]
    expect(new Headers(retry?.headers).get('Authorization')).toBe('Bearer new-token')
  })

  it('shares one refresh between concurrent requests', async () => {
    fetchMock.mockImplementation(async (input) => {
      const url = String(input)
      if (url.endsWith('/auth/refresh')) return json(200, { access_token: 'new', expires_in: 900 })
      return fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/auth/refresh')).length
        ? json(200, {})
        : unauthorized()
    })

    await Promise.all([requestJson('/a'), requestJson('/b'), requestJson('/c')])

    const refreshes = fetchMock.mock.calls.filter(([u]) => String(u).endsWith('/auth/refresh'))
    expect(refreshes).toHaveLength(1) // a second refresh would reuse a rotated token
  })

  it('reports an expired session when refresh fails', async () => {
    const expired = vi.fn()
    const unsubscribe = onSessionExpired(expired)
    fetchMock.mockResolvedValueOnce(unauthorized()).mockResolvedValueOnce(unauthorized())

    await expect(requestJson('/documents')).rejects.toBeInstanceOf(ApiError)

    expect(expired).toHaveBeenCalledOnce()
    unsubscribe()
  })

  it('turns the error envelope into an ApiError', async () => {
    fetchMock.mockResolvedValueOnce(
      json(415, {
        error: {
          code: 'UNSUPPORTED_FILE_TYPE',
          message: 'Only PDF, PNG and JPEG files are supported.',
          details: {},
          request_id: 'r2',
        },
      }),
    )

    const error = await requestJson('/documents').catch((e: unknown) => e)

    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).status).toBe(415)
    expect((error as ApiError).code).toBe('UNSUPPORTED_FILE_TYPE')
  })
})
