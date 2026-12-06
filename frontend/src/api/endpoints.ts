import { request, requestJson, setAccessToken } from './client'
import type {
  DocumentList,
  DocumentSummary,
  PageDetail,
  TokenResponse,
  UploadResponse,
  User,
} from './types'

// ------------------------------------------------------------------ auth

export async function login(email: string, password: string): Promise<void> {
  const tokens = await requestJson<TokenResponse>('/auth/login', {
    method: 'POST',
    json: { email, password },
    withCredentials: true,
    retryOnUnauthorized: false,
  })
  setAccessToken(tokens.access_token)
}

export function register(email: string, password: string, fullName: string): Promise<User> {
  return requestJson<User>('/auth/register', {
    method: 'POST',
    json: { email, password, full_name: fullName },
    retryOnUnauthorized: false,
  })
}

export async function logout(): Promise<void> {
  try {
    await request('/auth/logout', {
      method: 'POST',
      withCredentials: true,
      retryOnUnauthorized: false,
    })
  } finally {
    setAccessToken(null)
  }
}

export function fetchMe(): Promise<User> {
  return requestJson<User>('/auth/me')
}

// ------------------------------------------------------------------ documents

export function listDocuments(cursor?: string): Promise<DocumentList> {
  const query = new URLSearchParams({ limit: '50' })
  if (cursor) query.set('cursor', cursor)
  return requestJson<DocumentList>(`/documents?${query.toString()}`)
}

export function getDocument(id: string): Promise<DocumentSummary> {
  return requestJson<DocumentSummary>(`/documents/${id}`)
}

export function uploadDocument(file: File): Promise<UploadResponse> {
  const body = new FormData()
  body.append('file', file)
  return requestJson<UploadResponse>('/documents', { method: 'POST', body })
}

export async function deleteDocument(id: string): Promise<void> {
  await request(`/documents/${id}`, { method: 'DELETE' })
}

export function getPage(id: string, pageNumber: number): Promise<PageDetail> {
  return requestJson<PageDetail>(`/documents/${id}/pages/${pageNumber}`)
}

/** Images need the Authorization header, so they are fetched as blobs, not via <img src>. */
export async function fetchPageImage(id: string, pageNumber: number): Promise<Blob> {
  return (await request(`/documents/${id}/pages/${pageNumber}/image`)).blob()
}

export async function downloadOriginal(id: string, filename: string): Promise<void> {
  const blob = await (await request(`/documents/${id}/file`)).blob()
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}
