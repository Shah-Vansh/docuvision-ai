// Mirrors the backend response schemas (see /api/v1/docs).

export type DocumentStatus =
  | 'uploaded'
  | 'queued'
  | 'processing'
  | 'completed'
  | 'partial'
  | 'failed'

export interface User {
  id: string
  email: string
  full_name: string
  role: string
  created_at: string
}

export interface TokenResponse {
  access_token: string
  token_type: 'bearer'
  expires_in: number
}

export interface DocumentSummary {
  id: string
  original_filename: string
  content_type: string
  size_bytes: number
  sha256: string
  page_count: number | null
  status: DocumentStatus
  doc_type: string | null
  doc_type_confidence: number | null
  languages: string[]
  error_code: string | null
  created_at: string
  updated_at: string
  processed_at: string | null
}

export interface DocumentList {
  items: DocumentSummary[]
  next_cursor: string | null
}

export interface UploadResponse {
  document: DocumentSummary
  job: { id: string; kind: string; status: string; created_at: string }
}

export type Box = [number, number, number, number]

export interface Word {
  text: string
  bbox: Box
  confidence: number
}

export interface Line {
  text: string
  bbox: Box
  confidence: number
  source: 'text_layer' | 'printed_ocr' | 'handwriting_ocr'
  script: 'latin' | 'devanagari' | 'gujarati' | 'unknown'
  words: Word[]
}

export interface Region {
  id: string
  label: string
  bbox: Box
  confidence: number
  script: string
  kind: string
  reading_order: number
  lines: Line[]
}

export interface PageResult {
  page_number: number
  width: number
  height: number
  dpi: number | null
  source: 'text_layer' | 'ocr' | 'empty'
  regions: Region[]
  preprocessing?: Preprocessing | null
}

export interface Preprocessing {
  steps: string[]
  /** Clockwise rotation (0, 90, 180, 270) the page arrived with and was turned back from. */
  rotation: number
  /** Degrees rotated counter-clockwise to straighten the page. */
  deskew_angle: number
}

export interface PageDetail {
  page_number: number
  status: 'pending' | 'completed' | 'failed'
  width: number | null
  height: number | null
  dpi: number | null
  rotation_applied: number
  has_text_layer: boolean
  error_code: string | null
  timings: Record<string, number>
  result: PageResult | null
}

export interface ErrorBody {
  error: {
    code: string
    message: string
    details: Record<string, unknown>
    request_id: string | null
  }
}
