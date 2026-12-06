import type { Preprocessing } from './api/types'

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function formatDate(iso: string): string {
  return new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

const STEP_LABELS: Record<string, string> = {
  denoise: 'noise removed',
  contrast: 'contrast enhanced',
  binarize: 'binarized for OCR',
}

export function formatPreprocessing(preprocessing: Preprocessing | null | undefined): string {
  if (!preprocessing) return ''
  const parts = preprocessing.steps.map((step) =>
    step === 'deskew'
      ? `straightened by ${Math.abs(preprocessing.deskew_angle).toFixed(1)}°`
      : (STEP_LABELS[step] ?? step),
  )
  if (parts.length === 0) return ''
  const sentence = parts.join(', ')
  return `${sentence.charAt(0).toUpperCase()}${sentence.slice(1)}. `
}
