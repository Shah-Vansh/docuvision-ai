import type { DocumentStatus } from './api/types'

/** True while the worker has not finished with the document. */
export function isInProgress(status: DocumentStatus): boolean {
  return status === 'uploaded' || status === 'queued' || status === 'processing'
}
