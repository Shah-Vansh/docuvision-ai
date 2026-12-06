import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useRef, useState, type ChangeEvent } from 'react'
import { Link } from 'react-router'

import { ApiError } from '../api/client'
import { listDocuments, uploadDocument } from '../api/endpoints'
import { StatusBadge } from '../components/StatusBadge'
import { isInProgress } from '../documentStatus'
import { formatBytes, formatDate } from '../format'

const ACCEPT = 'application/pdf,image/png,image/jpeg'

export function DocumentsPage() {
  const queryClient = useQueryClient()
  const fileInput = useRef<HTMLInputElement>(null)
  const [uploadError, setUploadError] = useState<string | null>(null)

  const documents = useQuery({
    queryKey: ['documents'],
    queryFn: () => listDocuments(),
    // Poll only while something is still being processed.
    refetchInterval: (query) =>
      query.state.data?.items.some((d) => isInProgress(d.status)) ? 2000 : false,
  })

  const upload = useMutation({
    mutationFn: uploadDocument,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['documents'] }),
    onError: (error) =>
      setUploadError(error instanceof ApiError ? error.message : 'Upload failed.'),
  })

  function handleFiles(event: ChangeEvent<HTMLInputElement>) {
    setUploadError(null)
    for (const file of Array.from(event.target.files ?? [])) upload.mutate(file)
    event.target.value = '' // allow picking the same file again
  }

  return (
    <section>
      <div className="section-header">
        <h1>Documents</h1>
        <button
          type="button"
          className="button"
          disabled={upload.isPending}
          onClick={() => fileInput.current?.click()}
        >
          {upload.isPending ? 'Uploading…' : 'Upload'}
        </button>
        <input
          ref={fileInput}
          type="file"
          accept={ACCEPT}
          multiple
          hidden
          aria-label="Choose files to upload"
          onChange={handleFiles}
        />
      </div>
      <p className="hint">PDF, PNG or JPEG, up to 20 MB and 50 pages.</p>
      {uploadError && (
        <p role="alert" className="error">
          {uploadError}
        </p>
      )}

      {documents.isPending && <p className="muted">Loading…</p>}
      {documents.isError && <p className="error">Could not load documents.</p>}
      {documents.data?.items.length === 0 && (
        <p className="muted empty">No documents yet. Upload one to get started.</p>
      )}

      {documents.data && documents.data.items.length > 0 && (
        <table className="table">
          <thead>
            <tr>
              <th>Name</th>
              <th>Status</th>
              <th>Pages</th>
              <th>Languages</th>
              <th>Size</th>
              <th>Uploaded</th>
            </tr>
          </thead>
          <tbody>
            {documents.data.items.map((doc) => (
              <tr key={doc.id}>
                <td>
                  <Link to={`/documents/${doc.id}`}>{doc.original_filename}</Link>
                </td>
                <td>
                  <StatusBadge status={doc.status} />
                </td>
                <td>{doc.page_count ?? '–'}</td>
                <td>{doc.languages.join(', ') || '–'}</td>
                <td>{formatBytes(doc.size_bytes)}</td>
                <td>{formatDate(doc.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}
