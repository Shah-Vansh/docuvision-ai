import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router'

import { ApiError } from '../api/client'
import { deleteDocument, downloadOriginal, getDocument } from '../api/endpoints'
import { PageViewer } from '../components/PageViewer'
import { StatusBadge } from '../components/StatusBadge'
import { isInProgress } from '../documentStatus'
import { formatBytes, formatDate } from '../format'

export function DocumentPage() {
  const { documentId = '' } = useParams()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const [pageNumber, setPageNumber] = useState(1)

  const document = useQuery({
    queryKey: ['document', documentId],
    queryFn: () => getDocument(documentId),
    refetchInterval: (query) => (query.state.data && isInProgress(query.state.data.status) ? 2000 : false),
    retry: (count, error) => !(error instanceof ApiError && error.status === 404) && count < 2,
  })

  const remove = useMutation({
    mutationFn: () => deleteDocument(documentId),
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: ['documents'] })
      void navigate('/', { replace: true })
    },
  })

  if (document.isPending) return <p className="muted">Loading…</p>
  if (document.isError) {
    return (
      <p className="error">
        {document.error instanceof ApiError && document.error.status === 404
          ? 'This document does not exist or was deleted.'
          : 'Could not load the document.'}{' '}
        <Link to="/">Back to documents</Link>
      </p>
    )
  }

  const doc = document.data
  const pageCount = doc.page_count ?? 1
  const processing = isInProgress(doc.status)

  return (
    <section>
      <p>
        <Link to="/">← Documents</Link>
      </p>
      <div className="section-header">
        <h1 className="title-wrap">{doc.original_filename}</h1>
        <div className="actions">
          <button
            type="button"
            className="button secondary"
            onClick={() => void downloadOriginal(doc.id, doc.original_filename)}
          >
            Download
          </button>
          <button
            type="button"
            className="button danger"
            disabled={remove.isPending}
            onClick={() => {
              if (window.confirm(`Delete "${doc.original_filename}"?`)) remove.mutate()
            }}
          >
            Delete
          </button>
        </div>
      </div>

      <dl className="facts">
        <div>
          <dt>Status</dt>
          <dd>
            <StatusBadge status={doc.status} />
            {doc.error_code && <span className="muted"> {doc.error_code}</span>}
          </dd>
        </div>
        <div>
          <dt>Pages</dt>
          <dd>{doc.page_count ?? '–'}</dd>
        </div>
        <div>
          <dt>Languages</dt>
          <dd>{doc.languages.join(', ') || '–'}</dd>
        </div>
        <div>
          <dt>Size</dt>
          <dd>{formatBytes(doc.size_bytes)}</dd>
        </div>
        <div>
          <dt>Uploaded</dt>
          <dd>{formatDate(doc.created_at)}</dd>
        </div>
      </dl>

      {pageCount > 1 && (
        <nav className="pager" aria-label="Pages">
          <button
            type="button"
            className="button secondary"
            disabled={pageNumber <= 1}
            onClick={() => setPageNumber((n) => n - 1)}
          >
            Previous
          </button>
          <span>
            Page {pageNumber} of {pageCount}
          </span>
          <button
            type="button"
            className="button secondary"
            disabled={pageNumber >= pageCount}
            onClick={() => setPageNumber((n) => n + 1)}
          >
            Next
          </button>
        </nav>
      )}

      <PageViewer
        key={`${doc.id}-${pageNumber}`}
        documentId={doc.id}
        pageNumber={pageNumber}
        waiting={processing}
      />
    </section>
  )
}
