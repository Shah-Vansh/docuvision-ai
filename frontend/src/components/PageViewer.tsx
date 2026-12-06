import { useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'

import { ApiError } from '../api/client'
import { fetchPageImage, getPage } from '../api/endpoints'
import type { Line } from '../api/types'
import { formatPreprocessing } from '../format'

interface Props {
  documentId: string
  pageNumber: number
  /** The document is still being processed, so the page may not exist yet. */
  waiting: boolean
}

export function PageViewer({ documentId, pageNumber, waiting }: Props) {
  const [selected, setSelected] = useState<number | null>(null)

  const page = useQuery({
    queryKey: ['page', documentId, pageNumber],
    queryFn: () => getPage(documentId, pageNumber),
    retry: false,
    refetchInterval: (query) => (waiting && !query.state.data ? 2000 : false),
  })

  const imageUrl = usePageImage(documentId, pageNumber, page.data?.status === 'completed')

  if (page.isPending) return <p className="muted">Loading page…</p>
  if (page.isError) {
    const notReady = page.error instanceof ApiError && page.error.status === 404
    return <p className="muted">{notReady ? 'This page has not been processed yet.' : 'Could not load the page.'}</p>
  }
  if (page.data.status === 'failed') {
    return <p className="error">This page could not be processed ({page.data.error_code}).</p>
  }

  const result = page.data.result
  const lines: Line[] = result?.regions.flatMap((region) => region.lines) ?? []

  return (
    <div className="viewer">
      <div className="viewer-image">
        {imageUrl && result ? (
          <svg
            viewBox={`0 0 ${result.width} ${result.height}`}
            role="img"
            aria-label={`Page ${pageNumber} with ${lines.length} detected lines`}
          >
            <image href={imageUrl} width={result.width} height={result.height} />
            {lines.map((line, index) => {
              const [x0, y0, x1, y1] = line.bbox
              return (
                <rect
                  key={index}
                  x={x0}
                  y={y0}
                  width={x1 - x0}
                  height={y1 - y0}
                  className={index === selected ? 'box selected' : 'box'}
                  onMouseEnter={() => setSelected(index)}
                />
              )
            })}
          </svg>
        ) : (
          <p className="muted">Loading image…</p>
        )}
      </div>

      <aside className="viewer-text">
        <h2>Text</h2>
        <p className="muted small">
          {result?.source === 'text_layer' && 'Read from the PDF text layer.'}
          {result?.source === 'ocr' && 'Read with OCR.'}
          {result?.source === 'empty' && 'No text found on this page.'}{' '}
          {formatPreprocessing(result?.preprocessing)}
          {formatTimings(page.data.timings)}
        </p>
        <ol className="lines">
          {lines.map((line, index) => (
            <li
              key={index}
              className={index === selected ? 'selected' : undefined}
              onMouseEnter={() => setSelected(index)}
            >
              <span lang={langOf(line)}>{line.text}</span>
              <span className="muted small">
                {' '}
                {line.script} · {Math.round(line.confidence * 100)}%
              </span>
            </li>
          ))}
        </ol>
      </aside>
    </div>
  )
}

/** Fetch the page image with the access token and expose it as an object URL. */
function usePageImage(documentId: string, pageNumber: number, enabled: boolean): string | null {
  const [url, setUrl] = useState<string | null>(null)
  useEffect(() => {
    if (!enabled) return
    let objectUrl: string | null = null
    let cancelled = false
    fetchPageImage(documentId, pageNumber)
      .then((blob) => {
        if (cancelled) return
        objectUrl = URL.createObjectURL(blob)
        setUrl(objectUrl)
      })
      .catch(() => setUrl(null))
    return () => {
      cancelled = true
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [documentId, pageNumber, enabled])
  return url
}

function langOf(line: Line): string | undefined {
  return { latin: 'en', devanagari: 'hi', gujarati: 'gu', unknown: undefined }[line.script]
}

function formatTimings(timings: Record<string, number>): string {
  const total = Object.values(timings).reduce((sum, ms) => sum + ms, 0)
  return total ? `Processed in ${(total / 1000).toFixed(1)} s.` : ''
}
