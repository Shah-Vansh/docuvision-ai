import { describe, expect, it } from 'vitest'

import { formatPreprocessing } from './format'

describe('formatPreprocessing', () => {
  it('describes the applied steps in order', () => {
    expect(
      formatPreprocessing({ steps: ['deskew', 'binarize'], rotation: 0, deskew_angle: -2.34 }),
    ).toBe('Straightened by 2.3°, binarized for OCR. ')
    expect(
      formatPreprocessing({ steps: ['perspective', 'orient'], rotation: 90, deskew_angle: 0 }),
    ).toBe('Photo flattened, turned upright (was rotated 90°). ')
    expect(formatPreprocessing({ steps: ['orient'], rotation: 180, deskew_angle: 0 })).toBe(
      'Turned upright (was upside down). ',
    )
  })

  it('says nothing when no step was applied or the page was not preprocessed', () => {
    expect(formatPreprocessing({ steps: [], rotation: 0, deskew_angle: 0 })).toBe('')
    expect(formatPreprocessing(null)).toBe('')
    expect(formatPreprocessing(undefined)).toBe('')
  })
})
