import { describe, expect, it } from 'vitest'

import { formatPreprocessing } from './format'

describe('formatPreprocessing', () => {
  it('describes the applied steps in order', () => {
    expect(
      formatPreprocessing({ steps: ['deskew', 'binarize'], deskew_angle: -2.34 }),
    ).toBe('Straightened by 2.3°, binarized for OCR. ')
  })

  it('says nothing when no step was applied or the page was not preprocessed', () => {
    expect(formatPreprocessing({ steps: [], deskew_angle: 0 })).toBe('')
    expect(formatPreprocessing(null)).toBe('')
    expect(formatPreprocessing(undefined)).toBe('')
  })
})
