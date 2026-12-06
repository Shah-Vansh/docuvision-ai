/** Base URL of the API, from VITE_API_BASE_URL in the root .env. */
export const API_BASE_URL: string = (
  import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000/api/v1'
).replace(/\/+$/, '')
