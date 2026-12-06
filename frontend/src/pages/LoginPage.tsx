import { useState, type FormEvent } from 'react'
import { Navigate } from 'react-router'

import { ApiError } from '../api/client'
import { useAuth } from '../auth/AuthContext'

type Mode = 'login' | 'register'

export function LoginPage() {
  const { state, login, register } = useAuth()
  const [mode, setMode] = useState<Mode>('login')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  if (state.status === 'signed-in') return <Navigate to="/" replace />

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const email = String(form.get('email') ?? '')
    const password = String(form.get('password') ?? '')
    setError(null)
    setBusy(true)
    try {
      if (mode === 'login') await login(email, password)
      else await register(email, password, String(form.get('fullName') ?? ''))
    } catch (err) {
      setError(err instanceof ApiError ? describe(err) : 'Could not reach the server.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="auth-page">
      <form className="card auth-card" onSubmit={(e) => void handleSubmit(e)}>
        <h1>DocuVision</h1>
        <p className="muted">{mode === 'login' ? 'Sign in to your account' : 'Create an account'}</p>

        {mode === 'register' && (
          <label>
            Full name
            <input name="fullName" required maxLength={200} autoComplete="name" />
          </label>
        )}
        <label>
          Email
          <input name="email" type="email" required autoComplete="email" />
        </label>
        <label>
          Password
          <input
            name="password"
            type="password"
            required
            minLength={mode === 'register' ? 12 : 1}
            maxLength={128}
            autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
          />
        </label>
        {mode === 'register' && <p className="hint">At least 12 characters.</p>}

        {error && (
          <p role="alert" className="error">
            {error}
          </p>
        )}

        <button type="submit" className="button" disabled={busy}>
          {busy ? 'Please wait…' : mode === 'login' ? 'Sign in' : 'Create account'}
        </button>
        <button
          type="button"
          className="link-button"
          onClick={() => {
            setMode(mode === 'login' ? 'register' : 'login')
            setError(null)
          }}
        >
          {mode === 'login' ? 'New here? Create an account' : 'Have an account? Sign in'}
        </button>
      </form>
    </div>
  )
}

function describe(error: ApiError): string {
  if (error.code === 'RATE_LIMITED') {
    const seconds = Number(error.details.retry_after_seconds ?? 0)
    return `Too many attempts. Try again in ${Math.ceil(seconds / 60)} minute(s).`
  }
  if (error.code === 'VALIDATION_ERROR') return 'Please check the fields and try again.'
  return error.message
}
