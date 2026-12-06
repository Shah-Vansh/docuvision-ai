import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { AuthProvider } from '../auth/AuthContext'
import { LoginPage } from './LoginPage'

function renderLogin() {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider>
        <MemoryRouter>
          <LoginPage />
        </MemoryRouter>
      </AuthProvider>
    </QueryClientProvider>,
  )
}

const error = (status: number, code: string, message: string, details = {}) =>
  new Response(JSON.stringify({ error: { code, message, details, request_id: 'r' } }), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })

describe('LoginPage', () => {
  const fetchMock = vi.fn<typeof fetch>()

  beforeEach(() => {
    vi.stubGlobal('fetch', fetchMock)
  })

  afterEach(() => {
    fetchMock.mockReset()
    vi.unstubAllGlobals()
  })

  it('shows the server message when sign-in fails', async () => {
    fetchMock.mockImplementation(async (input) =>
      String(input).endsWith('/auth/refresh')
        ? error(401, 'UNAUTHORIZED', 'No active session.')
        : error(401, 'UNAUTHORIZED', 'Incorrect email or password.'),
    )
    renderLogin()
    const user = userEvent.setup()

    await user.type(await screen.findByLabelText('Email'), 'asha@example.com')
    await user.type(screen.getByLabelText('Password'), 'wrong password')
    await user.click(screen.getByRole('button', { name: 'Sign in' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Incorrect email or password.')
  })

  it('explains rate limiting in minutes', async () => {
    fetchMock.mockImplementation(async (input) =>
      String(input).endsWith('/auth/refresh')
        ? error(401, 'UNAUTHORIZED', 'No active session.')
        : error(429, 'RATE_LIMITED', 'Too many attempts.', { retry_after_seconds: 600 }),
    )
    renderLogin()
    const user = userEvent.setup()

    await user.type(await screen.findByLabelText('Email'), 'asha@example.com')
    await user.type(screen.getByLabelText('Password'), 'whatever')
    await user.click(screen.getByRole('button', { name: 'Sign in' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('Try again in 10 minute(s).')
  })

  it('switches to registration with the password rule', async () => {
    fetchMock.mockResolvedValue(error(401, 'UNAUTHORIZED', 'No active session.'))
    renderLogin()
    const user = userEvent.setup()

    await user.click(await screen.findByRole('button', { name: /create an account/i }))

    expect(screen.getByLabelText('Full name')).toBeInTheDocument()
    expect(screen.getByLabelText('Password')).toHaveAttribute('minLength', '12')
  })
})
