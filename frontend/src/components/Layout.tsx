import { Link, Navigate, Outlet } from 'react-router'

import { useAuth } from '../auth/AuthContext'

/** Shell for signed-in pages; sends everyone else to the sign-in page. */
export function ProtectedLayout() {
  const { state, logout } = useAuth()

  if (state.status === 'loading') return <p className="center muted">Loading…</p>
  if (state.status === 'signed-out') return <Navigate to="/login" replace />

  return (
    <div className="app">
      <header className="topbar">
        <Link to="/" className="brand">
          DocuVision
        </Link>
        <div className="topbar-right">
          <span className="muted">{state.user.email}</span>
          <button type="button" className="button secondary" onClick={() => void logout()}>
            Sign out
          </button>
        </div>
      </header>
      <main className="content">
        <Outlet />
      </main>
    </div>
  )
}
