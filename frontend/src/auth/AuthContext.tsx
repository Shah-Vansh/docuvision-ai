import { useQueryClient } from '@tanstack/react-query'
import { createContext, use, useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'

import { onSessionExpired, refreshSession, setAccessToken } from '../api/client'
import * as api from '../api/endpoints'
import type { User } from '../api/types'

type AuthState =
  | { status: 'loading'; user: null }
  | { status: 'signed-out'; user: null }
  | { status: 'signed-in'; user: User }

interface AuthContextValue {
  state: AuthState
  login: (email: string, password: string) => Promise<void>
  register: (email: string, password: string, fullName: string) => Promise<void>
  logout: () => Promise<void>
}

const AuthContext = createContext<AuthContextValue | null>(null)

export function AuthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<AuthState>({ status: 'loading', user: null })
  const queryClient = useQueryClient()

  const signOutLocally = useCallback(() => {
    setAccessToken(null)
    queryClient.clear() // never show one user's documents to the next
    setState({ status: 'signed-out', user: null })
  }, [queryClient])

  // On page load, restore the session from the refresh cookie if there is one.
  useEffect(() => {
    let cancelled = false
    void (async () => {
      const restored = await refreshSession()
      const user = restored ? await api.fetchMe().catch(() => null) : null
      if (cancelled) return
      setState(user ? { status: 'signed-in', user } : { status: 'signed-out', user: null })
    })()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => onSessionExpired(signOutLocally), [signOutLocally])

  const login = useCallback(async (email: string, password: string) => {
    await api.login(email, password)
    const user = await api.fetchMe()
    setState({ status: 'signed-in', user })
  }, [])

  const register = useCallback(
    async (email: string, password: string, fullName: string) => {
      await api.register(email, password, fullName)
      await login(email, password)
    },
    [login],
  )

  const logout = useCallback(async () => {
    try {
      await api.logout()
    } finally {
      signOutLocally()
    }
  }, [signOutLocally])

  const value = useMemo(() => ({ state, login, register, logout }), [state, login, register, logout])
  return <AuthContext value={value}>{children}</AuthContext>
}

// oxlint-disable-next-line react/only-export-components -- hook belongs with its provider
export function useAuth(): AuthContextValue {
  const context = use(AuthContext)
  if (!context) throw new Error('useAuth must be used inside <AuthProvider>')
  return context
}
