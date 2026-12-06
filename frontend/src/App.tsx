import { Link, Route, Routes } from 'react-router'

import { ProtectedLayout } from './components/Layout'
import { DocumentPage } from './pages/DocumentPage'
import { DocumentsPage } from './pages/DocumentsPage'
import { LoginPage } from './pages/LoginPage'

export function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route element={<ProtectedLayout />}>
        <Route index element={<DocumentsPage />} />
        <Route path="documents/:documentId" element={<DocumentPage />} />
      </Route>
      <Route
        path="*"
        element={
          <p className="center">
            Page not found. <Link to="/">Go to documents</Link>
          </p>
        }
      />
    </Routes>
  )
}
