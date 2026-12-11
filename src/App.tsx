import { useCallback, useEffect, useState } from 'react'
import { HashRouter, Navigate, Route, Routes } from 'react-router-dom'
import { AppShell } from './components/layout/AppShell'
import { HomePage } from './pages/HomePage'
import { ChapterPage } from './pages/ChapterPage'
import { LiveLabPage } from './pages/LiveLabPage'
import { BenchmarksPage } from './pages/BenchmarksPage'
import { checkBackendHealth, type BackendHealth } from './lib/api'

export function App() {
  const [backend, setBackend] = useState<BackendHealth>({ status: 'offline' })

  const refreshBackend = useCallback(() => {
    checkBackendHealth().then(setBackend)
  }, [])

  useEffect(() => {
    refreshBackend()
  }, [refreshBackend])

  return (
    <HashRouter>
      <AppShell backend={backend}>
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/chapter" element={<Navigate to="/chapter/ch2" replace />} />
          <Route path="/chapter/:chapterId" element={<ChapterPage />} />
          <Route
            path="/live"
            element={<LiveLabPage backend={backend} onRecheckBackend={refreshBackend} />}
          />
          <Route path="/benchmarks" element={<BenchmarksPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AppShell>
    </HashRouter>
  )
}

export default App
