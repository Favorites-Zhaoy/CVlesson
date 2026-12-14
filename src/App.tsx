import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import { HashRouter, Navigate, Route, Routes } from 'react-router-dom'
import { AppShell } from './components/layout/AppShell'
import { HomePage } from './pages/HomePage'
import { checkBackendHealth, hasCustomApiBase, type BackendHealth } from './lib/api'

const ChapterPage = lazy(() => import('./pages/ChapterPage').then(({ ChapterPage }) => ({ default: ChapterPage })))
const LiveLabPage = lazy(() => import('./pages/LiveLabPage').then(({ LiveLabPage }) => ({ default: LiveLabPage })))
const BenchmarksPage = lazy(() => import('./pages/BenchmarksPage').then(({ BenchmarksPage }) => ({ default: BenchmarksPage })))

export function App() {
  const [backend, setBackend] = useState<BackendHealth>({ status: 'offline' })

  const refreshBackend = useCallback(() => {
    checkBackendHealth().then(setBackend)
  }, [])

  useEffect(() => {
    const localHosts = ['localhost', '127.0.0.1', '[::1]']
    // 本机开发或已在实验台填写自定义后端地址时，自动检测一次；部署页可随时点“重新检测”。
    if (localHosts.includes(window.location.hostname) || hasCustomApiBase()) refreshBackend()
  }, [refreshBackend])

  return (
    <HashRouter>
      <AppShell backend={backend}>
        <Suspense fallback={<div role="status" className="p-8 text-center text-sm text-[#52514E]">正在加载页面…</div>}>
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/chapter" element={<Navigate to="/chapter/ch2" replace />} />
            <Route path="/chapter/:chapterId" element={<ChapterPage backend={backend} onRecheckBackend={refreshBackend} />} />
            <Route
              path="/live"
              element={<LiveLabPage backend={backend} onRecheckBackend={refreshBackend} />}
            />
            <Route path="/benchmarks" element={<BenchmarksPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </AppShell>
    </HashRouter>
  )
}

export default App
