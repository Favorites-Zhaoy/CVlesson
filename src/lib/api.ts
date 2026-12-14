export const API_BASE = 'http://127.0.0.1:8000'

export interface BackendHealth {
  status: 'online' | 'offline'
  device?: string
  models?: string[]
  capabilities?: Record<string, boolean>
}

export type AdvancedChapter = 'ch5' | 'ch6' | 'ch7' | 'ch8'
type ExperimentChapter = 'ch1' | 'ch2' | 'ch3' | 'ch4' | AdvancedChapter

export async function checkBackendHealth(): Promise<BackendHealth> {
  const ctrl = new AbortController()
  const timer = window.setTimeout(() => ctrl.abort(), 2000)
  try {
    const res = await fetch(`${API_BASE}/api/health`, { signal: ctrl.signal })
    if (!res.ok) return { status: 'offline' }
    const data = await res.json()
    return { status: 'online', device: data.device, models: data.models ?? [], capabilities: data.capabilities }
  } catch {
    return { status: 'offline' }
  } finally {
    window.clearTimeout(timer)
  }
}

export async function postJson<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const text = await res.text()
    let message = text || `HTTP ${res.status}`
    try {
      const data = JSON.parse(text)
      if (typeof data?.detail === 'string') message = data.detail
    } catch { /* Plain-text responses already have a message. */ }
    throw new Error(message)
  }
  return (await res.json()) as T
}

export async function fetchExperimentJson<T>(chapter: ExperimentChapter, filename = 'metrics.json', signal?: AbortSignal): Promise<T> {
  const res = await fetch(expImgUrl(chapter, filename), { signal })
  if (!res.ok) {
    throw new Error(`无法加载 ${chapter} 实验数据 (${res.status})`)
  }
  return (await res.json()) as T
}

export function expImgUrl(chapter: ExperimentChapter, filename: string): string {
  return `./experiments/${chapter}/${filename}`
}
