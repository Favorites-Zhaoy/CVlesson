export const API_BASE = 'http://127.0.0.1:8000'

export interface BackendHealth {
  status: 'online' | 'offline'
  device?: string
  models?: string[]
}

export async function checkBackendHealth(): Promise<BackendHealth> {
  const ctrl = new AbortController()
  const timer = window.setTimeout(() => ctrl.abort(), 2000)
  try {
    const res = await fetch(`${API_BASE}/api/health`, { signal: ctrl.signal })
    if (!res.ok) return { status: 'offline' }
    const data = await res.json()
    return { status: 'online', device: data.device, models: data.models ?? [] }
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
    throw new Error(text || `HTTP ${res.status}`)
  }
  return (await res.json()) as T
}

export async function fetchExperimentJson<T>(chapter: 'ch1' | 'ch2' | 'ch3' | 'ch4'): Promise<T> {
  const res = await fetch(`./experiments/${chapter}/metrics.json`)
  if (!res.ok) {
    throw new Error(`无法加载 ${chapter} 实验数据 (${res.status})`)
  }
  return (await res.json()) as T
}

export function expImgUrl(chapter: 'ch1' | 'ch2' | 'ch3' | 'ch4', filename: string): string {
  return `./experiments/${chapter}/${filename}`
}
