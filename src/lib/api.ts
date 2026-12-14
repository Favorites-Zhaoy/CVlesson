export const DEFAULT_API_BASE = 'http://127.0.0.1:8000'
const API_BASE_KEY = 'cv_api_base'

/** 后端地址：优先读取 localStorage 中的 cv_api_base（远程 GPU 隧道或局域网服务），否则使用本机 8000 端口。 */
export function getApiBase(): string {
  try {
    const saved = window.localStorage.getItem(API_BASE_KEY)?.trim()
    if (saved) return saved.replace(/\/+$/, '')
  } catch { /* Storage can be unavailable in private mode. */ }
  return DEFAULT_API_BASE
}

export function setApiBase(value: string | null) {
  try {
    const next = value?.trim().replace(/\/+$/, '')
    if (next && next !== DEFAULT_API_BASE) window.localStorage.setItem(API_BASE_KEY, next)
    else window.localStorage.removeItem(API_BASE_KEY)
  } catch { /* Ignore storage failures; the default address still works. */ }
}

export function hasCustomApiBase() {
  return getApiBase() !== DEFAULT_API_BASE
}

export interface BackendHealth {
  status: 'online' | 'offline'
  device?: string
  models?: string[]
  capabilities?: Record<string, boolean>
  engines?: Record<string, string>
}

export type AdvancedChapter = 'ch5' | 'ch6' | 'ch7' | 'ch8'
export type ExperimentChapter = 'ch1' | 'ch2' | 'ch3' | 'ch4' | AdvancedChapter

export async function checkBackendHealth(): Promise<BackendHealth> {
  const ctrl = new AbortController()
  const timer = window.setTimeout(() => ctrl.abort(), 2500)
  try {
    const res = await fetch(`${getApiBase()}/api/health`, { signal: ctrl.signal })
    if (!res.ok) return { status: 'offline' }
    const data = await res.json()
    return { status: 'online', device: data.device, models: data.models ?? [], capabilities: data.capabilities, engines: data.engines }
  } catch {
    return { status: 'offline' }
  } finally {
    window.clearTimeout(timer)
  }
}

export async function postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  return requestJson<T>('POST', path, body, signal)
}

export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  return requestJson<T>('GET', path, undefined, signal)
}

export async function deleteJson<T>(path: string): Promise<T> {
  return requestJson<T>('DELETE', path)
}

async function requestJson<T>(method: 'GET' | 'POST' | 'DELETE', path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`${getApiBase()}${path}`, {
    method,
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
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
