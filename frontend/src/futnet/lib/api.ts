/** The calls to the futnet routes of the NitoMatch server (backend/nitomatch/sports/futnet/api.py). */
import { i18n } from '../../i18n'

const API = '/api/futnet'

export type Format = 'singles' | 'doubles' | 'triples'
export type Point = [number, number]
export type Line = [Point, Point]

export interface VideoFile {
  path: string
  name: string
  size_mb: number
}

export interface Job {
  state: 'running' | 'done' | 'failed' | 'cancelled'
  progress: number
  error: string | null
  duration_s: number
  log: string[]
}

export interface Match {
  id: string
  name: string
  date: string
  format: Format
  status: 'new' | 'ready' | 'analysed'
  video: { name: string; missing: boolean }
  marks: Record<string, Point>
  /** sizes and lines of the court in metres; `marks`: the points of the floor that can be clicked */
  court: { width: number; length: number; net_y: number; lines: Line[]; marks: Record<string, Point> }
  /** the court was marked again since the results were computed */
  stale: boolean
  summary: {
    duration_s: number
    players_seen: number[]
    ball_seen: number
    contacts: Record<Contact['kind'], number>
  } | null
  job: Job | null
}

export interface Contact {
  frame: number
  time_s: number
  kind: 'touch' | 'bounce' | 'turn'
  x: number
  y: number
  player: number | null
  court: Point | null
}

export interface Results {
  fps: number
  frames: number
  size: [number, number]
  court: { width: number; length: number; net_y: number }
  court_lines: Line[]
  picture_lines: Line[]
  players: { side: 'A' | 'B'; court: (Point | null)[]; boxes: ([number, number, number, number] | null)[] }[]
  /** x, y in picture pixels, and 1 where seen, 2 where filled in, 0 elsewhere */
  ball: [number, number, number][]
  contacts: Contact[]
}

export interface Fit {
  lines: Line[]
  errors: Record<string, number | null>
}

async function call<T>(method: string, url: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { 'Accept-Language': i18n.global.locale.value }
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  const response = await fetch(url, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) })
  const data = await response.json().catch(() => ({}))
  if (!response.ok)
    throw new Error(typeof data.detail === 'string' ? data.detail : `${response.status} ${response.statusText}`)
  return data as T
}

const m = (id: string) => `${API}/matches/${encodeURIComponent(id)}`

export const api = {
  videos: () => call<VideoFile[]>('GET', `${API}/videos`),
  matches: () => call<Match[]>('GET', `${API}/matches`),
  match: (id: string) => call<Match>('GET', m(id)),
  create: (data: { name: string; video: string; format: Format }) =>
    call<{ id: string }>('POST', `${API}/matches`, data),
  remove: (id: string) => call<{ ok: boolean }>('DELETE', m(id)),
  fit: (id: string, marks: Record<string, Point>, size: Point) => call<Fit>('POST', `${m(id)}/fit`, { marks, size }),
  saveMarks: (id: string, marks: Record<string, Point>, size: Point) =>
    call<Fit>('PUT', `${m(id)}/marks`, { marks, size }),
  analyse: (id: string) => call<Job>('POST', `${m(id)}/analyse`),
  cancel: (id: string) => call<Job>('POST', `${m(id)}/cancel`),
  results: (id: string) => call<Results>('GET', `${m(id)}/results`),
  frameUrl: (id: string, t: number) => `${m(id)}/frame?t=${t}`,
  videoUrl: (id: string) => `${m(id)}/video`,

  /** a video sent from this browser to the computer, with its progress (0..1) */
  upload(file: File, onProgress: (share: number) => void): Promise<{ path: string; name: string }> {
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest()
      request.open('PUT', `${API}/upload?name=${encodeURIComponent(file.name)}`)
      request.setRequestHeader('Accept-Language', i18n.global.locale.value)
      request.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total)
      request.onload = () => {
        let data: { detail?: string; path?: string; name?: string } = {}
        try {
          data = JSON.parse(request.responseText || '{}')
        } catch {
          /* not JSON: the status says it */
        }
        if (request.status < 300) resolve(data as { path: string; name: string })
        else reject(new Error(data.detail || request.statusText))
      }
      request.onerror = () => reject(new Error(i18n.global.t('futnet.new.interrupted')))
      request.send(file)
    })
  },
}

/** "3:07" for a time in seconds. */
export const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
