<script setup lang="ts">
// The video with what the analysis found drawn over it (players, ball, contacts, court), the same moment on the
// court's plan, and the contacts to jump to. Below, where each player went.
import { computed, onMounted, onUnmounted, reactive, ref, shallowRef } from 'vue'
import { useI18n } from 'vue-i18n'
import CourtPlan from '../components/CourtPlan.vue'
import { api, clock, type Contact, type Match, type Point, type Results } from '../lib/api'

const props = defineProps<{ match: Match }>()
const { t } = useI18n()
const results = shallowRef<Results | null>(null)
const error = ref('')
const video = ref<HTMLVideoElement>()
const canvas = ref<HTMLCanvasElement>()
const frame = ref(0)
const rate = ref(1)
const show = reactive({ players: true, ball: true, contacts: true, court: true })
const kinds = reactive<Record<Contact['kind'], boolean>>({ touch: true, bounce: true, turn: false })
const COLOURS = ['#4fd8ff', '#2f8fff', '#ffb547', '#ff6b6b', '#c792ea', '#5cf2a6']
const BALL = '#f6ff4d'
const TRAIL = 15 // frames
let drawing = 0

onMounted(async () => {
  try {
    results.value = await api.results(props.match.id)
  } catch (e) {
    error.value = (e as Error).message
  }
  const tick = () => {
    draw()
    drawing = requestAnimationFrame(tick)
  }
  tick()
})
onUnmounted(() => cancelAnimationFrame(drawing))

function draw() {
  const r = results.value
  const v = video.value
  const c = canvas.value
  if (!r || !v || !c) return
  const f = Math.min(r.frames - 1, Math.max(0, Math.floor(v.currentTime * r.fps + 0.001)))
  frame.value = f
  if (c.width !== r.size[0]) [c.width, c.height] = r.size
  const g = c.getContext('2d')!
  g.clearRect(0, 0, c.width, c.height)
  if (show.court) {
    g.strokeStyle = '#ff4d4d'
    g.lineWidth = 1.5
    g.beginPath()
    for (const [a, b] of r.picture_lines) {
      g.moveTo(...a)
      g.lineTo(...b)
    }
    g.stroke()
  }
  g.font = 'bold 18px sans-serif'
  if (show.players) {
    g.lineWidth = 2
    r.players.forEach((p, i) => {
      const box = p.boxes[f]
      if (!box) return
      g.strokeStyle = g.fillStyle = COLOURS[i]
      g.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1])
      g.fillText(String(i + 1), box[0], box[1] - 4)
    })
  }
  if (show.ball) {
    g.strokeStyle = BALL
    g.lineWidth = 2
    for (let k = Math.max(1, f - TRAIL); k <= f; k++) {
      const [a, b] = [r.ball[k - 1], r.ball[k]]
      if (!a[2] || !b[2]) continue
      g.globalAlpha = 1 - (f - k) / TRAIL
      g.beginPath()
      g.moveTo(a[0], a[1])
      g.lineTo(b[0], b[1])
      g.stroke()
    }
    g.globalAlpha = 1
    const [x, y, seen] = r.ball[f]
    if (seen) {
      g.beginPath()
      g.arc(x, y, 8, 0, 2 * Math.PI)
      g.stroke()
    }
  }
  if (show.contacts) {
    g.fillStyle = '#ff5cf0'
    for (const x of r.contacts) {
      if (!kinds[x.kind] || f < x.frame || f - x.frame > r.fps / 2) continue
      const who = x.player === null ? '' : ` ${x.player + 1}`
      g.fillText(t(`futnet.kind.${x.kind}`) + who, x.x + 10, x.y - 10)
    }
  }
}

function seek(seconds: number) {
  if (video.value) video.value.currentTime = Math.max(0, seconds)
}
const step = (frames: number) => {
  video.value?.pause()
  if (results.value) seek((frame.value + frames + 0.5) / results.value.fps)
}
function speed() {
  if (video.value) video.value.playbackRate = rate.value
}

const listed = computed(() => (results.value?.contacts || []).filter((c) => kinds[c.kind]))
/** the last contact passed */
const now = computed(() => listed.value.filter((c) => c.frame <= frame.value).pop())

const live = computed(() => {
  const r = results.value
  if (!r) return []
  const players = r.players.flatMap((p, i) => {
    const at = p.court[frame.value]
    return at ? [{ at, colour: COLOURS[i], r: 0.45, label: String(i + 1) }] : []
  })
  // the floor bounces of the last seconds, fading
  const bounces = r.contacts.flatMap((c) => {
    const age = (frame.value - c.frame) / r.fps
    return c.court && age >= 0 && age < 4 ? [{ at: c.court, colour: BALL, r: 0.22, opacity: 1 - age / 4 }] : []
  })
  return [...players, ...bounces]
})

/** where each player was, a few times a second */
const places = computed(() => {
  const r = results.value
  if (!r) return []
  const every = Math.max(1, Math.round(r.fps / 3))
  return r.players.map((p, i) =>
    p.court.flatMap((at, f) =>
      at && f % every === 0 ? [{ at: at as Point, colour: COLOURS[i], r: 0.28, opacity: 0.12 }] : [],
    ),
  )
})
</script>

<template>
  <p v-if="error" class="error-box">{{ error }}</p>
  <p v-else-if="!results" class="muted">{{ t('futnet.loading') }}</p>
  <div v-else class="view">
    <div class="columns">
      <div class="main">
        <div class="screen">
          <video
            ref="video"
            :src="api.videoUrl(match.id)"
            controls
            controlslist="nofullscreen"
            playsinline
            preload="auto"
            @loadeddata="speed"
          />
          <canvas ref="canvas" />
        </div>
        <div class="bar">
          <button class="btn sm" @click="seek((video?.currentTime || 0) - 5)">−5 s</button>
          <button class="btn sm" @click="step(-1)">{{ t('futnet.video.before') }}</button>
          <button class="btn sm" @click="step(1)">{{ t('futnet.video.after') }}</button>
          <button class="btn sm" @click="seek((video?.currentTime || 0) + 5)">+5 s</button>
          <select v-model.number="rate" :aria-label="t('futnet.video.speed')" @change="speed">
            <option v-for="s in [0.25, 0.5, 1, 2]" :key="s" :value="s">×{{ s }}</option>
          </select>
          <label v-for="(_, k) in show" :key="k">
            <input v-model="show[k]" type="checkbox" /> {{ t(`futnet.video.show.${k}`) }}
          </label>
        </div>
      </div>
      <aside class="panel">
        <CourtPlan :court="results.court" :lines="results.court_lines" :dots="live" />
        <div class="bar">
          <label v-for="(_, k) in kinds" :key="k">
            <input v-model="kinds[k]" type="checkbox" /> {{ t(`futnet.kinds.${k}`) }}
          </label>
        </div>
        <ul>
          <li v-for="c in listed" :key="c.frame" :class="{ on: c === now }">
            <button @click="seek(c.time_s - 1)">
              <span>{{ clock(c.time_s) }}</span>
              {{ t(`futnet.kind.${c.kind}`) }}
              <b v-if="c.player !== null" :style="{ color: COLOURS[c.player] }">{{ c.player + 1 }}</b>
            </button>
          </li>
        </ul>
      </aside>
    </div>
    <small class="muted">{{ t('futnet.limits') }}</small>

    <h2>{{ t('futnet.video.moves') }}</h2>
    <div class="moves">
      <div v-for="(dots, p) in places" :key="p" class="panel">
        <b :style="{ color: COLOURS[p] }">{{ t('futnet.video.player', { n: p + 1 }) }}</b>
        <CourtPlan :court="results.court" :lines="results.court_lines" :dots="dots" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.view {
  display: grid;
  gap: 14px;
}
.columns {
  display: grid;
  gap: 14px;
  grid-template-columns: minmax(0, 3fr) minmax(250px, 1fr);
  align-items: start;
}
@media (max-width: 900px) {
  .columns {
    grid-template-columns: 1fr;
  }
}
.screen {
  position: relative;
}
video {
  width: 100%;
  display: block;
}
canvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}
.bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 14px;
  align-items: center;
  margin-top: 8px;
  font-size: 14px;
}
.bar select {
  width: auto;
}
ul {
  list-style: none;
  margin: 8px 0 0;
  padding: 0;
  max-height: 320px;
  overflow: auto;
}
li button {
  width: 100%;
  display: flex;
  gap: 10px;
  padding: 4px 6px;
  background: none;
  border: 0;
  color: inherit;
  font: inherit;
  font-size: 14px;
  cursor: pointer;
}
li span {
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
li.on button {
  background: rgba(79, 216, 255, 0.12);
}
.moves {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fill, minmax(min(100%, 300px), 1fr));
}
</style>
