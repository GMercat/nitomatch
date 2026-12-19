<script setup lang="ts">
// The court marked on a picture of the video: choose a point of the plan, click where it is on the picture. From
// four points of the floor the server draws the court back on the picture: it must follow the painted lines.
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import CourtPlan from '../components/CourtPlan.vue'
import { api, type Fit, type Match, type Point } from '../lib/api'

const props = defineProps<{ match: Match }>()
const emit = defineEmits<{ changed: [] }>()
const { t } = useI18n()
const router = useRouter()

const names = computed(() => Object.keys(props.match.court.marks))
const marks = ref<Record<string, Point>>({ ...props.match.marks })
const current = ref(names.value.find((n) => !marks.value[n]) || names.value[0])
const at = ref(10)
const size = ref<Point | null>(null)
const fit = ref<Fit | null>(null)
const error = ref('')
const busy = ref(false)
const count = computed(() => Object.keys(marks.value).length)

function loaded(event: Event) {
  const img = event.target as HTMLImageElement
  size.value = [img.naturalWidth, img.naturalHeight]
}

let asked = 0
watch(
  [marks, size],
  async () => {
    const turn = ++asked
    fit.value = null
    error.value = ''
    if (count.value < 4 || !size.value) return
    try {
      const found = await api.fit(props.match.id, marks.value, size.value)
      if (turn === asked) fit.value = found
    } catch (e) {
      if (turn === asked) error.value = (e as Error).message
    }
  },
  { deep: true },
)

function click(event: MouseEvent) {
  if (!size.value) return
  const box = (event.currentTarget as SVGElement).getBoundingClientRect()
  const x = ((event.clientX - box.left) / box.width) * size.value[0]
  const y = ((event.clientY - box.top) / box.height) * size.value[1]
  marks.value = { ...marks.value, [current.value]: [Math.round(x), Math.round(y)] }
  current.value = names.value.find((n) => !marks.value[n]) || current.value
}
function drop(name: string) {
  const { [name]: _, ...rest } = marks.value
  marks.value = rest
  current.value = name
}

const dots = computed(() =>
  names.value.map((name) => ({
    at: props.match.court.marks[name],
    colour: name === current.value ? '#ffb547' : marks.value[name] ? '#5cf2a6' : '#6b7a89',
    r: name === current.value ? 0.55 : 0.4,
    title: t(`futnet.marks.${name}`),
  })),
)

async function save() {
  if (!size.value) return
  busy.value = true
  try {
    await api.saveMarks(props.match.id, marks.value, size.value)
    emit('changed')
    router.push({ name: 'futnet-match', params: { id: props.match.id, tab: 'analysis' } })
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div class="court">
    <p class="muted">{{ t('futnet.court.help') }}</p>
    <div class="columns">
      <div class="picture">
        <img :src="api.frameUrl(match.id, at)" alt="" @load="loaded" />
        <svg v-if="size" :viewBox="`0 0 ${size[0]} ${size[1]}`" @click="click">
          <line v-for="(l, i) in fit?.lines" :key="i" :x1="l[0][0]" :y1="l[0][1]" :x2="l[1][0]" :y2="l[1][1]" />
          <g v-for="(p, name) in marks" :key="name">
            <circle :cx="p[0]" :cy="p[1]" r="5" />
          </g>
          <circle v-if="marks[current]" class="current" :cx="marks[current][0]" :cy="marks[current][1]" r="9" />
        </svg>
      </div>
      <aside class="panel">
        <label>
          {{ t('futnet.court.at') }}
          <input v-model.number.lazy="at" type="number" min="0" step="5" />
        </label>
        <CourtPlan :court="match.court" :lines="match.court.lines" :dots="dots" @pick="(i) => (current = names[i])" />
        <b>{{ t('futnet.court.click', { mark: t(`futnet.marks.${current}`) }) }}</b>
        <ul>
          <li v-for="name in names" :key="name" :class="{ on: name === current }" @click="current = name">
            <span :class="{ muted: !marks[name] }">{{ marks[name] ? '✓' : '○' }} {{ t(`futnet.marks.${name}`) }}</span>
            <small v-if="fit?.errors[name] != null" class="muted">{{ fit.errors[name] }} px</small>
            <button v-if="marks[name]" class="btn sm ghost" :title="t('futnet.court.remove')" @click.stop="drop(name)">
              ✕
            </button>
          </li>
        </ul>
        <small class="muted">{{ t('futnet.court.check') }}</small>
        <p v-if="error" class="error-box">{{ error }}</p>
        <button class="btn primary" :disabled="!fit || busy" @click="save">{{ t('futnet.court.save') }}</button>
      </aside>
    </div>
  </div>
</template>

<style scoped>
.columns {
  display: grid;
  gap: 14px;
  grid-template-columns: minmax(0, 3fr) minmax(260px, 1fr);
  align-items: start;
}
@media (max-width: 860px) {
  .columns {
    grid-template-columns: 1fr;
  }
}
.picture {
  position: relative;
}
.picture img {
  width: 100%;
  display: block;
}
.picture svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  cursor: crosshair;
}
line {
  stroke: #ff4d4d;
  stroke-width: 2;
}
circle {
  fill: #5cf2a6;
}
circle.current {
  fill: none;
  stroke: #ffb547;
  stroke-width: 2;
}
aside {
  display: grid;
  gap: 10px;
}
ul {
  list-style: none;
  margin: 0;
  padding: 0;
  font-size: 14px;
}
li {
  display: flex;
  align-items: center;
  gap: 8px;
  cursor: pointer;
  min-height: 28px;
}
li span {
  flex: 1;
}
li.on {
  color: var(--accent);
}
</style>
