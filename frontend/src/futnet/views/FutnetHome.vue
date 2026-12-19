<script setup lang="ts">
// The futnet home: a new match from a video of the computer (or sent from this browser), and the matches.
import { computed, onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import { api, clock, type Format, type Match, type VideoFile } from '../lib/api'

const { t, d } = useI18n()
const router = useRouter()
const matches = ref<Match[] | null>(null)
const videos = ref<VideoFile[]>([])
const sending = ref<number | null>(null)
const busy = ref(false)
const error = ref('')
const form = reactive({ video: '', name: '', format: 'doubles' as Format })
const FORMATS: Format[] = ['singles', 'doubles', 'triples']
let timer: number | undefined

async function refresh() {
  try {
    matches.value = await api.matches()
  } catch (e) {
    error.value = (e as Error).message
  }
  clearTimeout(timer)
  timer = window.setTimeout(refresh, matches.value?.some((m) => m.job?.state === 'running') ? 3000 : 15000)
}
onMounted(async () => {
  refresh()
  videos.value = await api.videos().catch(() => [])
})
onUnmounted(() => clearTimeout(timer))

// the match takes the name of its video until one is typed
const named = ref(false)
watch(
  () => form.video,
  (path) => {
    if (!named.value) form.name = (path.split('/').pop() || '').replace(/\.[^.]+$/, '')
  },
)

async function send(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  error.value = ''
  sending.value = 0
  try {
    const done = await api.upload(file, (p) => (sending.value = p))
    videos.value = await api.videos()
    form.video = done.path
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    sending.value = null
    input.value = ''
  }
}

const ready = computed(() => !!form.video && sending.value === null)
async function create() {
  busy.value = true
  error.value = ''
  try {
    const { id } = await api.create({ ...form })
    router.push({ name: 'futnet-match', params: { id, tab: 'court' } })
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    busy.value = false
  }
}

async function remove(match: Match) {
  if (!confirm(t('futnet.home.confirmDelete', { name: match.name }))) return
  await api.remove(match.id).catch((e) => (error.value = (e as Error).message))
  refresh()
}
const tabOf = (m: Match) => (m.status === 'analysed' ? 'video' : m.status === 'ready' ? 'analysis' : 'court')
</script>

<template>
  <main class="container">
    <section class="hero">
      <h1>{{ t('futnet.home.title') }}</h1>
      <p class="muted">{{ t('futnet.home.subtitle') }}</p>
    </section>
    <p v-if="error" class="error-box">{{ error }}</p>

    <section class="panel form">
      <h2>{{ t('futnet.new.title') }}</h2>
      <label>
        {{ t('futnet.new.video') }}
        <select v-model="form.video">
          <option value="">{{ t('futnet.new.choose') }}</option>
          <option v-for="v in videos" :key="v.path" :value="v.path">{{ v.name }} ({{ v.size_mb }} Mo)</option>
        </select>
      </label>
      <label>
        {{ t('futnet.new.send') }}
        <input type="file" accept="video/*" :disabled="sending !== null" @change="send" />
      </label>
      <div v-if="sending !== null" class="progress thin"><div :style="{ width: sending * 100 + '%' }"></div></div>
      <small class="muted">{{ t('futnet.new.tips') }}</small>
      <div class="two">
        <label>
          {{ t('futnet.new.name') }}
          <input v-model="form.name" maxlength="80" @input="named = true" />
        </label>
        <label>
          {{ t('futnet.new.format') }}
          <select v-model="form.format">
            <option v-for="f in FORMATS" :key="f" :value="f">{{ t(`futnet.formats.${f}`) }}</option>
          </select>
        </label>
      </div>
      <div>
        <button class="btn primary" :disabled="!ready || busy" @click="create">{{ t('futnet.new.create') }}</button>
      </div>
    </section>

    <section class="matches">
      <h2>{{ t('futnet.home.matches') }}</h2>
      <p v-if="matches && !matches.length" class="muted">{{ t('futnet.home.empty') }}</p>
      <RouterLink
        v-for="m in matches || []"
        :key="m.id"
        class="panel match"
        :to="{ name: 'futnet-match', params: { id: m.id, tab: tabOf(m) } }"
      >
        <div>
          <b>{{ m.name }}</b>
          <small class="muted">
            {{ d(new Date(m.date), { dateStyle: 'medium' }) }} · {{ t(`futnet.formats.${m.format}`) }}
            <template v-if="m.summary"> · {{ clock(m.summary.duration_s) }}</template>
          </small>
        </div>
        <span v-if="m.job?.state === 'running'" class="badge processing">
          {{ Math.round(m.job.progress * 100) }} %
        </span>
        <span v-else class="badge" :class="m.status === 'analysed' ? 'done' : 'queued'">
          {{ t(`futnet.status.${m.status}`) }}
        </span>
        <button class="btn sm ghost danger" @click.prevent.stop="remove(m)">{{ t('futnet.home.delete') }}</button>
      </RouterLink>
    </section>
  </main>
</template>

<style scoped>
.hero h1 {
  font-size: clamp(28px, 4vw, 40px);
  margin: 20px 0 6px;
}
.form,
.matches {
  display: grid;
  gap: 12px;
  margin-top: 16px;
}
label {
  display: grid;
  gap: 4px;
  font-size: 14px;
  min-width: 0;
}
select,
input {
  max-width: 100%;
}
.two {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr));
}
.match {
  display: flex;
  align-items: center;
  gap: 14px;
  color: inherit;
}
.match > div {
  display: grid;
  flex: 1;
  min-width: 0;
}
.match:hover {
  border-color: var(--accent);
}
</style>
