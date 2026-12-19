<script setup lang="ts">
// A futnet match: its name and its tabs (the court, the analysis, the video). Looks again while it is analysed.
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute } from 'vue-router'
import MatchHead from '../../components/match/MatchHead.vue'
import MatchTabs from '../../components/match/MatchTabs.vue'
import { api, type Match } from '../lib/api'
import AnalysisTab from './AnalysisTab.vue'
import CourtTab from './CourtTab.vue'
import VideoTab from './VideoTab.vue'

const { t } = useI18n()
const route = useRoute()
const id = computed(() => String(route.params.id))
const TABS = ['court', 'analysis', 'video'] as const
const tab = computed(() => TABS.find((x) => x === route.params.tab) || 'analysis')
const match = ref<Match | null>(null)
const missing = ref('')
let timer: number | undefined

async function load() {
  try {
    match.value = await api.match(id.value)
    missing.value = ''
  } catch (e) {
    if (!match.value) missing.value = (e as Error).message
  }
  clearTimeout(timer)
  timer = window.setTimeout(load, match.value?.job?.state === 'running' ? 2000 : 15000)
}
onMounted(load)
watch(id, () => {
  match.value = null
  load()
})
onUnmounted(() => clearTimeout(timer))
</script>

<template>
  <main class="container" :class="{ wide: tab !== 'analysis' }">
    <div v-if="missing" class="error-box">{{ missing }}</div>
    <MatchHead
      :back="{ name: 'futnet-home' }"
      :back-label="t('futnet.back')"
      :kicker="match ? t(`futnet.formats.${match.format}`) : ''"
      :title="match?.name || id"
    />
    <MatchTabs
      :tabs="
        TABS.map((x) => ({ id: x, label: t(`futnet.tabs.${x}`), to: { name: 'futnet-match', params: { id, tab: x } } }))
      "
      :active="tab"
    />
    <template v-if="match">
      <p v-if="match.video.missing" class="error-box">{{ t('futnet.videoMissing', { name: match.video.name }) }}</p>
      <CourtTab v-else-if="tab === 'court'" :key="id" :match="match" @changed="load" />
      <AnalysisTab v-else-if="tab === 'analysis'" :key="id" :match="match" @changed="load" />
      <template v-else>
        <VideoTab v-if="match.status === 'analysed'" :key="id" :match="match" />
        <p v-else class="muted">{{ t('futnet.video.notYet') }}</p>
      </template>
    </template>
    <p v-else-if="!missing" class="muted">{{ t('futnet.loading') }}</p>
  </main>
</template>
