<script setup lang="ts">
// The analysis of a match: start it, follow it, stop it, and what it found in figures.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { api, clock, type Match } from '../lib/api'

const props = defineProps<{ match: Match }>()
const emit = defineEmits<{ changed: [] }>()
const { t } = useI18n()
const error = ref('')
const job = computed(() => props.match.job)
const running = computed(() => job.value?.state === 'running')
const percent = (share: number) => `${Math.round(share * 100)} %`

async function act(what: () => Promise<unknown>) {
  error.value = ''
  try {
    await what()
  } catch (e) {
    error.value = (e as Error).message
  }
  emit('changed')
}
</script>

<template>
  <div class="analysis">
    <p v-if="error" class="error-box">{{ error }}</p>
    <section class="panel">
      <p v-if="match.status === 'new'">{{ t('futnet.analysis.markFirst') }}</p>
      <template v-else-if="running && job">
        <b>{{ t('futnet.analysis.running', { pct: percent(job.progress) }) }}</b>
        <div class="progress"><div :style="{ width: percent(job.progress) }"></div></div>
        <small class="muted">{{ t('futnet.analysis.since', { time: clock(job.duration_s) }) }}</small>
        <div>
          <button class="btn danger" @click="act(() => api.cancel(match.id))">{{ t('futnet.analysis.stop') }}</button>
        </div>
      </template>
      <template v-else>
        <p v-if="match.stale" class="error-box">{{ t('futnet.analysis.stale') }}</p>
        <p v-if="job?.state === 'failed'" class="error-box">{{ t('futnet.analysis.failed') }} {{ job.error }}</p>
        <p class="muted">{{ t('futnet.analysis.long') }}</p>
        <div>
          <button class="btn primary" :disabled="match.video.missing" @click="act(() => api.analyse(match.id))">
            {{ t(match.status === 'analysed' ? 'futnet.analysis.again' : 'futnet.analysis.start') }}
          </button>
        </div>
      </template>
      <details v-if="job?.log.length">
        <summary>{{ t('futnet.analysis.log') }}</summary>
        <pre>{{ job.log.join('\n') }}</pre>
      </details>
    </section>

    <section v-if="match.summary" class="panel">
      <h2>{{ t('futnet.analysis.found') }}</h2>
      <div class="figures">
        <div v-for="(share, p) in match.summary.players_seen" :key="p">
          <b>{{ percent(share) }}</b><small>{{ t('futnet.analysis.playerSeen', { n: p + 1 }) }}</small>
        </div>
        <div>
          <b>{{ percent(match.summary.ball_seen) }}</b><small>{{ t('futnet.analysis.ballSeen') }}</small>
        </div>
        <div v-for="(n, kind) in match.summary.contacts" :key="kind">
          <b>{{ n }}</b><small>{{ t(`futnet.kinds.${kind}`) }}</small>
        </div>
      </div>
      <small class="muted">{{ t('futnet.limits') }}</small>
    </section>
  </div>
</template>

<style scoped>
.analysis,
.panel {
  display: grid;
  gap: 12px;
}
.figures {
  display: flex;
  flex-wrap: wrap;
  gap: 24px;
}
.figures div {
  display: grid;
}
.figures b {
  font-size: 24px;
  font-variant-numeric: tabular-nums;
}
pre {
  overflow: auto;
  font-size: 12px;
}
</style>
