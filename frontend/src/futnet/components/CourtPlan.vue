<script setup lang="ts">
// The court seen from above, end A on the left: its lines, then what the page draws on it, in metres (x across the
// court, y along it). Seen from end A looking at B (to the right), the left sideline is at the top.
import type { Line, Point } from '../lib/api'

const props = defineProps<{
  court: { width: number; length: number; net_y: number }
  lines: Line[]
  dots?: { at: Point; colour: string; r?: number; label?: string; title?: string; opacity?: number }[]
}>()
const emit = defineEmits<{ pick: [index: number] }>()
const M = 3.6 // room around the court, where servers stand
const isNet = (l: Line) => l[0][1] === props.court.net_y && l[1][1] === props.court.net_y
</script>

<template>
  <svg :viewBox="`${-M} ${-2} ${court.length + 2 * M} ${court.width + 4}`" class="plan">
    <rect :x="0" :y="0" :width="court.length" :height="court.width" class="floor" />
    <line
      v-for="(l, i) in lines"
      :key="i"
      :x1="l[0][1]"
      :y1="l[0][0]"
      :x2="l[1][1]"
      :y2="l[1][0]"
      :class="{ net: isNet(l) }"
    />
    <text :x="-0.3" :y="-0.6" text-anchor="end">A</text>
    <text :x="court.length + 0.3" :y="-0.6">B</text>
    <g v-for="(d, i) in dots" :key="i" :opacity="d.opacity ?? 1" @click="emit('pick', i)">
      <circle :cx="d.at[1]" :cy="d.at[0]" :r="d.r ?? 0.35" :fill="d.colour">
        <title v-if="d.title">{{ d.title }}</title>
      </circle>
      <text v-if="d.label" :x="d.at[1]" :y="d.at[0] + 0.19" text-anchor="middle" class="label">{{ d.label }}</text>
    </g>
  </svg>
</template>

<style scoped>
.plan {
  width: 100%;
  display: block;
}
.floor {
  fill: rgba(79, 216, 255, 0.07);
}
line {
  stroke: var(--muted);
  stroke-width: 0.07;
}
line.net {
  stroke: var(--text);
  stroke-width: 0.16;
}
text {
  fill: var(--muted);
  font-size: 0.8px;
  font-weight: 700;
}
text.label {
  fill: #04121c;
  font-size: 0.52px;
  pointer-events: none;
}
circle {
  cursor: pointer;
}
</style>
