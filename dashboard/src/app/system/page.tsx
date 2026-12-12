"use client";

import React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Gauge,
  HardDrive,
  KeyRound,
  Layers,
  Zap,
} from "lucide-react";
import { useEventStream } from "@/context/EventStreamContext";
import { KeyStat } from "@/lib/types";

function KeySquare({ k }: { k: KeyStat }) {
  const statusStyles =
    k.status === "dead"
      ? "border-rose-500/60 bg-rose-950/50 text-rose-200"
      : k.status === "cooldown"
      ? "border-amber-500/60 bg-amber-950/45 text-amber-200"
      : "border-emerald-500/35 bg-emerald-950/25 text-emerald-200";

  const dotColor =
    k.status === "dead"
      ? "bg-rose-500"
      : k.status === "cooldown"
      ? "bg-amber-400 animate-pulse"
      : "bg-emerald-400";

  return (
    <div
      title={`${k.masked_key} · pool=${k.pool} · status=${k.status}${
        k.dead_reason ? ` (${k.dead_reason})` : ""
      }`}
      className={`flex flex-col justify-between rounded-xl border p-2.5 transition ${statusStyles}`}
    >
      <div className="flex items-center justify-between gap-1">
        <span className="font-mono text-xs font-bold">#{k.key_index}</span>
        <span className="rounded bg-slate-950/70 px-1.5 py-0.2 font-mono text-[9px] uppercase tracking-wider text-slate-300">
          {k.pool}
        </span>
      </div>

      <div className="my-2 flex items-center gap-1.5">
        <span className={`h-2 w-2 rounded-full ${dotColor}`} />
        <span className="text-[11px] font-semibold uppercase">
          {k.status === "cooldown"
            ? `${k.cooldown_remaining_s.toFixed(0)}s CD`
            : k.status}
        </span>
      </div>

      <div className="flex items-center justify-between border-t border-white/10 pt-1.5 font-mono text-[10px] opacity-85">
        <span>{k.calls_1m} rpm</span>
        <span>{k.tokens_today} tok</span>
      </div>
    </div>
  );
}

export default function SystemPage() {
  const { system } = useEventStream();

  if (!system) {
    return (
      <div className="flex h-64 items-center justify-center rounded-xl border border-slate-800 bg-slate-900/50 text-xs text-slate-400">
        Connecting to /ws/system telemetry stream...
      </div>
    );
  }

  const { pool, memory, vlm } = system;
  const memPct = Math.min(
    100,
    Math.round((memory.used_mb / Math.max(1, memory.total_mb)) * 100)
  );
  const slotIndices = Array.from({ length: pool.max_loaded }, (_, i) => i);

  return (
    <div className="space-y-5">
      {/* Header & Fallback Model Alert */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-100">
            System Architecture, Memory &amp; 20-Key Groq Router
          </h1>
          <p className="text-xs text-slate-400">
            Live 1 Hz telemetry (<code className="text-slate-300">/ws/system</code>) · 3-Slot LRU Specialist AgentPool · 8/12 Split Sticky Key Pools
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          {system.fallback_active ? (
            <div className="flex items-center gap-1.5 rounded-lg border border-amber-500/60 bg-amber-500/15 px-3 py-1.5 font-semibold text-amber-300">
              <AlertTriangle className="h-4 w-4 text-amber-400" />
              <span>
                FALLBACK MODEL ACTIVE: {vlm.active_model} (
                {system.fallback_reason || "primary unavailable"})
              </span>
            </div>
          ) : (
            <div className="flex items-center gap-1.5 rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-3 py-1.5 font-medium text-emerald-300">
              <CheckCircle2 className="h-4 w-4" />
              <span>Primary VLM: {vlm.active_model}</span>
            </div>
          )}
        </div>
      </div>

      {/* Top 4 KPI Cards */}
      <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 xl:grid-cols-4">
        {/* Card 1: LRU Pool Story */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Specialist Model Pool</span>
            <Layers className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-cyan-300">
              {pool.loaded_count} / {pool.max_loaded}
            </span>
            <span className="text-xs text-slate-400">
              loaded ·{" "}
              <strong className="text-emerald-300">
                {pool.ready_count} ready
              </strong>
            </span>
          </div>
          <p className="mt-1.5 text-[11px] text-slate-400">
            Spawns: {pool.spawned_total} · LRU Evictions: {pool.evicted_total}
          </p>
        </div>

        {/* Card 2: 8GB Mac Unified Memory */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Unified Memory ({memory.device.toUpperCase()})</span>
            <HardDrive className="h-4 w-4 text-violet-400" />
          </div>
          <div className="mt-2 flex items-baseline justify-between">
            <span className="text-2xl font-bold text-slate-100">
              {Math.round(memory.process_rss_mb)} MB
            </span>
            <span className="font-mono text-xs text-slate-400">
              ARGUS RSS · {Math.round(memory.free_mb)} MB free
            </span>
          </div>
          <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              style={{ width: `${memPct}%` }}
              className={`h-full transition-all ${
                memory.pressure === "critical"
                  ? "bg-rose-500"
                  : memory.pressure === "warning"
                  ? "bg-amber-400"
                  : "bg-cyan-400"
              }`}
            />
          </div>
        </div>

        {/* Card 3: VLM Throughput */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Groq VLM Calls / Min</span>
            <Zap className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-bold text-amber-300">
              {vlm.calls_per_min}
            </span>
            <span className="text-xs text-slate-400">
              rpm ({vlm.total_calls} session calls)
            </span>
          </div>
          <p className="mt-1.5 text-[11px] text-slate-400">
            Stage-1 Router: {vlm.router_pool.calls_1m} rpm · Stage-2 Verify:{" "}
            {vlm.verify_pool.calls_1m} rpm
          </p>
        </div>

        {/* Card 4: VLM Latency (p50 / p95) */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>VLM Latency (p50 / p95)</span>
            <Gauge className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2 font-mono">
            <span className="text-2xl font-bold text-emerald-300">
              {Math.round(vlm.p50_latency_ms)}ms
            </span>
            <span className="text-xs text-slate-400">
              p50 ·{" "}
              <strong className="text-slate-200">
                {Math.round(vlm.p95_latency_ms)}ms
              </strong>{" "}
              p95
            </span>
          </div>
          <p className="mt-1.5 truncate text-[11px] text-slate-400">
            4C Query LLM: {vlm.parser_model}
          </p>
        </div>
      </div>

      {/* 20-Key Health Grid */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-amber-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              20-Key Sticky Groq Pool Health ({vlm.keys.length} Keys Configured)
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs">
            <span className="flex items-center gap-1.5 text-emerald-300">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
              Healthy (
              {vlm.router_pool.healthy + vlm.verify_pool.healthy})
            </span>
            <span className="flex items-center gap-1.5 text-amber-300">
              <span className="h-2.5 w-2.5 rounded-full bg-amber-400" />
              Cooldown 429 (
              {vlm.router_pool.cooldown + vlm.verify_pool.cooldown})
            </span>
            <span className="flex items-center gap-1.5 text-rose-300">
              <span className="h-2.5 w-2.5 rounded-full bg-rose-500" />
              Dead 401/403 ({vlm.router_pool.dead + vlm.verify_pool.dead})
            </span>
          </div>
        </div>

        {vlm.placeholder_keys_remaining > 0 && !system.mock && (
          <div className="mb-3 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
            Note: {vlm.placeholder_keys_remaining} placeholder slots remain in{" "}
            <code>keys.json</code>. Replace them with real <code>gsk_...</code>{" "}
            keys and run <code>python scripts/test_keys.py</code> before going
            live.
          </div>
        )}

        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-10">
          {vlm.keys.map((k) => (
            <KeySquare key={k.key_index} k={k} />
          ))}
        </div>
      </div>

      {/* Memory Story: 3 Active LRU Slots vs 18 Registered Ready Models */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left: 3 Active RAM Slots */}
        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/75 p-4 lg:col-span-4">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              Active Specialist RAM Slots (Max {pool.max_loaded})
            </h2>
          </div>
          <p className="text-xs text-slate-400">
            Only models requested by Stage-1 VLM occupy RAM. Unused specialists
            evict via LRU so 6 cameras run smoothly within 8GB unified memory.
          </p>

          <div className="space-y-2.5 pt-1">
            {slotIndices.map((idx) => {
              const keyName = pool.loaded_keys[idx];
              const pins = keyName ? pool.loaded[keyName] || [] : [];
              return (
                <div
                  key={idx}
                  className={`rounded-xl border p-3 ${
                    keyName
                      ? "border-cyan-500/40 bg-cyan-950/20"
                      : "border-dashed border-slate-800 bg-slate-950/50"
                  }`}
                >
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono text-[11px] text-slate-400">
                      SLOT #{idx + 1}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        keyName
                          ? "bg-cyan-500/20 text-cyan-300"
                          : "bg-slate-800 text-slate-500"
                      }`}
                    >
                      {keyName ? "LOADED IN RAM" : "FREE SLOT"}
                    </span>
                  </div>
                  <div className="mt-1.5 truncate font-mono text-xs font-semibold text-slate-100">
                    {keyName || "Available for on-demand spawn"}
                  </div>
                  {keyName && (
                    <div className="mt-1 text-[11px] text-slate-400">
                      Active camera lease:{" "}
                      {pins.length > 0 ? pins.join(", ") : "warm standby"}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Right: All 18 Registered Models in models.yaml */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4 lg:col-span-8">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-100">
              Registered Specialist Catalog ({pool.ready_count} Models in{" "}
              <code className="text-slate-300">models.yaml</code>)
            </h2>
            <span className="text-xs text-slate-400">
              Cyan = Resident in Pool · Emerald = Ready on Disk
            </span>
          </div>

          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-3">
            {pool.models.map((m) => (
              <div
                key={m.name}
                className={`flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs ${
                  m.loaded
                    ? "border-cyan-500/50 bg-cyan-500/10 text-cyan-100"
                    : "border-slate-800 bg-slate-950/70 text-slate-300"
                }`}
              >
                <div className="min-w-0">
                  <div className="truncate font-medium" title={m.name}>
                    {m.name}
                  </div>
                  <div className="font-mono text-[10px] text-slate-500">
                    {m.kind} · {m.severity}
                    {m.stateful ? " · stateful" : ""}
                  </div>
                </div>
                <span
                  className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                    m.loaded
                      ? "bg-cyan-400/20 text-cyan-300 ring-1 ring-cyan-400/40"
                      : "bg-emerald-500/15 text-emerald-300"
                  }`}
                >
                  {m.loaded ? "loaded" : "ready"}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
