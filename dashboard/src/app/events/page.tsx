"use client";

import React, { useMemo, useState } from "react";
import {
  CheckCircle2,
  Clock,
  Eye,
  Filter,
  KeyRound,
  Search,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { useEventStream } from "@/context/EventStreamContext";
import {
  ArgusEvent,
  EventKind,
  EventSeverity,
  formatTimeShort,
  resolveEvidenceUrl,
} from "@/lib/types";
import { ModalDialog } from "@/components/ModalDialog";

function badgeStyle(ev: ArgusEvent): { label: string; cls: string } {
  if (ev.kind === "suppressed") {
    return {
      label: "SUPPRESSED · FALSE POSITIVE FILTERED",
      cls: "border-emerald-500/40 bg-emerald-500/15 text-emerald-300",
    };
  }
  if (ev.kind === "search_match") {
    return {
      label: "LIVE SEARCH MATCH",
      cls: "border-cyan-500/45 bg-cyan-500/15 text-cyan-300",
    };
  }
  if (ev.kind === "identity_sighting") {
    return {
      label: "IDENTITY SIGHTING",
      cls: "border-violet-500/45 bg-violet-500/15 text-violet-300",
    };
  }
  if (ev.kind === "system") {
    return {
      label: "SYSTEM",
      cls: "border-slate-700 bg-slate-800/90 text-slate-300",
    };
  }
  if (ev.severity === "critical") {
    return {
      label: "CRITICAL THREAT",
      cls: "border-red-500/50 bg-red-500/20 text-red-300",
    };
  }
  if (ev.severity === "warning") {
    return {
      label: "WARNING",
      cls: "border-amber-500/50 bg-amber-500/20 text-amber-300",
    };
  }
  return {
    label: "INFO",
    cls: "border-sky-500/40 bg-sky-500/15 text-sky-300",
  };
}

export default function EventsFeedPage() {
  const { events, cameras } = useEventStream();

  const [cameraFilter, setCameraFilter] = useState<string>("all");
  const [kindFilter, setKindFilter] = useState<EventKind | "all">("all");
  const [severityFilter, setSeverityFilter] = useState<EventSeverity | "all">(
    "all"
  );
  const [textQuery, setTextQuery] = useState("");
  const [selectedEvent, setSelectedEvent] = useState<ArgusEvent | null>(null);

  const cameraOptions = useMemo(() => {
    const ids = new Set<string>(cameras.map((c) => c.id));
    for (const e of events) {
      if (e.camera_id && e.camera_id !== "system") ids.add(e.camera_id);
    }
    return Array.from(ids).sort();
  }, [cameras, events]);

  const filteredEvents = useMemo(() => {
    const q = textQuery.trim().toLowerCase();
    return events.filter((ev) => {
      if (cameraFilter !== "all" && ev.camera_id !== cameraFilter) return false;
      if (kindFilter !== "all" && ev.kind !== kindFilter) return false;
      if (severityFilter !== "all" && ev.severity !== severityFilter)
        return false;
      if (q) {
        const hay = `${ev.type} ${ev.description} ${ev.model} ${ev.camera_id}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [events, cameraFilter, kindFilter, severityFilter, textQuery]);

  const counts = useMemo(() => {
    return {
      total: events.length,
      threats: events.filter((e) => e.kind === "threat").length,
      suppressed: events.filter((e) => e.kind === "suppressed").length,
      matches: events.filter(
        (e) => e.kind === "search_match" || e.kind === "identity_sighting"
      ).length,
    };
  }, [events]);

  return (
    <div className="space-y-4">
      {/* Header & Quick Metrics */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-100">
            Live Intelligence &amp; Verification Feed
          </h1>
          <p className="text-xs text-slate-400">
            Real-time WebSocket stream (<code className="text-slate-300">/ws/events</code>) with 10s deduplication and Stage-2 VLM false-positive filtering
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="rounded-lg border border-red-500/35 bg-red-500/10 px-2.5 py-1 text-red-300">
            Confirmed Threats: <strong>{counts.threats}</strong>
          </span>
          <span className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
            False Positives Filtered: <strong>{counts.suppressed}</strong>
          </span>
          <span className="rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-1 text-cyan-300">
            Search Sightings: <strong>{counts.matches}</strong>
          </span>
        </div>
      </div>

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center gap-2.5 rounded-xl border border-slate-800 bg-slate-900/70 p-3">
        <div className="flex items-center gap-1.5 text-xs font-medium text-slate-400">
          <Filter className="h-3.5 w-3.5" />
          <span>Filters:</span>
        </div>

        <select
          value={cameraFilter}
          onChange={(e) => setCameraFilter(e.target.value)}
          aria-label="Filter by camera"
          className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
        >
          <option value="all">All Cameras</option>
          {cameraOptions.map((cid) => (
            <option key={cid} value={cid}>
              {cid}
            </option>
          ))}
        </select>

        <select
          value={kindFilter}
          onChange={(e) => setKindFilter(e.target.value as EventKind | "all")}
          aria-label="Filter by event kind"
          className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
        >
          <option value="all">All Kinds ({counts.total})</option>
          <option value="threat">Confirmed Threats ({counts.threats})</option>
          <option value="suppressed">
            Suppressed False Positives ({counts.suppressed})
          </option>
          <option value="search_match">Search Matches</option>
          <option value="identity_sighting">Identity Sightings</option>
          <option value="system">System Logs</option>
        </select>

        <select
          value={severityFilter}
          onChange={(e) =>
            setSeverityFilter(e.target.value as EventSeverity | "all")
          }
          aria-label="Filter by severity"
          className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-cyan-500 focus:outline-none"
        >
          <option value="all">All Severities</option>
          <option value="critical">Critical</option>
          <option value="warning">Warning</option>
          <option value="info">Info</option>
        </select>

        <div className="relative ml-auto min-w-[210px] flex-1 sm:max-w-xs">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
          <input
            type="text"
            value={textQuery}
            onChange={(e) => setTextQuery(e.target.value)}
            placeholder="Filter type, VLM reason, model..."
            className="w-full rounded-lg border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
          />
        </div>
      </div>

      {/* Event Cards List */}
      {filteredEvents.length === 0 ? (
        <div className="flex h-60 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/30 text-center">
          <ShieldAlert className="mb-2 h-7 w-7 text-slate-500" />
          <p className="text-sm font-medium text-slate-300">
            No matching events yet
          </p>
          <p className="mt-0.5 text-xs text-slate-500">
            Events stream here automatically as Stage-2 VLM verifies specialist detections.
          </p>
        </div>
      ) : (
        <div className="space-y-2.5">
          {filteredEvents.map((ev) => {
            const b = badgeStyle(ev);
            const thumbUrl = resolveEvidenceUrl(
              ev.evidence.crop || ev.evidence.frame
            );
            const hasVlm = ev.vlm && ev.vlm.model && ev.vlm.model !== "none";

            return (
              <div
                key={ev.id}
                onClick={() => setSelectedEvent(ev)}
                className={`flex cursor-pointer flex-col gap-3 rounded-xl border p-3 transition sm:flex-row sm:items-center ${
                  ev.kind === "suppressed"
                    ? "border-slate-800/90 bg-slate-900/45 hover:border-emerald-500/40"
                    : ev.severity === "critical"
                    ? "border-red-500/35 bg-red-950/15 hover:border-red-500/60"
                    : "border-slate-800 bg-slate-900/75 hover:border-slate-700"
                }`}
              >
                {/* Evidence Crop Thumbnail */}
                <div className="relative h-24 w-full shrink-0 overflow-hidden rounded-lg border border-slate-800 bg-slate-950 sm:w-36">
                  {thumbUrl ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={thumbUrl}
                      alt={ev.type}
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center text-[11px] text-slate-600">
                      {ev.camera_id}
                    </div>
                  )}
                  {ev.count && ev.count > 1 && (
                    <span className="absolute right-1.5 top-1.5 rounded bg-slate-950/90 px-1.5 py-0.5 font-mono text-[10px] font-bold text-amber-300 ring-1 ring-amber-500/40">
                      ×{ev.count} merged
                    </span>
                  )}
                </div>

                {/* Main Event Info */}
                <div className="min-w-0 flex-1 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-[10px] font-bold tracking-wide ${b.cls}`}
                    >
                      {ev.kind === "suppressed" && (
                        <CheckCircle2 className="h-3 w-3" />
                      )}
                      {b.label}
                    </span>

                    <span className="text-sm font-semibold text-slate-100">
                      {ev.type}
                    </span>

                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-cyan-300">
                      {ev.camera_id}
                    </span>

                    {ev.confidence > 0 && (
                      <span className="font-mono text-[11px] text-slate-400">
                        conf {(ev.confidence * 100).toFixed(0)}%
                      </span>
                    )}

                    <span className="ml-auto flex items-center gap-1 font-mono text-xs text-slate-400">
                      <Clock className="h-3 w-3" />
                      {formatTimeShort(ev.ts)}
                    </span>
                  </div>

                  <p className="text-xs leading-relaxed text-slate-200">
                    {ev.description}
                  </p>

                  {/* Model + VLM Key & Latency Provenance */}
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5 text-[11px] text-slate-400">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="rounded border border-slate-800 bg-slate-950 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                        detector: {ev.model}
                      </span>

                      {hasVlm && (
                        <span className="inline-flex items-center gap-1 rounded border border-violet-500/30 bg-violet-500/10 px-2 py-0.5 font-mono text-[10px] text-violet-300">
                          <Sparkles className="h-2.5 w-2.5" />
                          stage {ev.vlm.stage} ·{" "}
                          {ev.vlm.model.split("/").pop()} ·{" "}
                          {Math.round(ev.vlm.latency_ms)}ms
                        </span>
                      )}

                      {hasVlm && ev.vlm.key_index >= 0 && (
                        <span className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-[10px] text-amber-300">
                          <KeyRound className="h-2.5 w-2.5" />
                          key #{ev.vlm.key_index}
                        </span>
                      )}
                    </div>

                    <span className="inline-flex items-center gap-1 text-[11px] text-cyan-400">
                      <Eye className="h-3 w-3" />
                      View Evidence
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Full Evidence Lightbox Modal */}
      <ModalDialog
        open={Boolean(selectedEvent)}
        onClose={() => setSelectedEvent(null)}
        title={
          selectedEvent
            ? `${selectedEvent.type.toUpperCase()} · ${selectedEvent.camera_id}`
            : "Evidence"
        }
        subtitle={
          selectedEvent
            ? `${selectedEvent.ts} · Detector: ${selectedEvent.model}`
            : undefined
        }
        maxWidthClass="max-w-4xl"
      >
        {selectedEvent && (
          <div className="space-y-4">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              <div className="overflow-hidden rounded-xl border border-slate-800 bg-black md:col-span-2">
                {resolveEvidenceUrl(selectedEvent.evidence.frame) ? (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={resolveEvidenceUrl(selectedEvent.evidence.frame)!}
                    alt="Full annotated evidence frame"
                    className="w-full object-contain"
                  />
                ) : (
                  <div className="flex h-64 items-center justify-center text-xs text-slate-500">
                    No full-frame JPEG recorded for this system event
                  </div>
                )}
              </div>

              <div className="flex flex-col justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
                <div className="space-y-2.5">
                  <span
                    className={`inline-block rounded border px-2 py-0.5 text-[10px] font-bold ${
                      badgeStyle(selectedEvent).cls
                    }`}
                  >
                    {badgeStyle(selectedEvent).label}
                  </span>

                  {resolveEvidenceUrl(selectedEvent.evidence.crop) && (
                    <div>
                      <p className="mb-1 text-[11px] font-medium text-slate-400">
                        Stage-2 Close-Up Crop Sent to VLM
                      </p>
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={resolveEvidenceUrl(selectedEvent.evidence.crop)!}
                        alt="Evidence crop"
                        className="max-h-44 w-full rounded-lg border border-slate-700 object-contain bg-slate-950"
                      />
                    </div>
                  )}

                  <div>
                    <p className="text-[11px] font-medium text-slate-400">
                      VLM Assessment
                    </p>
                    <p className="mt-0.5 text-xs leading-relaxed text-slate-100">
                      {selectedEvent.description}
                    </p>
                  </div>
                </div>

                <div className="space-y-1 border-t border-slate-800 pt-2.5 font-mono text-[11px] text-slate-400">
                  <div>Event ID: {selectedEvent.id.slice(0, 12)}...</div>
                  <div>
                    Confidence: {(selectedEvent.confidence * 100).toFixed(1)}%
                  </div>
                  <div>
                    VLM: {selectedEvent.vlm.model} ({selectedEvent.vlm.latency_ms}
                    ms · key #{selectedEvent.vlm.key_index})
                  </div>
                  {selectedEvent.bbox && (
                    <div>BBox: [{selectedEvent.bbox.join(", ")}]</div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}
      </ModalDialog>
    </div>
  );
}
