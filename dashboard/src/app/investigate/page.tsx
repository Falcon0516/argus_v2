"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  ArrowRight,
  Camera,
  CheckCircle2,
  Clock,
  FileDown,
  ImagePlus,
  Loader2,
  Printer,
  Search,
  Square,
  Target,
  Trash2,
  UserCheck,
} from "lucide-react";
import { useEventStream } from "@/context/EventStreamContext";
import {
  ArgusEvent,
  InvestigationDetail,
  formatTimeShort,
  getApiBase,
  resolveEvidenceUrl,
} from "@/lib/types";
import { ModalDialog } from "@/components/ModalDialog";

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Could not read image file"));
    reader.readAsDataURL(file);
  });
}

export default function InvestigatePage() {
  const { system, events, refreshSystem } = useEventStream();

  const [queryText, setQueryText] = useState("");
  const [uploadedPhotos, setUploadedPhotos] = useState<
    { name: string; dataUrl: string }[]
  >([]);
  const [currentInvId, setCurrentInvId] = useState<string | null>(null);
  const [detail, setDetail] = useState<InvestigationDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedMatch, setSelectedMatch] = useState<ArgusEvent | null>(null);

  // Sync active investigation ID from /ws/system if already running
  useEffect(() => {
    if (system?.active_investigation?.id && !currentInvId) {
      setCurrentInvId(system.active_investigation.id);
    }
  }, [system?.active_investigation?.id, currentInvId]);

  const fetchInvestigationDetail = useCallback(async (invId: string) => {
    try {
      const res = await fetch(
        `${getApiBase()}/api/investigations/${encodeURIComponent(invId)}`,
        { cache: "no-store" }
      );
      if (!res.ok) return;
      const data: InvestigationDetail = await res.json();
      setDetail(data);
    } catch {
      // Ignore transient poll failure
    }
  }, []);

  // Poll active or most-recent investigation details + react to incoming search events
  const matchingEventsCount = useMemo(
    () =>
      events.filter(
        (e) =>
          currentInvId &&
          e.investigation_id === currentInvId &&
          (e.kind === "search_match" || e.kind === "identity_sighting")
      ).length,
    [events, currentInvId]
  );

  useEffect(() => {
    if (!currentInvId) return;
    fetchInvestigationDetail(currentInvId);
    const timer = setInterval(() => {
      fetchInvestigationDetail(currentInvId);
    }, 1400);
    return () => clearInterval(timer);
  }, [currentInvId, matchingEventsCount, fetchInvestigationDetail]);

  const handleFilesSelected = async (
    e: React.ChangeEvent<HTMLInputElement>
  ) => {
    const files = Array.from(e.target.files || []);
    if (files.length === 0) return;
    try {
      const converted = await Promise.all(
        files.slice(0, 4).map(async (f) => ({
          name: f.name,
          dataUrl: await fileToDataUrl(f),
        }))
      );
      setUploadedPhotos((prev) => [...prev, ...converted].slice(0, 4));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load photo");
    } finally {
      e.target.value = "";
    }
  };

  const handleStartSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!queryText.trim() && uploadedPhotos.length === 0) {
      setError("Enter a BOLO description and/or attach a reference photo.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${getApiBase()}/api/investigations`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query_text: queryText.trim(),
          images: uploadedPhotos.map((p) => p.dataUrl),
        }),
      });
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(txt || `HTTP ${res.status}`);
      }
      const created: InvestigationDetail = await res.json();
      setCurrentInvId(created.id);
      setDetail(created);
      await refreshSystem();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not start investigation"
      );
    } finally {
      setLoading(false);
    }
  };

  const handleStopSearch = async () => {
    if (!currentInvId) return;
    setStopping(true);
    try {
      const res = await fetch(
        `${getApiBase()}/api/investigations/${encodeURIComponent(
          currentInvId
        )}/stop`,
        { method: "POST" }
      );
      if (res.ok) {
        await fetchInvestigationDetail(currentInvId);
        await refreshSystem();
      }
    } finally {
      setStopping(false);
    }
  };

  const handleDownloadHtmlReport = () => {
    if (!detail) return;
    const timelineHtml = (detail.identities || [])
      .map((idRec) => {
        const chain = idRec.sightings
          .map(
            (s) =>
              `<strong>${s.camera_id}</strong> (${formatTimeShort(s.ts)}, ${(
                s.confidence * 100
              ).toFixed(0)}%)`
          )
          .join(" &rarr; ");
        return `<div style="margin-bottom:12px;padding:10px;border:1px solid #cbd5e1;border-radius:8px;">
          <div><strong>${idRec.label}</strong> (${idRec.identity_id})</div>
          <div style="margin-top:6px;font-family:monospace;">${chain}</div>
        </div>`;
      })
      .join("");

    const matchesHtml = (detail.matches || [])
      .map((m) => {
        const imgUrl = resolveEvidenceUrl(m.evidence.crop || m.evidence.frame);
        return `<div style="display:flex;gap:14px;margin-bottom:12px;padding:10px;border:1px solid #e2e8f0;border-radius:8px;">
          ${
            imgUrl
              ? `<img src="${imgUrl}" style="width:140px;height:96px;object-fit:cover;border-radius:6px;" />`
              : ""
          }
          <div>
            <div><strong>${m.camera_id.toUpperCase()}</strong> · ${m.type} · ${formatTimeShort(
          m.ts
        )} · conf ${(m.confidence * 100).toFixed(0)}%</div>
            <p style="margin:6px 0;color:#334155;">${m.description}</p>
            <small style="color:#64748b;">Detector: ${m.model}</small>
          </div>
        </div>`;
      })
      .join("");

    const htmlDoc = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ARGUS Investigation Dossier - ${detail.id.slice(0, 8)}</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 920px; margin: 32px auto; color: #0f172a; padding: 0 20px; }
  h1 { font-size: 22px; margin-bottom: 4px; }
  .meta { color: #475569; font-size: 13px; margin-bottom: 20px; }
  h2 { font-size: 16px; border-bottom: 1px solid #cbd5e1; padding-bottom: 6px; margin-top: 24px; }
</style>
</head>
<body>
  <h1>PROJECT ARGUS · Cross-Camera Investigation Dossier</h1>
  <div class="meta">
    Investigation ID: <code>${detail.id}</code> · Created: ${detail.created} · Status: ${detail.status.toUpperCase()}<br/>
    Query: <strong>${detail.query_text || "Reference Photo Biometric Search"}</strong>
  </div>
  <h2>Cross-Camera Movement Timeline</h2>
  ${timelineHtml || "<p>No cross-camera trajectory recorded yet.</p>"}
  <h2>Confirmed Evidence Sightings (${detail.matches.length})</h2>
  ${matchesHtml || "<p>No confirmed sightings recorded.</p>"}
</body>
</html>`;

    const blob = new Blob([htmlDoc], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `argus_dossier_${detail.id.slice(0, 8)}.html`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const isActive = detail?.status === "active";

  return (
    <div className="space-y-5">
      {/* Interactive Screen UI (hidden when printing) */}
      <div className="space-y-5 print:hidden">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-lg font-semibold text-slate-100">
              Police Live Search &amp; Cross-Camera Tracking Console
            </h1>
            <p className="text-xs text-slate-400">
              Llama-3.3-70B query parser · HSV color pre-filter + Stage-2 VLM crop confirmation · InsightFace <code className="text-slate-300">buffalo_sc</code> + 96-d ReID fallback · Fuzzy ALPR
            </p>
          </div>

          {detail && (
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => window.print()}
                className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-800"
              >
                <Printer className="h-3.5 w-3.5 text-cyan-400" />
                <span>Print / Save PDF</span>
              </button>
              <button
                type="button"
                onClick={handleDownloadHtmlReport}
                className="flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 text-xs font-semibold text-cyan-300 transition hover:bg-cyan-500/25"
              >
                <FileDown className="h-3.5 w-3.5" />
                <span>Export Report (.html)</span>
              </button>
            </div>
          )}
        </div>

        {/* BOLO Query & Reference Photo Upload Panel */}
        <form
          onSubmit={handleStartSearch}
          className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/75 p-4"
        >
          {/* Quick Demo Preset Chips */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="font-medium text-slate-400">Demo Presets:</span>
            <button
              type="button"
              onClick={() => setQueryText("red sedan heading through junction")}
              className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] text-cyan-300 hover:border-cyan-500/50"
            >
              Red Sedan (Multi-Cam Vehicle)
            </button>
            <button
              type="button"
              onClick={() =>
                setQueryText("suspect wearing blue jacket walking across concourse")
              }
              className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] text-cyan-300 hover:border-cyan-500/50"
            >
              Suspect in Blue Jacket (3-Cam Chain)
            </button>
            <button
              type="button"
              onClick={() => setQueryText("vehicle with license plate MH12AB1234")}
              className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] text-cyan-300 hover:border-cyan-500/50"
            >
              Plate MH12AB1234 (Fuzzy ALPR)
            </button>
          </div>

          <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
            {/* Natural Language BOLO Input */}
            <div className="lg:col-span-7">
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Police BOLO Description (Natural Language)
              </label>
              <div className="relative">
                <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
                <input
                  type="text"
                  value={queryText}
                  onChange={(e) => setQueryText(e.target.value)}
                  placeholder='e.g. "red sedan", "man in blue jacket", "plate MH12AB1234", or upload suspect photo...'
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pl-9 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
                />
              </div>
            </div>

            {/* Reference Suspect Photo Input */}
            <div className="lg:col-span-3">
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Reference Photo (Face / ReID)
              </label>
              <input
                type="file"
                accept="image/*"
                multiple
                onChange={handleFilesSelected}
                aria-label="Upload suspect reference photo"
                className="block w-full text-xs text-slate-400 file:mr-2.5 file:cursor-pointer file:rounded-lg file:border file:border-slate-700 file:bg-slate-950 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-cyan-300 hover:file:bg-slate-800"
              />
            </div>

            {/* Action Buttons */}
            <div className="flex items-end gap-2 lg:col-span-2">
              <button
                type="submit"
                disabled={loading}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
              >
                {loading ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <ImagePlus className="h-4 w-4" />
                )}
                <span>{loading ? "Starting..." : "Launch Search"}</span>
              </button>

              {isActive && (
                <button
                  type="button"
                  disabled={stopping}
                  onClick={handleStopSearch}
                  title="Stop active investigation"
                  className="flex items-center gap-1 rounded-lg border border-rose-500/50 bg-rose-500/15 px-3 py-2 text-xs font-semibold text-rose-300 transition hover:bg-rose-500/25"
                >
                  <Square className="h-3.5 w-3.5 fill-current" />
                  <span>Stop</span>
                </button>
              )}
            </div>
          </div>

          {/* Uploaded Photo Preview Strip */}
          {uploadedPhotos.length > 0 && (
            <div className="flex flex-wrap items-center gap-2.5 pt-1">
              {uploadedPhotos.map((p, idx) => (
                <div
                  key={`${p.name}-${idx}`}
                  className="relative flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-950 p-1.5 pr-2.5"
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={p.dataUrl}
                    alt={p.name}
                    className="h-10 w-10 rounded object-cover"
                  />
                  <span className="max-w-[120px] truncate text-[11px] text-slate-300">
                    {p.name}
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      setUploadedPhotos((prev) =>
                        prev.filter((_, i) => i !== idx)
                      )
                    }
                    className="text-slate-500 hover:text-rose-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}

          {error && (
            <p className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {error}
            </p>
          )}
        </form>

        {/* Active Investigation Details */}
        {detail && (
          <div className="space-y-4">
            {/* Parsed Targets Banner (4C Output) */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
                    detail.status === "active"
                      ? "border-emerald-500/45 bg-emerald-500/15 text-emerald-300"
                      : "border-slate-700 bg-slate-800 text-slate-300"
                  }`}
                >
                  {detail.status === "active" ? "ACTIVE BOLO" : "STOPPED"}
                </span>

                <span className="text-xs font-semibold text-slate-100">
                  {detail.query_text || "Suspect Reference Photo Match"}
                </span>

                {(detail.parsed_targets?.targets || []).map((t, i) => (
                  <span
                    key={i}
                    className="inline-flex items-center gap-1 rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[11px] text-cyan-300"
                  >
                    <Target className="h-3 w-3" />
                    kind={t.kind}
                    {t.color ? ` · color=${t.color}` : ""}
                    {t.type ? ` · type=${t.type}` : ""}
                    {t.plate ? ` · plate=${t.plate}` : ""}
                  </span>
                ))}

                {detail.parsed_targets?.needs_face_match && (
                  <span className="inline-flex items-center gap-1 rounded-md border border-violet-500/35 bg-violet-500/10 px-2 py-0.5 text-[11px] text-violet-300">
                    <UserCheck className="h-3 w-3" />
                    Face + ReID Enabled
                  </span>
                )}
              </div>

              {detail.reference_images?.length > 0 && (
                <div className="flex items-center gap-2">
                  <span className="text-[11px] text-slate-400">Reference:</span>
                  {detail.reference_images.map((refPath, i) => {
                    const u = resolveEvidenceUrl(refPath);
                    return u ? (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img
                        key={i}
                        src={u}
                        alt="Reference target"
                        className="h-9 w-9 rounded-lg border border-cyan-500/40 object-cover"
                      />
                    ) : null;
                  })}
                </div>
              )}
            </div>

            {/* Cross-Camera Suspect / Entity Timeline */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-100">
                  Cross-Camera Movement Timeline ({detail.identities.length}{" "}
                  Tracked Entities)
                </h2>
                <span className="text-[11px] text-slate-400">
                  Ordered chronological sightings across camera network
                </span>
              </div>

              {detail.identities.length === 0 ? (
                <p className="py-6 text-center text-xs text-slate-500">
                  {detail.status === "active"
                    ? "Scanning all 6 camera feeds for matching targets..."
                    : "No cross-camera identity chain recorded in this session."}
                </p>
              ) : (
                <div className="mt-3 space-y-3">
                  {detail.identities.map((idRec) => (
                    <div
                      key={idRec.identity_id}
                      className="rounded-xl border border-slate-800 bg-slate-950/80 p-3.5"
                    >
                      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="rounded bg-violet-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-violet-300 ring-1 ring-violet-500/35">
                            {idRec.label}
                          </span>
                          <span className="font-mono text-[11px] text-slate-500">
                            ID: {idRec.identity_id}
                          </span>
                        </div>
                        <span className="text-[11px] text-slate-400">
                          Last seen on{" "}
                          <strong className="text-cyan-300">
                            {idRec.last_camera}
                          </strong>{" "}
                          at {formatTimeShort(idRec.last_seen)}
                        </span>
                      </div>

                      {/* Horizontal Camera Hop Chain: cam1 10:42:03 -> cam3 10:42:51 -> cam5 10:43:30 */}
                      <div className="flex flex-wrap items-center gap-2">
                        {idRec.sightings.map((s, idx) => {
                          const cropUrl = resolveEvidenceUrl(
                            s.evidence?.crop || s.crop || s.evidence?.frame
                          );
                          return (
                            <React.Fragment key={`${s.camera_id}-${s.ts}-${idx}`}>
                              <div className="flex items-center gap-2.5 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-2">
                                {cropUrl && (
                                  // eslint-disable-next-line @next/next/no-img-element
                                  <img
                                    src={cropUrl}
                                    alt={s.camera_id}
                                    className="h-11 w-12 rounded object-cover"
                                  />
                                )}
                                <div>
                                  <div className="flex items-center gap-1.5">
                                    <Camera className="h-3 w-3 text-cyan-400" />
                                    <span className="font-mono text-xs font-bold text-cyan-300">
                                      {s.camera_id}
                                    </span>
                                    <span className="rounded bg-emerald-500/15 px-1.5 py-0.2 font-mono text-[10px] text-emerald-300">
                                      {(s.confidence * 100).toFixed(0)}%
                                    </span>
                                  </div>
                                  <div className="mt-0.5 flex items-center gap-1 font-mono text-[11px] text-slate-300">
                                    <Clock className="h-2.5 w-2.5 text-slate-500" />
                                    {formatTimeShort(s.ts)}
                                  </div>
                                </div>
                              </div>
                              {idx < idRec.sightings.length - 1 && (
                                <ArrowRight className="h-4 w-4 shrink-0 text-cyan-400" />
                              )}
                            </React.Fragment>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Confirmed Match Cards Grid */}
            <div className="space-y-2.5">
              <h2 className="text-sm font-semibold text-slate-100">
                Confirmed Camera Matches ({detail.matches.length})
              </h2>

              {detail.matches.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/30 py-10 text-center text-xs text-slate-500">
                  Awaiting confirmed target crops from live cameras...
                </div>
              ) : (
                <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
                  {detail.matches.map((m) => {
                    const imgUrl = resolveEvidenceUrl(
                      m.evidence.crop || m.evidence.frame
                    );
                    return (
                      <div
                        key={m.id}
                        onClick={() => setSelectedMatch(m)}
                        className="flex cursor-pointer gap-3 rounded-xl border border-slate-800 bg-slate-900/80 p-3 transition hover:border-cyan-500/50"
                      >
                        {imgUrl && (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img
                            src={imgUrl}
                            alt={m.type}
                            className="h-24 w-28 shrink-0 rounded-lg border border-slate-800 object-cover"
                          />
                        )}
                        <div className="min-w-0 flex-1 space-y-1">
                          <div className="flex items-center justify-between gap-1">
                            <span className="rounded bg-cyan-500/15 px-2 py-0.5 font-mono text-[11px] font-bold text-cyan-300">
                              {m.camera_id}
                            </span>
                            <span className="font-mono text-[11px] text-slate-400">
                              {formatTimeShort(m.ts)}
                            </span>
                          </div>
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-100">
                            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                            <span className="truncate">{m.type}</span>
                            <span className="ml-auto font-mono text-[11px] text-emerald-300">
                              {(m.confidence * 100).toFixed(0)}%
                            </span>
                          </div>
                          <p className="line-clamp-2 text-[11px] text-slate-300">
                            {m.description}
                          </p>
                          <div className="font-mono text-[10px] text-slate-500">
                            {m.model}
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Printable Official Evidence Dossier (Visible on window.print() / Save as PDF) */}
      {detail && (
        <div className="hidden space-y-6 bg-white p-6 text-slate-900 print:block">
          <div className="border-b-2 border-slate-900 pb-3">
            <h1 className="text-xl font-bold">
              PROJECT ARGUS — Cross-Camera Surveillance Evidence Report
            </h1>
            <p className="text-xs text-slate-600">
              Investigation ID: {detail.id} · Generated:{" "}
              {new Date().toISOString()} · Status: {detail.status.toUpperCase()}
            </p>
            <p className="mt-1 text-sm">
              <strong>BOLO Query:</strong>{" "}
              {detail.query_text || "Suspect Reference Photo Biometric Search"}
            </p>
          </div>

          <div>
            <h2 className="text-base font-bold">
              1. Chronological Cross-Camera Trajectory
            </h2>
            {detail.identities.map((idRec) => (
              <div
                key={idRec.identity_id}
                className="mt-2 rounded border border-slate-300 p-3"
              >
                <div className="text-sm font-semibold">
                  {idRec.label} ({idRec.identity_id})
                </div>
                <div className="mt-1 font-mono text-xs">
                  {idRec.sightings
                    .map(
                      (s) =>
                        `${s.camera_id} @ ${formatTimeShort(s.ts)} (${(
                          s.confidence * 100
                        ).toFixed(0)}%)`
                    )
                    .join("  -->  ")}
                </div>
              </div>
            ))}
          </div>

          <div>
            <h2 className="text-base font-bold">
              2. Confirmed Evidence Captures ({detail.matches.length})
            </h2>
            <div className="mt-2 grid grid-cols-2 gap-3">
              {detail.matches.map((m) => {
                const imgUrl = resolveEvidenceUrl(
                  m.evidence.crop || m.evidence.frame
                );
                return (
                  <div
                    key={m.id}
                    className="flex gap-3 rounded border border-slate-300 p-2.5"
                  >
                    {imgUrl && (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img
                        src={imgUrl}
                        alt={m.type}
                        className="h-20 w-24 rounded object-cover"
                      />
                    )}
                    <div className="text-xs">
                      <div className="font-bold">
                        {m.camera_id.toUpperCase()} · {m.type} ·{" "}
                        {formatTimeShort(m.ts)}
                      </div>
                      <div>Confidence: {(m.confidence * 100).toFixed(1)}%</div>
                      <p className="mt-1 text-slate-700">{m.description}</p>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Match Full-Frame Evidence Modal */}
      <ModalDialog
        open={Boolean(selectedMatch)}
        onClose={() => setSelectedMatch(null)}
        title={
          selectedMatch
            ? `Search Match · ${selectedMatch.camera_id.toUpperCase()} · ${
                selectedMatch.type
              }`
            : "Match Evidence"
        }
        subtitle={selectedMatch?.ts}
        maxWidthClass="max-w-4xl"
      >
        {selectedMatch && (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="overflow-hidden rounded-xl border border-slate-800 bg-black md:col-span-2">
              {resolveEvidenceUrl(selectedMatch.evidence.frame) && (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={resolveEvidenceUrl(selectedMatch.evidence.frame)!}
                  alt="Annotated match frame"
                  className="w-full object-contain"
                />
              )}
            </div>
            <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
              {resolveEvidenceUrl(selectedMatch.evidence.crop) && (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={resolveEvidenceUrl(selectedMatch.evidence.crop)!}
                  alt="Target crop"
                  className="max-h-48 w-full rounded-lg border border-slate-700 bg-slate-950 object-contain"
                />
              )}
              <p className="text-xs leading-relaxed text-slate-100">
                {selectedMatch.description}
              </p>
              <div className="border-t border-slate-800 pt-2 font-mono text-[11px] text-slate-400">
                <div>Camera: {selectedMatch.camera_id}</div>
                <div>
                  Confidence: {(selectedMatch.confidence * 100).toFixed(1)}%
                </div>
                <div>Engine: {selectedMatch.model}</div>
              </div>
            </div>
          </div>
        )}
      </ModalDialog>
    </div>
  );
}
