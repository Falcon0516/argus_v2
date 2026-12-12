"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertOctagon,
  Camera,
  Car,
  Expand,
  Plus,
  RefreshCw,
  Trash2,
  Users,
  Video,
  WifiOff,
} from "lucide-react";
import { useEventStream } from "@/context/EventStreamContext";
import {
  ArgusEvent,
  CameraStatus,
  formatTimeShort,
  getApiBase,
  getWsBase,
  resolveEvidenceUrl,
} from "@/lib/types";
import { ModalDialog } from "@/components/ModalDialog";

function shortModelLabel(modelName: string): string {
  const map: Record<string, string> = {
    "realtime-weapon-detection": "weapon",
    "fire-and-smoke-detection": "fire/smoke",
    "alpr-webcam": "alpr",
    "face-recognition-live": "face-id",
    "person-reid-search": "re-id",
    "Vehicle-Speed-Estimation-System": "speed",
    "Smart-Traffic-Violation-Detection": "helmet/traffic",
    "traffic-violation-live": "traffic-live",
    "Crowd_Density_Estimator": "crowd",
    "pose-anomaly-live": "pose-anomaly",
    "accident-detection": "accident",
    "Unattended-Baggage-Detection": "baggage",
    "shoplifting-detection": "shoplift",
  };
  return map[modelName] || modelName;
}

/**
 * High-FPS WebSocket Binary JPEG Canvas Renderer.
 * - Uses WS /ws/cameras/{id} instead of HTTP/1.1 multipart MJPEG so 6+ cameras + modal
 *   NEVER exhaust the browser's 6-connection-per-origin HTTP/1.1 pool.
 * - Uses createImageBitmap() + bitmap.close() on every frame for zero memory leak on 8GB Macs.
 */
function LiveVideoCanvas({
  cameraId,
  cameraUrl,
  nonce,
  fit = "cover",
}: {
  cameraId: string;
  cameraUrl: string;
  nonce: number;
  fit?: "cover" | "contain";
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hasRealFrameRef = useRef(false);
  const [hasFrame, setHasFrame] = useState(false);

  const drawJpegBuffer = useCallback(async (buf: ArrayBuffer | Blob) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const blob = buf instanceof Blob ? buf : new Blob([buf], { type: "image/jpeg" });
    if (blob.size < 128) return;
    const bitmap = await createImageBitmap(blob);
    try {
      if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
      }
      const ctx = canvas.getContext("2d", { alpha: false });
      if (ctx) {
        ctx.drawImage(bitmap, 0, 0);
      }
      if (!hasRealFrameRef.current) {
        hasRealFrameRef.current = true;
        setHasFrame(true);
      }
    } finally {
      bitmap.close();
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    let ws: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let decoding = false;
    let attempt = 0;

    // Immediate initial snapshot hydration (<50ms first paint while WS handshakes)
    const controller = new AbortController();
    fetch(
      `${getApiBase()}/api/cameras/${encodeURIComponent(
        cameraId
      )}/snapshot.jpg?t=${Date.now()}`,
      { cache: "no-store", signal: controller.signal }
    )
      .then((res) => (res.ok ? res.blob() : null))
      .then((blob) => {
        if (blob && !cancelled && !hasRealFrameRef.current) {
          return drawJpegBuffer(blob);
        }
        return undefined;
      })
      .catch(() => {
        // Handled by WebSocket stream
      });

    const connectWs = () => {
      if (cancelled) return;
      try {
        ws = new WebSocket(
          `${getWsBase()}/ws/cameras/${encodeURIComponent(cameraId)}`
        );
        ws.binaryType = "arraybuffer";
      } catch {
        retryTimer = setTimeout(connectWs, 1000);
        return;
      }

      ws.onopen = () => {
        attempt = 0;
      };

      ws.onmessage = async (ev) => {
        if (cancelled || decoding) return;
        if (typeof document !== "undefined" && document.hidden) return;
        if (!(ev.data instanceof ArrayBuffer)) return;
        decoding = true;
        try {
          await drawJpegBuffer(ev.data);
        } catch {
          // Ignore malformed/partial frame
        } finally {
          decoding = false;
        }
      };

      ws.onclose = () => {
        if (cancelled) return;
        const delay = Math.min(3000, 450 * Math.pow(1.4, attempt++));
        retryTimer = setTimeout(connectWs, delay);
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connectWs();

    return () => {
      cancelled = true;
      controller.abort();
      if (retryTimer) clearTimeout(retryTimer);
      ws?.close();
    };
  }, [cameraId, cameraUrl, nonce, drawJpegBuffer]);

  return (
    <div className="relative h-full w-full bg-slate-950">
      <canvas
        ref={canvasRef}
        className={`h-full w-full ${
          fit === "contain" ? "object-contain" : "object-cover"
        }`}
      />
      {!hasFrame && (
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center bg-slate-950/90 text-xs text-slate-400">
          <RefreshCw className="mb-1.5 h-5 w-5 animate-spin text-cyan-400" />
          <span>Opening live WebSocket video feed...</span>
        </div>
      )}
    </div>
  );
}

function CameraTile({
  cam,
  isStandbySlot,
  isCritical,
  latestThreat,
  onExpand,
  onConnectSlot,
  onDelete,
}: {
  cam: CameraStatus;
  isStandbySlot: boolean;
  isCritical: boolean;
  latestThreat?: ArgusEvent;
  onExpand: (cam: CameraStatus) => void;
  onConnectSlot: (cam: CameraStatus) => void;
  onDelete: (camId: string) => void;
}) {
  const [streamNonce, setStreamNonce] = useState(0);

  return (
    <div
      className={`group relative flex flex-col overflow-hidden rounded-xl border bg-slate-900/80 transition ${
        isCritical
          ? "animate-crit-flash border-red-500 ring-2 ring-red-500/80"
          : isStandbySlot
          ? "border-slate-800/70 hover:border-cyan-500/50"
          : "border-slate-800/90 hover:border-slate-700"
      }`}
    >
      {/* Video Surface */}
      <div
        onClick={() => (isStandbySlot ? onConnectSlot(cam) : onExpand(cam))}
        className="relative aspect-video w-full cursor-pointer overflow-hidden bg-slate-950"
      >
        {isStandbySlot ? (
          <div className="flex h-full w-full flex-col items-center justify-center bg-gradient-to-br from-slate-950 via-slate-900/90 to-slate-950 p-4 text-center">
            <div className="mb-2 flex h-10 w-10 items-center justify-center rounded-full border border-slate-700/80 bg-slate-900 text-cyan-400 transition group-hover:border-cyan-500/60 group-hover:bg-cyan-500/10">
              <Camera className="h-5 w-5" />
            </div>
            <p className="text-xs font-semibold text-slate-200">
              Standby Camera Slot ({cam.id})
            </p>
            <p className="mt-0.5 text-[11px] text-slate-400">
              Click to connect Phone IP Cam, RTSP, Webcam, or MP4
            </p>
            <span className="mt-2.5 inline-flex items-center gap-1 rounded-md border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 text-[11px] font-medium text-cyan-300 transition group-hover:bg-cyan-500 group-hover:text-slate-950">
              <Plus className="h-3.5 w-3.5" />
              Connect {cam.id.toUpperCase()}
            </span>
          </div>
        ) : (
          <LiveVideoCanvas
            cameraId={cam.id}
            cameraUrl={cam.url}
            nonce={streamNonce}
            fit="cover"
          />
        )}

        {/* Top HUD Overlay */}
        <div className="pointer-events-none absolute inset-x-0 top-0 flex items-center justify-between bg-gradient-to-b from-slate-950/90 via-slate-950/50 to-transparent px-3 py-2">
          <div className="flex items-center gap-2">
            <span
              className={`h-2 w-2 rounded-full ${
                isStandbySlot
                  ? "bg-slate-500"
                  : cam.connected
                  ? "bg-emerald-400"
                  : "bg-amber-400 animate-pulse"
              }`}
            />
            <span className="text-xs font-semibold tracking-wide text-white drop-shadow">
              {cam.name}
            </span>
            <span className="rounded bg-slate-900/80 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
              {cam.id}
            </span>
          </div>

          {!isStandbySlot ? (
            <div className="flex items-center gap-1.5 text-[11px] font-medium">
              <span className="flex items-center gap-1 rounded bg-slate-950/80 px-1.5 py-0.5 text-emerald-300 ring-1 ring-slate-700/70">
                <Users className="h-3 w-3" />
                {cam.person_count}
              </span>
              <span className="flex items-center gap-1 rounded bg-slate-950/80 px-1.5 py-0.5 text-amber-300 ring-1 ring-slate-700/70">
                <Car className="h-3 w-3" />
                {cam.vehicle_count}
              </span>
              <span className="rounded bg-slate-950/80 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300 ring-1 ring-slate-700/70">
                {cam.fps.toFixed(1)} FPS
              </span>
            </div>
          ) : (
            <span className="rounded bg-slate-900/90 px-2 py-0.5 font-mono text-[10px] text-slate-400 ring-1 ring-slate-800">
              STANDBY
            </span>
          )}
        </div>

        {/* Critical Flash Banner */}
        {isCritical && latestThreat && (
          <div className="pointer-events-none absolute inset-x-2 top-10 flex items-center gap-2 rounded-lg border border-red-500/80 bg-red-950/90 px-2.5 py-1.5 text-xs text-red-100 shadow-lg">
            <AlertOctagon className="h-4 w-4 shrink-0 text-red-400" />
            <span className="truncate font-semibold uppercase">
              {latestThreat.type}:
            </span>
            <span className="truncate text-red-200">
              {latestThreat.description}
            </span>
          </div>
        )}

        {/* Non-blocking Reconnecting Badge (preserves last visible video frame underneath!) */}
        {!isStandbySlot && !cam.connected && (
          <div
            title={cam.error || "Reconnecting to camera"}
            className="pointer-events-none absolute bottom-2 left-2 flex max-w-[72%] items-center gap-1.5 rounded-lg border border-amber-500/50 bg-slate-950/85 px-2.5 py-1 text-[11px] text-amber-200 shadow-md"
          >
            <WifiOff className="h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span className="truncate">
              Reconnecting{cam.error ? ` (${cam.error})` : "..."}
            </span>
          </div>
        )}

        {/* Hover Action Buttons */}
        <div
          onClick={(e) => e.stopPropagation()}
          className="absolute bottom-2 right-2 flex items-center gap-1 opacity-0 transition group-hover:opacity-100"
        >
          <button
            type="button"
            title="Replace camera source on this slot"
            onClick={() => onConnectSlot(cam)}
            className="rounded-lg bg-slate-950/85 p-1.5 text-cyan-300 ring-1 ring-slate-700 hover:text-cyan-200"
          >
            <Plus className="h-3.5 w-3.5" />
          </button>
          {!isStandbySlot && (
            <>
              <button
                type="button"
                title="Reload live stream"
                onClick={() => setStreamNonce((n) => n + 1)}
                className="rounded-lg bg-slate-950/85 p-1.5 text-slate-300 ring-1 ring-slate-700 hover:text-white"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                title="Expand camera"
                onClick={() => onExpand(cam)}
                className="rounded-lg bg-slate-950/85 p-1.5 text-slate-300 ring-1 ring-slate-700 hover:text-cyan-300"
              >
                <Expand className="h-3.5 w-3.5" />
              </button>
            </>
          )}
          <button
            type="button"
            title="Remove camera"
            onClick={() => onDelete(cam.id)}
            className="rounded-lg bg-slate-950/85 p-1.5 text-slate-400 ring-1 ring-slate-700 hover:text-rose-400"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Bottom Stage-1 Scene Router & Active Model Chips */}
      <div className="flex flex-1 flex-col justify-between gap-2 border-t border-slate-800/80 px-3 py-2.5">
        <p className="line-clamp-1 text-xs text-slate-300" title={cam.description}>
          {cam.description || "Stage-1 VLM observing scene..."}
        </p>

        <div className="flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex flex-wrap items-center gap-1">
            {cam.active_models.length > 0 ? (
              cam.active_models.map((m) => (
                <span
                  key={m}
                  title={m}
                  className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-medium text-cyan-300"
                >
                  {shortModelLabel(m)}
                </span>
              ))
            ) : (
              <span className="text-[10px] text-slate-500">
                {isStandbySlot ? "Idle — 0% GPU/VLM load" : "Edge YOLOv8n sentry active"}
              </span>
            )}
          </div>
          <span className="max-w-[160px] truncate font-mono text-[10px] text-slate-500">
            {isStandbySlot ? "unassigned" : cam.url}
          </span>
        </div>
      </div>
    </div>
  );
}

export default function CameraWallPage() {
  const {
    cameras,
    system,
    events,
    criticalUntilByCam,
    nowMs,
    addCamera,
    deleteCamera,
  } = useEventStream();

  const isMockMode = Boolean(system?.mock);

  const [expandedCamId, setExpandedCamId] = useState<string | null>(null);
  const [addModalOpen, setAddModalOpen] = useState(false);

  // Add Camera form state
  const [camIdInput, setCamIdInput] = useState("");
  const [camNameInput, setCamNameInput] = useState("");
  const [camUrlInput, setCamUrlInput] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const expandedCam = useMemo(
    () => cameras.find((c) => c.id === expandedCamId) ?? null,
    [cameras, expandedCamId]
  );

  const liveCameraCount = useMemo(
    () =>
      isMockMode
        ? cameras.length
        : cameras.filter((c) => !c.url.startsWith("mock://")).length,
    [cameras, isMockMode]
  );

  const latestThreatByCam = useMemo(() => {
    const map: Record<string, ArgusEvent> = {};
    for (const ev of events) {
      if (ev.kind === "threat" && !map[ev.camera_id]) {
        map[ev.camera_id] = ev;
      }
    }
    return map;
  }, [events]);

  const expandedCamEvents = useMemo(() => {
    if (!expandedCamId) return [];
    return events.filter((e) => e.camera_id === expandedCamId).slice(0, 8);
  }, [events, expandedCamId]);

  const openModalForSlot = useCallback(
    (cam?: CameraStatus) => {
      setFormError(null);
      if (cam) {
        setCamIdInput(cam.id.toLowerCase());
        setCamNameInput(
          cam.url.startsWith("mock://") ? "" : cam.name
        );
        setCamUrlInput(
          cam.url.startsWith("mock://") ? "" : cam.url
        );
      } else {
        const firstStandby = cameras.find((c) => c.url.startsWith("mock://"));
        setCamIdInput(firstStandby ? firstStandby.id : "");
        setCamNameInput("");
        setCamUrlInput("");
      }
      setAddModalOpen(true);
    },
    [cameras]
  );

  const handleAddSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!camNameInput.trim() || !camUrlInput.trim()) {
      setFormError("Camera name and stream URL/source are required.");
      return;
    }
    setSubmitting(true);
    setFormError(null);
    try {
      const normalizedId = camIdInput.trim().toLowerCase() || undefined;
      await addCamera({
        id: normalizedId,
        name: camNameInput.trim(),
        url: camUrlInput.trim(),
      });
      setCamIdInput("");
      setCamNameInput("");
      setCamUrlInput("");
      setAddModalOpen(false);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Failed to add camera");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-slate-100">
            Live Camera Wall (
            {isMockMode
              ? `${cameras.length} Simulated Feeds`
              : `${liveCameraCount} Live / ${cameras.length} Slots`}
            )
          </h1>
          <p className="text-xs text-slate-400">
            WebSocket Binary Video Grid · Edge YOLOv8n Gating · Stage-1 Scene
            Router · 3-Slot LRU Specialist Pool · Stage-2 VLM Confirmation
          </p>
        </div>

        <button
          type="button"
          onClick={() => openModalForSlot()}
          className="flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 shadow-sm transition hover:bg-cyan-400"
        >
          <Plus className="h-4 w-4" />
          <span>Add / Replace Camera</span>
        </button>
      </div>

      {/* 3x2 Camera Grid */}
      {cameras.length === 0 ? (
        <div className="flex h-72 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/40 text-center">
          <Video className="mb-2 h-8 w-8 text-slate-500" />
          <p className="text-sm font-medium text-slate-300">
            Waiting for camera feeds from FastAPI (:8000)...
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Start the backend or click &ldquo;Add / Replace Camera&rdquo; to
            connect an HTTP/WS IP camera, RTSP stream, webcam, or MP4 clip.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {cameras.map((cam) => {
            const critUntil = criticalUntilByCam[cam.id] || 0;
            const isCritical = critUntil > nowMs;
            const isStandbySlot = !isMockMode && cam.url.startsWith("mock://");
            return (
              <CameraTile
                key={cam.id}
                cam={cam}
                isStandbySlot={isStandbySlot}
                isCritical={isCritical}
                latestThreat={latestThreatByCam[cam.id]}
                onExpand={(c) => setExpandedCamId(c.id)}
                onConnectSlot={(c) => openModalForSlot(c)}
                onDelete={(id) => deleteCamera(id)}
              />
            );
          })}
        </div>
      )}

      {/* Expanded Camera Modal */}
      <ModalDialog
        open={Boolean(expandedCam)}
        onClose={() => setExpandedCamId(null)}
        title={expandedCam ? `${expandedCam.name} (${expandedCam.id})` : "Camera"}
        subtitle={expandedCam?.url}
        maxWidthClass="max-w-5xl"
      >
        {expandedCam && (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <div className="space-y-3 lg:col-span-2">
              <div className="aspect-video overflow-hidden rounded-xl border border-slate-800 bg-black">
                <LiveVideoCanvas
                  cameraId={expandedCam.id}
                  cameraUrl={expandedCam.url}
                  nonce={0}
                  fit="contain"
                />
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/70 p-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-slate-200">
                    Stage-1 VLM Scene Assessment
                  </span>
                  <span className="font-mono text-cyan-300">
                    {expandedCam.fps.toFixed(1)} FPS · {expandedCam.person_count}{" "}
                    People · {expandedCam.vehicle_count} Vehicles
                  </span>
                </div>
                <p className="mt-1.5 text-xs text-slate-300">
                  {expandedCam.description || "Awaiting initial Stage-1 scene routing."}
                </p>
                <div className="mt-2.5 flex flex-wrap gap-1.5">
                  {expandedCam.active_models.map((m) => (
                    <span
                      key={m}
                      className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[11px] font-medium text-cyan-300"
                    >
                      {m}
                    </span>
                  ))}
                </div>
              </div>
            </div>

            {/* Recent Events for this Camera */}
            <div className="flex flex-col rounded-xl border border-slate-800 bg-slate-900/50 p-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Recent Camera Events
              </h3>
              <div className="mt-2.5 max-h-[420px] flex-1 space-y-2 overflow-y-auto">
                {expandedCamEvents.length === 0 ? (
                  <p className="py-8 text-center text-xs text-slate-500">
                    No events logged on {expandedCam.id} yet.
                  </p>
                ) : (
                  expandedCamEvents.map((ev) => {
                    const thumb = resolveEvidenceUrl(
                      ev.evidence.crop || ev.evidence.frame
                    );
                    return (
                      <div
                        key={ev.id}
                        className="flex gap-2.5 rounded-lg border border-slate-800 bg-slate-950/80 p-2"
                      >
                        {thumb && (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img
                            src={thumb}
                            alt={ev.type}
                            className="h-14 w-16 shrink-0 rounded object-cover"
                          />
                        )}
                        <div className="min-w-0 flex-1">
                          <div className="flex items-center justify-between gap-1">
                            <span className="truncate text-xs font-semibold text-slate-100">
                              {ev.type}
                            </span>
                            <span className="font-mono text-[10px] text-slate-400">
                              {formatTimeShort(ev.ts)}
                            </span>
                          </div>
                          <span
                            className={`inline-block rounded px-1.5 py-0.2 text-[10px] font-medium ${
                              ev.kind === "suppressed"
                                ? "bg-slate-800 text-emerald-300"
                                : ev.severity === "critical"
                                ? "bg-red-500/20 text-red-300"
                                : "bg-amber-500/20 text-amber-300"
                            }`}
                          >
                            {ev.kind === "suppressed"
                              ? "false positive filtered"
                              : ev.kind}
                          </span>
                          <p className="mt-1 line-clamp-2 text-[11px] text-slate-400">
                            {ev.description}
                          </p>
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          </div>
        )}
      </ModalDialog>

      {/* Add / Replace Camera Modal */}
      <ModalDialog
        open={addModalOpen}
        onClose={() => setAddModalOpen(false)}
        title="Connect Live Camera or Stream Source"
        subtitle="Supports iOS/Android HTTP & WebSocket IP Cameras (:8081/:8080), RTSP, local webcam (0), or looped MP4."
        maxWidthClass="max-w-lg"
      >
        <form onSubmit={handleAddSubmit} className="space-y-3.5">
          {/* Quick Presets */}
          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => {
                setCamIdInput((prev) => prev || "cam1");
                setCamNameInput((prev) => prev || "Phone IP Cam (iOS)");
                setCamUrlInput("http://192.168.1.60:8081");
              }}
              className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-cyan-300 hover:bg-slate-800"
            >
              Preset: iOS IP Camera (:8081)
            </button>
            <button
              type="button"
              onClick={() => {
                setCamIdInput((prev) => prev || "cam1");
                setCamNameInput((prev) => prev || "Android IP Webcam");
                setCamUrlInput("http://192.168.1.50:8080/video");
              }}
              className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-cyan-300 hover:bg-slate-800"
            >
              Preset: Android IP Cam (:8080)
            </button>
            <button
              type="button"
              onClick={() => {
                setCamIdInput((prev) => prev || "cam2");
                setCamNameInput("MacBook Webcam");
                setCamUrlInput("0");
              }}
              className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-cyan-300 hover:bg-slate-800"
            >
              Preset: MacBook Webcam (0)
            </button>
            <button
              type="button"
              onClick={() => {
                setCamIdInput((prev) => prev || "cam3");
                setCamNameInput("RTSP Stream");
                setCamUrlInput("rtsp://localhost:8554/cam3");
              }}
              className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-cyan-300 hover:bg-slate-800"
            >
              Preset: RTSP (:8554)
            </button>
          </div>

          {/* Quick Slot Picker */}
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Target Grid Slot
            </label>
            <div className="flex flex-wrap gap-1.5">
              {["cam1", "cam2", "cam3", "cam4", "cam5", "cam6"].map((slot) => {
                const existing = cameras.find((c) => c.id === slot);
                const standby = !existing || existing.url.startsWith("mock://");
                const selected = camIdInput.trim().toLowerCase() === slot;
                return (
                  <button
                    key={slot}
                    type="button"
                    onClick={() => setCamIdInput(slot)}
                    className={`rounded-md border px-2.5 py-1 font-mono text-[11px] transition ${
                      selected
                        ? "border-cyan-400 bg-cyan-500/20 font-semibold text-cyan-200"
                        : standby
                        ? "border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-600"
                        : "border-emerald-500/40 bg-emerald-500/10 text-emerald-300 hover:border-emerald-400"
                    }`}
                  >
                    {slot} {standby ? "(empty)" : "(live)"}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Slot ID
              </label>
              <input
                type="text"
                value={camIdInput}
                onChange={(e) => setCamIdInput(e.target.value.toLowerCase())}
                placeholder="auto (next empty)"
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
              />
            </div>
            <div className="col-span-2">
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Display Name
              </label>
              <input
                type="text"
                required
                value={camNameInput}
                onChange={(e) => setCamNameInput(e.target.value)}
                placeholder="Eshan Cam"
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Stream URL / Device Index / File Path
            </label>
            <input
              type="text"
              required
              value={camUrlInput}
              onChange={(e) => setCamUrlInput(e.target.value)}
              placeholder="http://192.168.1.60:8081  or  ws://192.168.1.60:8081/ws  or  0"
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
            />
            <p className="mt-1 text-[11px] text-slate-400">
              Bare <code className="text-slate-300">ip:port</code> auto-discovers{" "}
              <code className="text-slate-300">/video</code>,{" "}
              <code className="text-slate-300">/live</code>,{" "}
              <code className="text-slate-300">ws://</code>, and{" "}
              <code className="text-slate-300">/shot.jpg</code> automatically.
            </p>
          </div>

          {formError && (
            <p className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {formError}
            </p>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={() => setAddModalOpen(false)}
              className="rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
            >
              {submitting ? "Connecting..." : "Connect Stream"}
            </button>
          </div>
        </form>
      </ModalDialog>
    </div>
  );
}
