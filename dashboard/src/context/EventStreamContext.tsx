"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  ArgusEvent,
  CameraStatus,
  SystemSnapshot,
  getApiBase,
  getWsBase,
} from "@/lib/types";

interface EventStreamContextValue {
  events: ArgusEvent[];
  system: SystemSnapshot | null;
  cameras: CameraStatus[];
  wsConnected: boolean;
  criticalUntilByCam: Record<string, number>;
  nowMs: number;
  refreshSystem: () => Promise<void>;
  addCamera: (payload: { id?: string; name: string; url: string }) => Promise<void>;
  deleteCamera: (cameraId: string) => Promise<void>;
}

const EventStreamContext = createContext<EventStreamContextValue | null>(null);

export function EventStreamProvider({ children }: { children: React.ReactNode }) {
  const [events, setEvents] = useState<ArgusEvent[]>([]);
  const [system, setSystem] = useState<SystemSnapshot | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [criticalUntilByCam, setCriticalUntilByCam] = useState<Record<string, number>>({});
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const mountedRef = useRef(true);

  const refreshSystem = useCallback(async () => {
    try {
      const res = await fetch(`${getApiBase()}/api/system`, { cache: "no-store" });
      if (!res.ok) return;
      const data: SystemSnapshot = await res.json();
      if (mountedRef.current) {
        setSystem(data);
      }
    } catch {
      // Backend may still be booting
    }
  }, []);

  // Initial REST hydration for /api/events and /api/system
  useEffect(() => {
    mountedRef.current = true;
    const hydrate = async () => {
      try {
        const [evRes, sysRes] = await Promise.all([
          fetch(`${getApiBase()}/api/events?limit=150`, { cache: "no-store" }),
          fetch(`${getApiBase()}/api/system`, { cache: "no-store" }),
        ]);
        if (evRes.ok && mountedRef.current) {
          const evData = await evRes.json();
          if (Array.isArray(evData.events)) {
            setEvents(evData.events);
          }
        }
        if (sysRes.ok && mountedRef.current) {
          const sysData: SystemSnapshot = await sysRes.json();
          setSystem(sysData);
        }
      } catch {
        // Handled by WebSocket auto-reconnect
      }
    };
    hydrate();

    const tick = setInterval(() => {
      setNowMs(Date.now());
    }, 1000);

    return () => {
      mountedRef.current = false;
      clearInterval(tick);
    };
  }, []);

  // WebSocket 1: /ws/events
  useEffect(() => {
    let ws: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let attempt = 0;
    let cancelled = false;

    const connect = () => {
      if (cancelled) return;
      try {
        ws = new WebSocket(`${getWsBase()}/ws/events`);
      } catch {
        retryTimer = setTimeout(connect, 1500);
        return;
      }

      ws.onopen = () => {
        attempt = 0;
        if (!cancelled) setWsConnected(true);
      };

      ws.onmessage = (msg) => {
        if (cancelled) return;
        try {
          const ev: ArgusEvent = JSON.parse(msg.data);
          setEvents((prev) => {
            const idx = prev.findIndex((item) => item.id === ev.id);
            if (idx >= 0) {
              const next = [...prev];
              next[idx] = ev;
              return next;
            }
            return [ev, ...prev].slice(0, 250);
          });

          if (ev.severity === "critical" && ev.camera_id && ev.camera_id !== "system") {
            setCriticalUntilByCam((prev) => ({
              ...prev,
              [ev.camera_id]: Date.now() + 8000,
            }));
          }
        } catch {
          // Ignore malformed frame
        }
      };

      ws.onclose = () => {
        if (cancelled) return;
        setWsConnected(false);
        const delay = Math.min(5000, 600 * Math.pow(1.5, attempt++));
        retryTimer = setTimeout(connect, delay);
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connect();
    return () => {
      cancelled = true;
      if (retryTimer) clearTimeout(retryTimer);
      ws?.close();
    };
  }, []);

  // WebSocket 2: /ws/system (1 Hz live telemetry)
  useEffect(() => {
    let ws: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let attempt = 0;
    let cancelled = false;

    const connect = () => {
      if (cancelled) return;
      try {
        ws = new WebSocket(`${getWsBase()}/ws/system`);
      } catch {
        retryTimer = setTimeout(connect, 1500);
        return;
      }

      ws.onopen = () => {
        attempt = 0;
      };

      ws.onmessage = (msg) => {
        if (cancelled) return;
        try {
          const snap: SystemSnapshot = JSON.parse(msg.data);
          setSystem(snap);
        } catch {
          // Ignore malformed snapshot
        }
      };

      ws.onclose = () => {
        if (cancelled) return;
        const delay = Math.min(5000, 750 * Math.pow(1.5, attempt++));
        retryTimer = setTimeout(connect, delay);
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connect();
    return () => {
      cancelled = true;
      if (retryTimer) clearTimeout(retryTimer);
      ws?.close();
    };
  }, []);

  const addCamera = useCallback(
    async (payload: { id?: string; name: string; url: string }) => {
      const res = await fetch(`${getApiBase()}/api/cameras`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(errText || `HTTP ${res.status}`);
      }
      await refreshSystem();
    },
    [refreshSystem]
  );

  const deleteCamera = useCallback(
    async (cameraId: string) => {
      const res = await fetch(`${getApiBase()}/api/cameras/${encodeURIComponent(cameraId)}`, {
        method: "DELETE",
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(errText || `HTTP ${res.status}`);
      }
      await refreshSystem();
    },
    [refreshSystem]
  );

  const value = useMemo<EventStreamContextValue>(
    () => ({
      events,
      system,
      cameras: system?.cameras ?? [],
      wsConnected,
      criticalUntilByCam,
      nowMs,
      refreshSystem,
      addCamera,
      deleteCamera,
    }),
    [
      events,
      system,
      wsConnected,
      criticalUntilByCam,
      nowMs,
      refreshSystem,
      addCamera,
      deleteCamera,
    ]
  );

  return (
    <EventStreamContext.Provider value={value}>
      {children}
    </EventStreamContext.Provider>
  );
}

export function useEventStream(): EventStreamContextValue {
  const ctx = useContext(EventStreamContext);
  if (!ctx) {
    throw new Error("useEventStream must be used within EventStreamProvider");
  }
  return ctx;
}
