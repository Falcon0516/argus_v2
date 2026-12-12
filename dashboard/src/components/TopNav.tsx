"use client";

import React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  AlertTriangle,
  Camera,
  Cpu,
  Radio,
  Search,
  ShieldAlert,
} from "lucide-react";
import { useEventStream } from "@/context/EventStreamContext";

export function TopNav() {
  const pathname = usePathname();
  const { system, events, wsConnected } = useEventStream();

  const threatCount = events.filter((e) => e.kind === "threat").length;
  const activeInv = system?.active_investigation;

  const navItems = [
    { href: "/", label: "Camera Wall", icon: Camera },
    {
      href: "/events",
      label: "Live Feed",
      icon: Activity,
      badge: threatCount > 0 ? String(threatCount) : undefined,
    },
    {
      href: "/investigate",
      label: "Investigate",
      icon: Search,
      pulse: Boolean(activeInv && activeInv.status === "active"),
    },
    { href: "/system", label: "System", icon: Cpu },
  ];

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/95 backdrop-blur print:hidden">
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-500/30 bg-cyan-500/10 text-cyan-400">
            <ShieldAlert className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-bold tracking-wider text-slate-100">
                PROJECT ARGUS
              </span>
              <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-[10px] font-medium text-slate-400">
                6-CAM VLM ORCHESTRATOR
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Two-Stage VLM Gated Specialist Grid &amp; Cross-Camera Search
            </p>
          </div>
        </div>

        {/* Navigation Links */}
        <nav className="flex items-center gap-1 rounded-xl border border-slate-800 bg-slate-900/70 p-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active =
              item.href === "/"
                ? pathname === "/"
                : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  active
                    ? "bg-cyan-500/15 text-cyan-300 ring-1 ring-cyan-500/40"
                    : "text-slate-400 hover:bg-slate-800/80 hover:text-slate-200"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{item.label}</span>
                {item.badge && (
                  <span className="rounded-full bg-red-500/20 px-1.5 py-0.2 text-[10px] font-semibold text-red-300 ring-1 ring-red-500/40">
                    {item.badge}
                  </span>
                )}
                {item.pulse && (
                  <span className="relative flex h-2 w-2">
                    <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                    <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-500" />
                  </span>
                )}
              </Link>
            );
          })}
        </nav>

        {/* Telemetry & Status Pills */}
        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          {system?.fallback_active && (
            <div
              title={system.fallback_reason || "Switched to Llama-4-Scout fallback"}
              className="flex items-center gap-1.5 rounded-full border border-amber-500/50 bg-amber-500/15 px-2.5 py-1 font-semibold text-amber-300"
            >
              <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
              <span>FALLBACK MODEL ({system.active_model.split("/").pop()})</span>
            </div>
          )}

          {system?.mock && (
            <span className="rounded-full border border-violet-500/40 bg-violet-500/15 px-2.5 py-1 font-semibold text-violet-300">
              MOCK=1
            </span>
          )}

          {activeInv && activeInv.status === "active" && (
            <Link
              href="/investigate"
              className="flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 font-medium text-emerald-300 hover:bg-emerald-500/25"
            >
              <Search className="h-3 w-3" />
              <span className="max-w-[160px] truncate">
                BOLO: {activeInv.query_text || "Photo Match"}
              </span>
            </Link>
          )}

          {system && (
            <Link
              href="/system"
              className="hidden items-center gap-2 rounded-full border border-slate-800 bg-slate-900 px-2.5 py-1 text-slate-300 hover:border-slate-700 xl:flex"
            >
              <span>
                Pool{" "}
                <strong className="text-cyan-300">
                  {system.pool.loaded_count}/{system.pool.max_loaded}
                </strong>
              </span>
              <span className="text-slate-600">·</span>
              <span>
                RSS{" "}
                <strong className="text-slate-200">
                  {Math.round(system.memory.process_rss_mb)}MB
                </strong>
              </span>
            </Link>
          )}

          <div
            className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-medium ${
              wsConnected
                ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-300"
                : "border-rose-500/40 bg-rose-500/10 text-rose-300"
            }`}
          >
            <Radio className="h-3 w-3" />
            <span>{wsConnected ? "WS LIVE" : "CONNECTING"}</span>
          </div>
        </div>
      </div>
    </header>
  );
}
