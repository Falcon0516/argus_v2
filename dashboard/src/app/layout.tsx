import type { Metadata } from "next";
import "./globals.css";
import { EventStreamProvider } from "@/context/EventStreamContext";
import { TopNav } from "@/components/TopNav";

export const metadata: Metadata = {
  title: "ARGUS · 6-Camera Live VLM Surveillance Grid",
  description:
    "Two-stage VLM gated multi-camera surveillance, threat verification, and cross-camera live search.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-slate-950 text-slate-100 antialiased selection:bg-cyan-500/30 selection:text-cyan-200">
        <EventStreamProvider>
          <div className="flex min-h-screen flex-col">
            <TopNav />
            <main className="mx-auto w-full max-w-[1600px] flex-1 px-4 py-4 sm:px-6">
              {children}
            </main>
          </div>
        </EventStreamProvider>
      </body>
    </html>
  );
}
