import type { Metadata } from "next";

import { I18n } from "@/components/I18n";
import SeatGate from "@/components/SeatGate";

export const metadata: Metadata = {
  title: "Microduck Lab · 鸭子实验室",
  description: "Live Three.js viewer for Microduck training runs",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="zh-CN">
      <body style={{ margin: 0, background: "#101216" }}>
        <I18n />
        <SeatGate>{children}</SeatGate>
      </body>
    </html>
  );
}