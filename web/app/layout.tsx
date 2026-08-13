import type { Metadata } from "next";
import "./globals.css";
import { Nav } from "@/components/Nav";
import { DisclaimerBar } from "@/components/Disclaimer";
import { SmoothScroll } from "@/components/SmoothScroll";

export const metadata: Metadata = {
  title: "Explainable Multimodal AI for Psychiatric Assessment",
  description:
    "Facial, speech, behavioural, acoustic and physiological indicators fused by gated "
    + "cross-modal attention. Research decision-support prototype — not a diagnostic tool.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <SmoothScroll />
        <DisclaimerBar />
        <Nav />
        <main>{children}</main>
        <footer className="border-t border-hairline py-10">
          <div className="mx-auto max-w-[1200px] px-6">
            <p className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted">
              Research prototype · no clinical validation · every figure on this site is read
              from the training run&apos;s artifacts
            </p>
          </div>
        </footer>
      </body>
    </html>
  );
}
