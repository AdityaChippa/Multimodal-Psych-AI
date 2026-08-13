"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Overview" },
  { href: "/facial", label: "Facial" },
  { href: "/speech", label: "Speech" },
  { href: "/numeric", label: "Numeric" },
  { href: "/fusion", label: "Fusion" },
  { href: "/results", label: "Results" },
  { href: "/history", label: "History" },
  { href: "/about", label: "About" },
];

export function Nav() {
  const pathname = usePathname();
  return (
    <nav className="border-b border-hairline bg-canvas">
      <div className="mx-auto flex max-w-[1200px] flex-wrap items-center gap-x-6 gap-y-2 px-6 py-4">
        <Link href="/" className="font-mono text-xs uppercase tracking-[0.16em]">
          Multimodal&nbsp;Psych&nbsp;AI
        </Link>
        <div className="ml-auto flex flex-wrap gap-x-5 gap-y-1">
          {LINKS.map((link) => (
            <Link
              key={link.href}
              href={link.href}
              className={`link-underline font-mono text-[11px] uppercase tracking-[0.12em] ${
                pathname === link.href ? "text-ink" : "text-muted"
              }`}
            >
              {link.label}
            </Link>
          ))}
        </div>
      </div>
    </nav>
  );
}
