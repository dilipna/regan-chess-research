"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";
import { PHASES, headerLinks, phaseOf } from "@/lib/site/phases";
import { RESEARCH } from "@/lib/site/research";

const SITE = [
  { href: "/#results", label: "Results", wide: true },
  { href: "/#demo", label: "Demo", wide: true },
  ...PHASES.map((p) => ({ href: p.home, label: p.id === "chess" ? "Chess study" : "LLM internals", wide: false })),
];

// One quiet header for the whole site: the author's name, the main sections, then the key pages of the current study.
export function Nav() {
  const path = usePathname();
  const [hash, setHash] = useState("");
  useEffect(() => {
    const read = () => setHash(window.location.hash);
    const raf = requestAnimationFrame(read);
    window.addEventListener("hashchange", read);
    return () => { cancelAnimationFrame(raf); window.removeEventListener("hashchange", read); };
  }, [path]);
  const phase = phaseOf(path);
  const links = phase ? headerLinks(phase) : [];
  const isActive = (href: string) => {
    const [p, h] = href.split("#");
    if (h) return path === p && hash === `#${h}`;
    if (p === "/latent") return path === "/latent";
    return path === p || path.startsWith(`${p}/`);
  };
  return (
    <>
      <header className="sticky top-0 z-40 border-b border-rule bg-[var(--bg)]/95 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-[1160px] items-center justify-between gap-3 px-4 sm:px-6">
          <Link href="/" className="shrink-0 font-serif text-[17px] font-semibold tracking-tight text-ink" aria-label="Home">
            <span className="max-sm:hidden">{RESEARCH.author}</span>
            <span className="sm:hidden">{RESEARCH.author.split(" ")[0]}</span>
          </Link>
          <nav aria-label="Main" className="flex min-w-0 items-center gap-0.5 text-[13.5px] sm:gap-1">
            {SITE.map((l) => (
              <Link key={l.href} href={l.href} aria-current={phase && phase.home === l.href ? "true" : undefined}
                className={cn("rounded px-2 py-1.5 whitespace-nowrap text-ink-3 transition-colors hover:text-ink sm:px-2.5",
                  l.wide && "max-md:hidden", phase?.home === l.href && "font-medium text-ink")}>
                {l.label}
              </Link>
            ))}
            <a href={RESEARCH.repo} className="rounded px-2 py-1.5 text-ink-3 transition-colors hover:text-ink sm:px-2.5">GitHub</a>
          </nav>
        </div>
      </header>
      {phase && (
        <div className="border-b border-rule bg-paper-2">
          <nav aria-label={`${phase.label} study pages`} className="no-scrollbar mx-auto flex h-10 max-w-[1160px] items-center gap-1 overflow-x-auto px-4 sm:px-6">
            <span className="mr-2 shrink-0 text-[12.5px] text-ink-3">{phase.plain}</span>
            {links.map((l) => (
              <Link key={l.href} href={l.href} aria-current={isActive(l.href) ? "page" : undefined}
                className={cn("shrink-0 rounded px-2.5 py-1 text-[13px] whitespace-nowrap text-ink-3 transition-colors hover:text-ink",
                  isActive(l.href) && "bg-brand-soft font-medium text-brand")}>
                {l.label}
              </Link>
            ))}
            <Link href="/#all-pages" className="ml-auto shrink-0 px-2 py-1 text-[12.5px] whitespace-nowrap text-ink-3 hover:text-ink">All pages</Link>
          </nav>
        </div>
      )}
    </>
  );
}
