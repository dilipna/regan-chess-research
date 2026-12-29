"use client";

import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";

/** The outline beside the article. It marks the section being read. */
export function Contents({ items }: { items: readonly (readonly [string, string])[] }) {
  const [current, setCurrent] = useState("");
  useEffect(() => {
    let frame = 0;
    // The section being read is the last one whose heading has passed the top of the window.
    const read = () => {
      frame = 0;
      const end = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
      let found = "";
      for (const [href] of items) {
        const top = document.getElementById(href.slice(1))?.getBoundingClientRect().top;
        if (top !== undefined && (end || top <= 120)) found = href;
      }
      setCurrent(found);
    };
    const schedule = () => { frame ||= requestAnimationFrame(read); };
    schedule();
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
    };
  }, [items]);

  return (
    <nav aria-label="Contents" className="sticky top-20 hidden self-start text-[13.5px] xl:block">
      <p className="eyebrow mb-2">Contents</p>
      <ul className="grid gap-1.5 border-l border-rule">
        {items.map(([href, label]) => (
          <li key={href}>
            <a href={href} aria-current={current === href ? "location" : undefined}
              className={cn("-ml-px block border-l border-transparent pl-3 text-ink-3 hover:border-ink hover:text-ink", current === href && "border-ink font-medium text-ink")}>
              {label}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}
