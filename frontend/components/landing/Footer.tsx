import Link from "next/link";
import { ConstellationMark } from "./ConstellationMark";

const GROUPS = [
  {
    title: "Product",
    links: [
      { label: "How it works", href: "#how-it-works" },
      { label: "Pricing", href: "#pricing" },
      { label: "Log in", href: "/login" },
    ],
  },
  {
    title: "Company",
    links: [{ label: "About — coming soon", href: "#" }],
  },
  {
    title: "Legal",
    links: [{ label: "Terms — coming soon", href: "#" }, { label: "Privacy — coming soon", href: "#" }],
  },
];

export function Footer() {
  return (
    <footer className="border-t border-border-hairline py-14">
      <div className="mx-auto max-w-landing px-6">
        <div className="grid gap-10 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <Link href="/" className="flex items-center gap-2 transition-opacity duration-standard hover:opacity-80">
              <ConstellationMark size={20} />
              <span className="font-serif text-body-lg text-text-primary">AetherCV</span>
            </Link>
            <p className="mt-3 max-w-xs text-body-sm leading-relaxed text-text-tertiary">
              An evidence-grounded research workspace for computer vision literature.
            </p>
          </div>
          {GROUPS.map((group) => (
            <div key={group.title}>
              <p className="font-sans text-body-sm text-text-secondary">{group.title}</p>
              <ul className="mt-3 space-y-2.5">
                {group.links.map((link) => (
                  <li key={link.label}>
                    <Link
                      href={link.href}
                      className="text-body-sm text-text-tertiary transition-colors duration-standard ease-standard hover:text-text-primary"
                    >
                      {link.label}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
        <div className="mt-12 flex flex-col-reverse items-center justify-between gap-4 border-t border-border-hairline pt-6 sm:flex-row">
          <p className="font-sans text-body-sm text-text-tertiary">
            © {new Date().getFullYear()} AetherCV. Built by Anupam Kumar.
          </p>
        </div>
      </div>
    </footer>
  );
}
