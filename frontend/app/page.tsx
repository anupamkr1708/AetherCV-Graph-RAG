import { Nav } from "@/components/landing/Nav";
import { Hero } from "@/components/landing/Hero";
import { WhatIs } from "@/components/landing/WhatIs";
import { GraphRagExplainer } from "@/components/landing/GraphRagExplainer";
import { EvidenceVerification } from "@/components/landing/EvidenceVerification";
import { Workflow } from "@/components/landing/Workflow";
import { FeatureGrid } from "@/components/landing/FeatureGrid";
import { UseCases } from "@/components/landing/UseCases";
import { Testimonials } from "@/components/landing/Testimonials";
import { Faq } from "@/components/landing/Faq";
import { Pricing } from "@/components/landing/Pricing";
import { FinalCta } from "@/components/landing/FinalCta";
import { Footer } from "@/components/landing/Footer";

export default function LandingPage() {
  return (
    <div className="min-h-dvh bg-surface-base">
      <Nav />
      <main>
        <Hero />
        <WhatIs />
        <GraphRagExplainer />
        <EvidenceVerification />
        <Workflow />
        <FeatureGrid />
        <UseCases />
        <Testimonials />
        <Faq />
        <Pricing />
        <FinalCta />
      </main>
      <Footer />
    </div>
  );
}
