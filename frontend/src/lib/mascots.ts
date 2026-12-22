export interface AgentMascotSpec {
  id: "cut" | "type" | "motion" | "sound" | "camera";
  name: string;
  role: string;
  caption: string;
  src: string;
  accentHex: string;
}

export const HERO_MASCOT_SRC = "/mascots/hero.webp";

export const AGENT_MASCOTS: AgentMascotSpec[] = [
  {
    id: "cut",
    name: "Cut & Scout",
    role: "Hook Architect & VAD",
    caption: "Finds complete arcs, cold-open swaps, and trims dead air while protecting comedic pauses.",
    src: "/mascots/agents/cut.webp",
    accentHex: "#D92D20",
  },
  {
    id: "type",
    name: "Type Director",
    role: "Typography & Captions",
    caption: "Places behind-head words, Hindi/Hinglish HarfBuzz captions, and sans + italic pull quotes.",
    src: "/mascots/agents/type.webp",
    accentHex: "#15803D",
  },
  {
    id: "motion",
    name: "Motion Artist",
    role: "2.5D Cutaways & Flow",
    caption: "Composes 3D card dives, flow comparisons, glowing orb charts, and dotted title scenes.",
    src: "/mascots/agents/motion.webp",
    accentHex: "#BE185D",
  },
  {
    id: "sound",
    name: "Sound Master",
    role: "Music Guard & -14 LUFS",
    caption: "Preserves music videos automatically, adds punchline vacuums, and locks broadcast loudness.",
    src: "/mascots/agents/sound.webp",
    accentHex: "#9F1239",
  },
  {
    id: "camera",
    name: "Camera & Critic",
    role: "Framing & Visual QA",
    caption: "Locks speaker eyes, executes 5-frame multimodal Pass B audits, and nudges overlaps clear.",
    src: "/mascots/agents/camera.webp",
    accentHex: "#E54826",
  },
];

const KNOWN_LOOK_MASCOTS = new Set([
  "classic",
  "aurora",
  "layercut",
  "billboard",
  "wine",
  "eclipse",
  "spiral",
  "explainer",
  "retro",
  "vox_collage",
]);

export function getLookMascotSrc(presetId?: string | null): string {
  const key = (presetId || "classic").trim().toLowerCase();
  if (key === "auto") return HERO_MASCOT_SRC;
  if (KNOWN_LOOK_MASCOTS.has(key)) {
    return `/mascots/looks/${key}.webp`;
  }
  return "/mascots/looks/classic.webp";
}

export function getApprovalRowAgentSrc(kind?: string | null): string {
  const k = (kind || "").toLowerCase();
  if (k === "sfx") return "/mascots/agents/sound.webp";
  if (k === "cutaway" || k === "scene") return "/mascots/agents/motion.webp";
  return "/mascots/agents/type.webp";
}
