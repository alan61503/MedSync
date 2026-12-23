export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

export const getImageUrl = (path?: string | null) => {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
};

// Must match backend/services/risk.py
export const HIGH_RISK_THRESHOLD = 0.65;
export const MODERATE_RISK_THRESHOLD = 0.35;

export type RiskColor = "red" | "amber" | "green";

export const riskColorFromScore = (score: number): RiskColor =>
  score >= HIGH_RISK_THRESHOLD ? "red" : score >= MODERATE_RISK_THRESHOLD ? "amber" : "green";

export const estimateTScore = (score: number) => -1.0 - score * 2.2;

// Must match backend/services/xai.py
export type XaiMethod = "grad_cam" | "integrated_gradients" | "occlusion";

export const XAI_METHODS: { id: XaiMethod; label: string; short: string; description: string }[] = [
  {
    id: "grad_cam",
    label: "Grad-CAM",
    short: "Grad-CAM",
    description:
      "Gradient-weighted class activation map from the last convolutional block: coarse regions whose features raised the predicted-class score.",
  },
  {
    id: "integrated_gradients",
    label: "Integrated Gradients",
    short: "Int. Gradients",
    description:
      "Pixel-level attribution accumulated along a path from a black image to the X-ray. Fine-grained, but can track image edges rather than the model.",
  },
  {
    id: "occlusion",
    label: "Occlusion sensitivity",
    short: "Occlusion",
    description:
      "How much the predicted-class probability drops when each patch is hidden. Model-agnostic and directly causal, but coarse and slower.",
  },
];
