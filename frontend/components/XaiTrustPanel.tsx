"use client";

import React from "react";
import { XAI_METHODS } from "../lib/api";

type Props = { inference: any };

const pct = (v?: number | null) => (typeof v === "number" ? `${Math.round(v * 100)}%` : "–");

function Badge({ ok, children }: { ok: boolean | null; children: React.ReactNode }) {
  const cls =
    ok === null
      ? "bg-slate-100 text-slate-600 border-slate-200"
      : ok
      ? "bg-emerald-50 text-emerald-700 border-emerald-200"
      : "bg-rose-50 text-rose-700 border-rose-200";
  return <span className={`px-2 py-0.5 rounded-full border text-[10px] font-bold ${cls}`}>{children}</span>;
}

/** Explains the current attribution map and how far it can be trusted, using the research evaluation of the deployed model. */
export default function XaiTrustPanel({ inference }: Props) {
  const xai = inference?.xai || {};
  const info = inference?.model_info || {};
  const method = XAI_METHODS.find((m) => m.id === xai.method);

  if (!xai.model_attribution) {
    return (
      <div className="bg-amber-50 p-3.5 rounded-xl border border-amber-200 text-xs text-amber-800 leading-relaxed">
        <span className="font-bold">Image-derived saliency only:</span> no trained model is loaded, so this map shows strong
        bone-edge gradients in the image. It is a visual aid, not an explanation of any AI decision.
      </div>
    );
  }

  const bone = xai.bone_fraction as number | null;
  const area = xai.bone_area_fraction as number | undefined;
  const enrichment = typeof bone === "number" && area ? bone / area : null;
  const research = info.xai?.[xai.method];
  const sanity = typeof research?.sanity_abs_rank_corr === "number" ? research.sanity_abs_rank_corr : null;
  const passesSanity: boolean | null = typeof research?.passes_sanity === "boolean" ? research.passes_sanity : null;
  const faithful: boolean | null = typeof research?.faithful === "boolean" ? research.faithful : null;
  const auc = info.cv_auc?.resnet50_finetuned;
  const ageAuc = info.cv_auc?.age_logreg;

  return (
    <div className="bg-slate-50 p-3.5 rounded-xl border border-slate-200/60 text-xs text-slate-600 leading-relaxed space-y-2.5">
      <p>
        <span className="font-bold text-slate-800">{method?.label || xai.label}:</span> {method?.description} Warm regions
        explain the <strong>{xai.target_label}</strong> prediction. They show what influenced the model, not that a region is
        pathological.
      </p>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        <div className="bg-white rounded-lg border border-slate-200 p-2.5">
          <div className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Attribution on bone (this image)</div>
          <div className="mt-0.5 font-mono text-slate-800">
            {pct(bone)} <span className="text-slate-400">vs bone area {pct(area)}</span>
          </div>
          {enrichment !== null && (
            <div className="mt-1">
              <Badge ok={enrichment > 1}>
                {enrichment > 1 ? `${enrichment.toFixed(1)}× more than chance` : "Not concentrated on bone"}
              </Badge>
            </div>
          )}
        </div>

        <div className="bg-white rounded-lg border border-slate-200 p-2.5">
          <div className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Method evaluation (research)</div>
          {research ? (
            <div className="mt-1 flex flex-wrap gap-1.5">
              <Badge ok={passesSanity}>
                Sanity check {passesSanity === null ? "n/a" : passesSanity ? "passed" : "failed"}
                {sanity !== null && ` (|ρ|=${sanity.toFixed(2)})`}
              </Badge>
              <Badge ok={faithful}>{faithful === null ? "Faithfulness n/a" : faithful ? "Faithful" : "Not shown faithful"}</Badge>
            </div>
          ) : (
            <div className="mt-0.5 text-slate-400">Not yet evaluated for this model.</div>
          )}
        </div>
      </div>

      {auc && (
        <div className="bg-amber-50 border border-amber-200 rounded-lg p-2.5 text-amber-800">
          <span className="font-bold">Research prototype, not for clinical use.</span> Cross-validated AUC of this model on{" "}
          {info.n_images ?? "the"} real radiographs: <span className="font-mono">{auc.auc.toFixed(2)}</span> (95% CI{" "}
          {auc.ci95[0].toFixed(2)}–{auc.ci95[1].toFixed(2)})
          {ageAuc && (
            <>
              ; patient age alone reaches <span className="font-mono">{ageAuc.auc.toFixed(2)}</span>
            </>
          )}
          .
        </div>
      )}
    </div>
  );
}
