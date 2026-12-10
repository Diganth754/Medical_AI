import { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, FileText, Sparkles, Stethoscope } from 'lucide-react';
import { Gray, gaussianBlur } from '@/lib/imaging';
import { AnomalyReport, computeAnomaly, toTensor } from '@/lib/models';
import { ModalityBundle } from '@/lib/trainer';
import { IMG, MODALITIES, ModalityId, PATHOLOGY_CLASSES } from '@/lib/types';
import { GrayCanvas, Panel } from './shared';
import { Slider } from './Module1';

export interface Module3Props {
  modality: ModalityId;
  gray: Gray | null;
  sourceLabel: string;
  patientRef: string;
  bundle: ModalityBundle | undefined;
  retraining: boolean;
}

export function Module3({ modality, gray, sourceLabel, patientRef, bundle, retraining }: Module3Props) {
  const [threshold, setThreshold] = useState(0.16);
  const [report, setReport] = useState<AnomalyReport | null>(null);
  const [recon, setRecon] = useState<Gray | null>(null);
  const [showOverlay, setShowOverlay] = useState(true);

  const spec = MODALITIES[modality];
  const classes = PATHOLOGY_CLASSES[modality];

  // run autoencoder whenever the image or model changes
  useEffect(() => {
    if (!bundle || !gray || retraining) {
      setRecon(null);
      setReport(null);
      return;
    }
    const t = toTensor(gray);
    try {
      const out = bundle.models.ae.predict(t) as import('@tensorflow/tfjs').Tensor4D;
      const data = out.dataSync() as Float32Array;
      setRecon(Array.from(data) as unknown as Gray);
    } finally {
      t.dispose();
    }
  }, [bundle, gray, retraining]);

  const smoothedRecon = useMemo(() => (recon ? gaussianBlur(recon, 0.6) : null), [recon]);

  useEffect(() => {
    if (!gray || !smoothedRecon) {
      setReport(null);
      return;
    }
    setReport(computeAnomaly(gray, smoothedRecon, spec.pixelMm, 5, threshold));
  }, [gray, smoothedRecon, threshold, spec.pixelMm]);

  // classifier impression feeding the diagnostic summary
  const cnnVerdict = useMemo(() => {
    if (!bundle || !gray || retraining) return null;
    const t = toTensor(gray);
    try {
      const out = (bundle.models.cnn.predict(t) as import('@tensorflow/tfjs').Tensor2D).arraySync() as number[][];
      const probs = out[0];
      const idx = probs.indexOf(Math.max(...probs));
      return { idx, name: classes[idx]?.name ?? '', abnormal: classes[idx]?.abnormal ?? false, conf: probs[idx] };
    } finally {
      t.dispose();
    }
  }, [bundle, gray, retraining, classes]);

  const heatCanvas = (ctx: CanvasRenderingContext2D, scale: number) => {
    if (!report) return;
    const ov = document.createElement('canvas');
    ov.width = IMG;
    ov.height = IMG;
    const octx = ov.getContext('2d')!;
    const data = new Uint8ClampedArray(IMG * IMG * 4);
    for (let i = 0; i < IMG * IMG; i++) {
      const v = Math.min(1, report.heatmap[i] * 1.4);
      // green -> yellow -> red colormap
      const r = v < 0.5 ? v * 2 : 1;
      const g = v < 0.5 ? 1 : 1 - (v - 0.5) * 2;
      data[i * 4] = Math.round(255 * r);
      data[i * 4 + 1] = Math.round(200 * g);
      data[i * 4 + 2] = 40;
      data[i * 4 + 3] = Math.round(200 * v);
    }
    octx.putImageData(new ImageData(data, IMG, IMG), 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(ov, 0, 0, IMG * scale, IMG * scale);

    if (showOverlay && report) {
      ctx.strokeStyle = '#f43f5e';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 3]);
      report.boxes.forEach((b) => {
        ctx.strokeRect(b.x * scale, b.y * scale, b.w * scale, b.h * scale);
      });
      ctx.setLineDash([]);
      if (report.boxes[0]) {
        const b = report.boxes[0];
        ctx.fillStyle = 'rgba(244,63,94,0.9)';
        ctx.fillRect(b.x * scale, Math.max(0, b.y * scale - 16), 92, 14);
        ctx.fillStyle = '#fff';
        ctx.font = '10px ui-sans-serif';
        ctx.fillText(
          `${(b.score * 100).toFixed(0)}% err`,
          b.x * scale + 4,
          Math.max(10, b.y * scale - 5),
        );
      }
    }
  };

  const hasAnomaly = report && report.boxes.length > 0;
  const topClass = cnnVerdict;

  return (
    <div className="grid gap-4 lg:grid-cols-[auto_1fr]">
      <div className="space-y-3">
        <div className="relative mx-auto w-fit">
          <GrayCanvas gray={gray} size={288} className="rounded-xl border border-slate-700" overlay={heatCanvas} />
          {hasAnomaly ? (
            <div className="absolute right-2 top-2 flex items-center gap-1 rounded-full bg-rose-500/90 px-2.5 py-1 text-[11px] font-semibold text-white shadow">
              <AlertTriangle className="h-3 w-3" />
              {report!.boxes.length} region{report!.boxes.length > 1 ? 's' : ''} flagged
            </div>
          ) : (
            report && (
              <div className="absolute right-2 top-2 rounded-full bg-emerald-500/90 px-2.5 py-1 text-[11px] font-semibold text-white shadow">
                No focal anomaly
              </div>
            )
          )}
        </div>
        <button
          onClick={() => setShowOverlay(!showOverlay)}
          className={`mx-auto flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
            showOverlay ? 'bg-rose-500/20 text-rose-300 ring-1 ring-rose-400/50' : 'bg-slate-800/60 text-slate-400 hover:text-slate-200'
          }`}
        >
          <Sparkles className="h-3.5 w-3.5" />
          Show bounding boxes
        </button>
        <div className="mx-auto w-full max-w-[288px]">
          <Panel title="Reconstruction error">
            <Slider
              label="Anomaly threshold"
              value={threshold}
              min={0.05}
              max={0.4}
              step={0.01}
              onChange={setThreshold}
              format={(v) => v.toFixed(2)}
            />
            <div className="grid grid-cols-3 gap-2 text-center text-[11px]">
              <Stat label="Mean |Δ|" value={report ? report.meanError.toFixed(4) : '—'} />
              <Stat label="Peak |Δ|" value={report ? report.maxError.toFixed(3) : '—'} />
              <Stat label="Lesion area" value={report ? `${report.lesionAreaMm2.toFixed(0)} mm²` : '—'} />
            </div>
            <p className="text-[11px] leading-relaxed text-slate-500">
              Error = |input − reconstruction| per pixel. A 5-px margin is ignored to suppress border
              artifacts. Regions above threshold are clustered into bounding boxes.
            </p>
          </Panel>
        </div>
      </div>

      <div className="space-y-4">
        <Panel title="Diagnostic summary">
          {report && topClass ? (
            <div className="space-y-3 text-xs leading-relaxed text-slate-300">
              <div className="flex items-start gap-2">
                <Stethoscope className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
                <div className="space-y-1.5">
                  <p>
                    <span className="font-semibold text-white">Findings:</span>{' '}
                    {hasAnomaly
                      ? `The autoencoder flags ${report!.boxes.length} focal region(s) of elevated reconstruction error in the ${spec.scanLabel.toLowerCase()}. The dominant region measures approximately ${(report!.boxes[0].w * spec.pixelMm).toFixed(1)} × ${(report!.boxes[0].h * spec.pixelMm).toFixed(1)} mm (≈ ${report!.lesionAreaMm2.toFixed(0)} mm², peak error ${(report!.boxes[0].score * 100).toFixed(0)}%).`
                      : `No focal region exceeds the anomaly threshold. Pixel-wise reconstruction error is uniformly low (mean ${report!.meanError.toFixed(4)}), consistent with the model reconstructing this ${spec.scanLabel.toLowerCase()} without difficulty.`}
                  </p>
                  <p>
                    <span className="font-semibold text-white">Classifier impression:</span>{' '}
                    <span className={topClass.abnormal ? 'text-rose-300' : 'text-emerald-300'}>
                      {topClass.name}
                    </span>{' '}
                    ({(topClass.conf * 100).toFixed(1)}% confidence){' '}
                    {topClass.abnormal ? '— pathology-class feature detected.' : '— unremarkable study.'}
                  </p>
                  <p>
                    <span className="font-semibold text-white">Recommendation:</span>{' '}
                    {hasAnomaly && topClass.abnormal
                      ? `Correlate with clinical findings; consider ${modality === 'mri' ? 'contrast-enhanced MRI and neurosurgical consult' : modality === 'xray' ? 'CT follow-up and sputum culture' : 'dermatology referral for excisional biopsy'}. Structured follow-up advised.`
                      : hasAnomaly
                        ? 'Focal reconstruction error without classifier pathology support; compare with prior imaging.'
                        : 'Routine screening interval. No immediate action required.'}
                  </p>
                </div>
              </div>
              <div className="rounded-lg bg-slate-950/60 px-3 py-2 font-mono text-[10px] text-slate-400">
                <div>PATIENT REF: {patientRef || 'UNSPECIFIED'}</div>
                <div>MODALITY: {spec.name.toUpperCase()} | BUFFER: {IMG}×{IMG} @ {spec.pixelMm} mm/px</div>
                <div>
                  VERDICT: {hasAnomaly ? `ANOMALY (${report!.boxes.length} region(s), ${report!.lesionAreaMm2.toFixed(0)} mm²)` : 'NO FOCAL ANOMALY'} | CLASSIFIER: {topClass.name.toUpperCase()} @ {(topClass.conf * 100).toFixed(1)}%
                </div>
                <div>NOTE: Research demonstration — not a medical device.</div>
              </div>
              <button
                onClick={() => {
                  const text = [
                    `MODIGEN AI — ${spec.name} DIAGNOSTIC SUMMARY`,
                    `Patient ref: ${patientRef || 'UNSPECIFIED'}`,
                    `Source: ${sourceLabel}`,
                    '',
                    `Findings: ${hasAnomaly ? `${report!.boxes.length} focal region(s), dominant ≈${report!.lesionAreaMm2.toFixed(0)} mm², peak error ${(report!.boxes[0].score * 100).toFixed(0)}%` : 'No focal anomaly above threshold.'}`,
                    `Classifier: ${topClass.name} (${(topClass.conf * 100).toFixed(1)}%)`,
                    `Recommendation: see on-screen report.`,
                    'Note: research demonstration only.',
                  ].join('\n');
                  const blob = new Blob([text], { type: 'text/plain' });
                  const a = document.createElement('a');
                  a.href = URL.createObjectURL(blob);
                  a.download = `diagnostic-summary-${modality}.txt`;
                  a.click();
                  URL.revokeObjectURL(a.href);
                }}
                className="flex items-center gap-1.5 rounded-lg bg-cyan-500/20 px-3 py-1.5 text-xs font-medium text-cyan-300 ring-1 ring-cyan-400/40 transition hover:bg-cyan-500/30"
              >
                <FileText className="h-3.5 w-3.5" />
                Export summary (.txt)
              </button>
            </div>
          ) : (
            <p className="text-xs text-slate-500">
              {retraining ? 'Model retraining in progress…' : 'Load a scan to generate the summary.'}
            </p>
          )}
        </Panel>

        <Panel title="How anomaly detection works here">
          <p className="text-[11px] leading-relaxed text-slate-500">
            The denoising autoencoder is trained only on each modality's synthetic dataset with noisy
            inputs and clean targets, so it learns a compressed latent representation (8×8×4
            bottleneck) of normal appearance via conv2d → conv2dTranspose decoding. Because it has
            seen pathology examples during training but is optimized for global reconstruction, regions
            the model cannot reproduce faithfully (irregular lesion texture) light up in the
            |input − output| error map — the red/yellow heatmap — and get clustered into tight bounding
            boxes. Estimated lesion area uses the modality's pixel spacing
            ({spec.pixelMm} mm/px → {(spec.pixelMm * spec.pixelMm).toFixed(2)} mm² per pixel).
          </p>
        </Panel>
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg bg-slate-950/60 px-2 py-1.5">
      <div className="text-[10px] text-slate-500">{label}</div>
      <div className="font-mono text-xs text-cyan-300">{value}</div>
    </div>
  );
}
