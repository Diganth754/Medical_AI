import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Brain,
  FileUp,
  Loader2,
  RefreshCw,
  ScanLine,
  Shuffle,
  Stethoscope,
} from 'lucide-react';
import { Gray, grayFromImageElement } from '@/lib/imaging';
import { initBackend } from '@/lib/models';
import { drawScanPixels } from '@/lib/synthetic';
import { ModalityBundle, trainModality, getBundle } from '@/lib/trainer';
import { IMG, MODALITIES, ModalityId, PATHOLOGY_CLASSES } from '@/lib/types';
import { Module1 } from '@/components/Module1';
import { Module2 } from '@/components/Module2';
import { Module3 } from '@/components/Module3';
import { Module4 } from '@/components/Module4';
import { Module5 } from '@/components/Module5';
import { GrayCanvas } from '@/components/shared';

type TabId = 'processing' | 'classifier' | 'anomaly' | 'gan' | 'diffusion';

const TABS: { id: TabId; num: number; label: string }[] = [
  { id: 'processing', num: 1, label: 'Image Processing' },
  { id: 'classifier', num: 2, label: 'CNN Classifier' },
  { id: 'anomaly', num: 3, label: 'Anomaly & Summary' },
  { id: 'gan', num: 4, label: 'GAN & Inpainting' },
  { id: 'diffusion', num: 5, label: 'DDPM Diffusion' },
];

export default function App() {
  const [backend, setBackend] = useState<string>('');
  const [modality, setModality] = useState<ModalityId>('mri');
  const [tab, setTab] = useState<TabId>('processing');

  const [training, setTraining] = useState(false);
  const [step, setStep] = useState('Idle');
  const [progress, setProgress] = useState(0);
  const [bundles, setBundles] = useState<Partial<Record<ModalityId, ModalityBundle>>>({});

  // scan source
  const [sourceKind, setSourceKind] = useState<'synthetic' | 'upload'>('synthetic');
  const [selClass, setSelClass] = useState(1);
  const [seed, setSeed] = useState(1337);
  const [uploadGray, setUploadGray] = useState<Gray | null>(null);
  const [patientRef, setPatientRef] = useState('MG-2026-0142');
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    initBackend().then(setBackend);
  }, []);

  const classes = PATHOLOGY_CLASSES[modality];
  const spec = MODALITIES[modality];
  const bundle = bundles[modality] ?? getBundle(modality);
  const retraining = training;

  const syntheticGray = useMemo(
    () => drawScanPixels(modality, selClass, seed) as Gray,
    [modality, selClass, seed],
  );

  const gray = sourceKind === 'upload' && uploadGray ? uploadGray : syntheticGray;
  const sourceLabel =
    sourceKind === 'upload'
      ? 'your uploaded scan'
      : `synthetic ${spec.name} — ${classes[selClass]?.name} (seed ${seed})`;

  const train = useCallback(
    async (m: ModalityId) => {
      setTraining(true);
      try {
        const b = await trainModality(m, (s, p) => {
          setStep(s);
          setProgress(p);
        });
        setBundles((prev) => ({ ...prev, [m]: b }));
      } finally {
        setTraining(false);
      }
    },
    [],
  );

  // auto-train the initial modality once the backend is up
  const startedRef = useRef(false);
  useEffect(() => {
    if (backend && !startedRef.current) {
      startedRef.current = true;
      void train('mri');
    }
  }, [backend, train]);

  const switchModality = (m: ModalityId) => {
    setModality(m);
    setSelClass(Math.min(selClass, PATHOLOGY_CLASSES[m].length - 1));
    if (!bundles[m] && !training) void train(m);
  };

  const onUpload = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        setUploadGray(grayFromImageElement(img));
        setSourceKind('upload');
        localStorage.setItem(`medigen-upload-${modality}`, reader.result as string);
      };
      img.src = reader.result as string;
    };
    reader.readAsDataURL(file);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-200">
      {/* ---------------- header ---------------- */}
      <header className="border-b border-slate-800 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-3 px-4 py-3">
          <div className="flex items-center gap-2.5">
            <div className="rounded-xl bg-gradient-to-br from-cyan-500 to-teal-600 p-2 shadow-lg shadow-cyan-500/20">
              <ScanLine className="h-5 w-5 text-white" />
            </div>
            <div>
              <h1 className="text-base font-bold leading-tight text-white">MediGen AI Workbench</h1>
              <p className="text-[11px] text-slate-500">
                Five in-browser TensorFlow.js modules — no external APIs
              </p>
            </div>
          </div>

          <div className="ml-auto flex flex-wrap items-center gap-2">
            <span className="rounded-full bg-slate-800/80 px-2.5 py-1 text-[10px] font-medium text-slate-400">
              tfjs backend: {backend || 'starting…'}
            </span>
            <input
              value={patientRef}
              onChange={(e) => setPatientRef(e.target.value)}
              placeholder="Patient ref"
              className="w-36 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 placeholder-slate-600 outline-none focus:border-cyan-500"
            />
            <button
              onClick={() => void train(modality)}
              disabled={training}
              className="flex items-center gap-1.5 rounded-lg bg-cyan-500/20 px-3 py-1.5 text-xs font-semibold text-cyan-300 ring-1 ring-cyan-400/40 transition hover:bg-cyan-500/30 disabled:opacity-40"
            >
              {training ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <RefreshCw className="h-3.5 w-3.5" />
              )}
              {training ? 'Training…' : bundle ? 'Retrain models' : 'Train models'}
            </button>
          </div>
        </div>

        {training && (
          <div className="mx-auto max-w-7xl px-4 pb-2">
            <div className="flex items-center gap-3">
              <span className="w-56 shrink-0 truncate text-[11px] text-cyan-300">{step}…</span>
              <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-teal-400 transition-all duration-300"
                  style={{ width: `${Math.round(progress * 100)}%` }}
                />
              </div>
              <span className="w-10 text-right text-[11px] tabular-nums text-slate-400">
                {Math.round(progress * 100)}%
              </span>
            </div>
          </div>
        )}
      </header>

      <main className="mx-auto max-w-7xl space-y-5 px-4 py-5">
        {/* ---------------- modality + source ---------------- */}
        <section className="grid gap-4 lg:grid-cols-[auto_1fr]">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4">
            <h2 className="mb-3 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Brain className="h-3.5 w-3.5" /> Scan source
            </h2>
            <div className="flex flex-col items-center gap-3">
              <div className="relative">
                <GrayCanvas
                  gray={gray}
                  size={160}
                  className="rounded-xl border border-slate-700 shadow-lg"
                />
                <span className="absolute bottom-1.5 left-1.5 rounded bg-slate-950/80 px-1.5 py-0.5 text-[9px] text-slate-400">
                  {IMG}×{IMG} buffer
                </span>
              </div>

              <div className="flex w-full flex-col gap-2">
                <div className="flex gap-1.5">
                  <button
                    onClick={() => setSourceKind('synthetic')}
                    className={`flex-1 rounded-lg px-2 py-1.5 text-[11px] font-medium transition ${
                      sourceKind === 'synthetic'
                        ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-400/50'
                        : 'bg-slate-800/60 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Synthetic
                  </button>
                  <button
                    onClick={() => (uploadGray ? setSourceKind('upload') : fileRef.current?.click())}
                    className={`flex flex-1 items-center justify-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-medium transition ${
                      sourceKind === 'upload'
                        ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-400/50'
                        : 'bg-slate-800/60 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <FileUp className="h-3 w-3" />
                    Upload
                  </button>
                </div>
                <input
                  ref={fileRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) onUpload(f);
                    e.target.value = '';
                  }}
                />

                <div className="flex flex-wrap gap-1">
                  {classes.map((c) => (
                    <button
                      key={c.id}
                      onClick={() => {
                        setSelClass(c.id);
                        setSourceKind('synthetic');
                      }}
                      className={`rounded px-2 py-1 text-[10px] font-medium transition ${
                        sourceKind === 'synthetic' && selClass === c.id
                          ? c.abnormal
                            ? 'bg-rose-500/20 text-rose-300 ring-1 ring-rose-400/40'
                            : 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-400/40'
                          : 'bg-slate-800/60 text-slate-500 hover:text-slate-300'
                      }`}
                    >
                      {c.name}
                    </button>
                  ))}
                </div>

                {sourceKind === 'synthetic' && (
                  <button
                    onClick={() => setSeed(Math.floor(Math.random() * 1e9))}
                    className="flex items-center justify-center gap-1.5 rounded-lg bg-slate-800/60 px-2 py-1.5 text-[11px] text-slate-300 transition hover:bg-slate-700"
                  >
                    <Shuffle className="h-3 w-3" />
                    New sample (seed {seed})
                  </button>
                )}
              </div>
            </div>
          </div>

          <div className="space-y-4">
            <div className="grid gap-2 sm:grid-cols-3">
              {(Object.values(MODALITIES) as typeof MODALITIES[ModalityId][]).map((m) => (
                <button
                  key={m.id}
                  onClick={() => switchModality(m.id)}
                  className={`rounded-xl border p-3 text-left transition ${
                    modality === m.id
                      ? 'border-cyan-400/60 bg-cyan-500/10 shadow shadow-cyan-500/10'
                      : 'border-slate-800 bg-slate-900/50 hover:border-slate-600'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-semibold text-white">{m.name}</span>
                    {bundles[m.id] ? (
                      <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 text-[9px] font-medium text-emerald-300">
                        trained
                      </span>
                    ) : training && modality === m.id ? (
                      <span className="rounded-full bg-cyan-500/20 px-2 py-0.5 text-[9px] text-cyan-300">
                        training
                      </span>
                    ) : (
                      <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[9px] text-slate-500">
                        not trained
                      </span>
                    )}
                  </div>
                  <p className="mt-1 text-[11px] leading-snug text-slate-500">{m.description}</p>
                </button>
              ))}
            </div>

            {/* ---------------- tabs ---------------- */}
            <div className="flex flex-wrap gap-1.5 rounded-xl border border-slate-800 bg-slate-900/50 p-1.5">
              {TABS.map((t) => (
                <button
                  key={t.id}
                  onClick={() => setTab(t.id)}
                  className={`flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-medium transition ${
                    tab === t.id
                      ? 'bg-slate-800 text-white shadow ring-1 ring-slate-600'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <span
                    className={`flex h-5 w-5 items-center justify-center rounded-md text-[10px] font-bold ${
                      tab === t.id ? 'bg-cyan-500 text-slate-950' : 'bg-slate-800 text-slate-500'
                    }`}
                  >
                    {t.num}
                  </span>
                  {t.label}
                </button>
              ))}
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4">
              {!bundle && !training ? (
                <div className="flex flex-col items-center gap-3 py-12 text-center">
                  <Stethoscope className="h-8 w-8 text-slate-600" />
                  <p className="max-w-sm text-sm text-slate-400">
                    The models for {spec.name} have not been trained yet. Click{' '}
                    <span className="font-semibold text-cyan-300">Train models</span> to run all five
                    TensorFlow.js training pipelines in your browser.
                  </p>
                </div>
              ) : (
                <>
                  {tab === 'processing' && (
                    <Module1 gray={gray} sourceLabel={sourceLabel} />
                  )}
                  {tab === 'classifier' && (
                    <Module2
                      modality={modality}
                      gray={gray}
                      sourceLabel={sourceLabel}
                      bundle={bundle}
                      retraining={retraining}
                    />
                  )}
                  {tab === 'anomaly' && (
                    <Module3
                      modality={modality}
                      gray={gray}
                      sourceLabel={sourceLabel}
                      patientRef={patientRef}
                      bundle={bundle}
                      retraining={retraining}
                    />
                  )}
                  {tab === 'gan' && (
                    <Module4
                      modality={modality}
                      bundle={bundle}
                      retraining={retraining}
                      uploadGray={sourceKind === 'upload' ? uploadGray : null}
                    />
                  )}
                  {tab === 'diffusion' && (
                    <Module5
                      modality={modality}
                      bundle={bundle}
                      retraining={retraining}
                      baseGray={gray}
                      baseLabel={sourceLabel}
                    />
                  )}
                </>
              )}
            </div>
          </div>
        </section>

        <footer className="pb-6 text-center text-[11px] text-slate-600">
          MediGen AI — research demonstration on synthetic imaging. All training and inference run
          locally in your browser via TensorFlow.js. Not a medical device.
        </footer>
      </main>
    </div>
  );
}
