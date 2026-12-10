export type ModalityId = 'mri' | 'xray' | 'dermoscopy';

export interface ModalitySpec {
  id: ModalityId;
  name: string;
  shortName: string;
  scanLabel: string;
  pixelMm: number; // mm per pixel for lesion area estimation
  accent: string; // tailwind color base for the modality
  description: string;
}

export interface PathologyClass {
  id: number;
  name: string;
  abnormal: boolean;
}

export const MODALITIES: Record<ModalityId, ModalitySpec> = {
  mri: {
    id: 'mri',
    name: 'Brain MRI',
    shortName: 'Brain MRI',
    scanLabel: 'Axial brain slice',
    pixelMm: 1.2,
    accent: 'cyan',
    description:
      'T1-weighted axial brain MRI. Classes: normal anatomy, glioma, meningioma, pituitary tumor.',
  },
  xray: {
    id: 'xray',
    name: 'Chest X-Ray',
    shortName: 'Chest X-Ray',
    scanLabel: 'PA chest radiograph',
    pixelMm: 2.5,
    accent: 'sky',
    description:
      'Posteroanterior chest radiograph. Classes: clear lungs, pneumonia opacity, pulmonary nodule.',
  },
  dermoscopy: {
    id: 'dermoscopy',
    name: 'Dermoscopy',
    shortName: 'Skin Lesion',
    scanLabel: 'Dermoscopy lesion image',
    pixelMm: 0.35,
    accent: 'amber',
    description:
      'Contact dermoscopy of pigmented lesions. Classes: benign nevus, melanoma, basal cell carcinoma.',
  },
};

export const PATHOLOGY_CLASSES: Record<ModalityId, PathologyClass[]> = {
  mri: [
    { id: 0, name: 'Normal', abnormal: false },
    { id: 1, name: 'Glioma', abnormal: true },
    { id: 2, name: 'Meningioma', abnormal: true },
    { id: 3, name: 'Pituitary Tumor', abnormal: true },
  ],
  xray: [
    { id: 0, name: 'Clear Lungs', abnormal: false },
    { id: 1, name: 'Pneumonia Opacity', abnormal: true },
    { id: 2, name: 'Pulmonary Nodule', abnormal: true },
  ],
  dermoscopy: [
    { id: 0, name: 'Benign Nevus', abnormal: false },
    { id: 1, name: 'Melanoma', abnormal: true },
    { id: 2, name: 'Basal Cell Carcinoma', abnormal: true },
  ],
};

export const IMG = 64;
