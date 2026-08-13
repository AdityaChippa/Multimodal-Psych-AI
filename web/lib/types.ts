/** Shapes of the artifact bundle written by scripts/09_export_web_artifacts.py. */

export type StressClass = "Healthy" | "Mild_Stress" | "Moderate_Stress" | "Severe_Stress";

export interface ArtifactMeta {
  generated_at: string;
  profile: string;
  demo_mode: boolean;
  headline_metric: string;
}

export interface CIValue {
  point: number;
  lower: number;
  upper: number;
  std?: number;
  n_resamples?: number;
}

export interface AblationRow {
  id: string;
  modalities: string[];
  fusion: string;
  modality_dropout: boolean;
  test_set: string;
  macro_f1: number | null;
  accuracy: number | null;
  weighted_f1: number | null;
  roc_auc: number | null;
  regression_averaged: Record<string, number>;
  mean_alpha: Record<string, number>;
  classification_full?: ClassificationMetrics;
}

export interface ClassificationMetrics {
  accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  precision_macro: number;
  recall_macro: number;
  roc_auc_ovr_macro: number;
  per_class: Record<string, { precision: number; recall: number; f1: number; support: number }>;
  confusion_matrix: number[][];
  class_names: string[];
  n_samples: number;
}

export interface RegressionMetrics {
  per_target: Record<string, { mae: number; mse: number; rmse: number; r2: number; explained_variance: number }>;
  averaged: Record<string, number>;
}

export interface Metrics {
  _meta: ArtifactMeta;
  headline_metric: string;
  headline_rationale?: string;
  classes: StressClass[];
  regression_targets: string[];
  regression_ranges: Record<string, [number, number]>;
  branches: Record<string, any>;
  fusion: any;
  ablation: { rows?: AblationRow[]; highlight_row?: string; control_experiment?: ControlExperiment | null; missing_modality?: Record<string, any> };
  confidence_intervals: Record<string, CIValue>;
  regression_confidence_intervals?: Record<string, Record<string, CIValue>>;
  control_experiment?: ControlExperiment | null;
  missing_modality?: Record<string, any>;
  dataset?: any;
  leakage?: any;
  mapping_sensitivity?: any;
}

export interface ControlExperiment {
  macro_f1_conditioned: number;
  macro_f1_shuffled: number;
  absolute_drop: number;
  relative_drop: number;
  interpretation?: string;
}

export interface ConfusionPayload {
  class_names: string[];
  counts: number[][];
  normalised: number[][];
  n_samples: number;
}

export interface CurvePayload {
  per_class: Record<string, { fpr?: number[]; tpr?: number[]; precision?: number[]; recall?: number[]; auc?: number; baseline?: number }>;
  macro_auc?: number;
}

export interface CalibrationPayload {
  bins: { lower: number; upper: number; count: number; confidence: number | null; accuracy: number | null }[];
  ece: number;
  mean_confidence: number;
  accuracy: number;
}

export interface Embeddings3D {
  method: string;
  n_points: number;
  class_names: string[];
  points: { x: number; y: number; z: number; c: number; conf?: number }[];
}

export interface ShapGlobal {
  global: { feature_names: string[]; mean_abs_shap: number[]; per_class: Record<string, number[]>; class_names: string[]; n_samples: number };
  groups: { absolute: Record<string, number>; share: Record<string, number> };
  dependence: { features: Record<string, { x: number[]; shap: number[]; mean_abs_shap: number }> };
}

export interface WaterfallItem { feature: string; value: number | null; shap: number }
export interface Waterfall { base_value: number; items: WaterfallItem[]; sum_contributions: number; output: number; class_name: string }

export interface GalleryFacial { index: number; file: string; emotion: string; stress_label: StressClass }
export interface GallerySpeech { index: number; file: string; emotion: string; stress_label: StressClass; actor: number; sex: string }
export interface GalleryNumeric { index: number; features: Record<string, number>; true_class: StressClass; true_scores: Record<string, number> }
export interface SampleGallery {
  _meta: ArtifactMeta;
  source_split: string;
  facial: GalleryFacial[];
  speech: GallerySpeech[];
  numeric: GalleryNumeric[];
  counts: { facial: number; speech: number; numeric: number };
}

export interface TrainingCurves { models: Record<string, { history: Record<string, number>[]; best_epoch: number; best_metric: number; stopped_early: boolean }> }

/** A single run recorded on /history. */
export interface RunRecord {
  id: string;
  at: number;
  page: "facial" | "speech" | "numeric" | "fusion";
  predicted: string;
  confidence: number;
  scores?: Record<string, number>;
  modalityWeights?: Record<string, number>;
  detail?: string;
  live: boolean;
}
