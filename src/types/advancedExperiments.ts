export type Point = [number, number]
export type Box = [number, number, number, number]
export type DetectionMode = 'full' | 'tiles'

export type SubpixelMethod = 'sift' | 'xfeat' | 'direct_zncc' | 'warped_zncc'

interface SubpixelSummary {
  mean_corner_px: number | null; median_corner_px: number | null
  auc_1px: number; auc_3px: number; auc_5px: number
  mean_inliers: number; mean_ms: number; mean_refined: number; failures: number
}

export interface SubpixelAblation {
  dataset: string; device: string; seed: number; pairs: number; image: string
  results: Record<SubpixelMethod, SubpixelSummary>
  groups: Record<'viewpoint' | 'illumination', Record<SubpixelMethod, SubpixelSummary>>
  course_pairs: Array<{ id: string; results: Record<SubpixelMethod, { corner_px: number | null; match_px: number | null }> }>
  figure_case: { pair: string; corner: number }
}

export interface Detection {
  box: Box
  label: string
  score: number
  new_from_tiles?: boolean
}

export interface DetectionResult {
  boxes: Detection[]
  width: number
  height: number
  tiles: number
  model: string
  device: string
  elapsed_ms: number
  detector?: string
  class_counts?: Record<string, number>
  new_count?: number
  full_count?: number
  full_elapsed_ms?: number
}

export interface CocoScores {
  ap: number; ap50: number; ap_small: number; ar_small: number; p50_ms: number; p95_ms: number
  small_tp_iou50?: number; small_fp_iou50?: number; predictions?: number; parameters?: number
}

export interface CocoDetectorScores extends CocoScores { model: string; mask_ap?: number }

interface ImageRender { image: string; detections: Array<{ label: string; score: number }>; cpu_latency_ms: number }

export type SahiScene = 'dense_traffic' | 'dense_herd'

interface SampleComparison { image: string; width: number; height: number }

export interface DetectionVisuals {
  hog_pipeline: { image: string; frame: number; windows: number; merged_regions: number; balanced_accuracy: number; training_patches: number; held_out_patches: number }
  viola_jones_ablation: { image: string; preprocess: string; runs: Array<{ input: string; scale_factor: number; min_neighbors: number; boxes: number; elapsed_ms: number }> }
  two_stage_compare: { orig: string; source: string; weights: string; score_threshold: number; faster_rcnn: ImageRender; mask_rcnn: ImageRender }
  coco_samples?: {
    confidence: number; nms_iou: number; yolo_parameters: number
    sahi: Record<SahiScene, SampleComparison & {
      full: string; tiles: string; full_count: number; tile_count: number; new_count: number
      rtx4090_small_matches?: Record<DetectionMode, number>
    }>
    street: SampleComparison & {
      yolo: string; faster: string; yolo_count: number; faster_count: number
      rtdetr?: string; rtdetr_count?: number; rtdetr_classes?: Record<string, number>
    }
  }
}

export interface DetectionMetrics {
  image: string
  truth: Box[]
  sample_count: number
  confidence_threshold: number
  results: Record<DetectionMode, DetectionResult & { tp: number; fp: number; fn: number; p50_ms: number; p95_ms: number }>
  coco?: { dataset: string; image_count: number; device: string; small_recovered: number; small_lost: number; tile_size: number; tile_stride: number;
    model?: string;
    results: Record<DetectionMode, CocoScores> & {
      fused?: CocoScores & { small_recovered?: number; small_lost?: number; tile_max_px_area?: number }
    } } | null
  twostage?: { image_count: number; device: string; seed?: number; results: CocoDetectorScores[] } | null
  classroom?: {
    yolov1?: { output_shape: number[]; initialized_loss: number; image: string } | null
    yolov3?: { scales: number[]; detections: Array<{ label: string; score: number }>; image: string } | null
    classical?: { hog: { training_patches: number; held_out_patches: number; balanced_accuracy: number; slide_windows: number; merged_regions: number };
      viola_jones: { parameters: Array<{ scale_factor: number; min_neighbors: number; boxes: number; elapsed_ms: number }> } } | null
  }
  visuals?: DetectionVisuals
}

export type LiveDetector = 'yolov8n' | 'yolov8n_tiles' | 'faster_rcnn' | 'viola_jones'
export type DetectionPreset = 'dense_traffic' | 'street_occluded' | 'group_faces'
export interface LivePresetCandidates {
  device: string; conf_floor: number; tile_size: number; tile_stride: number
  presets: Record<DetectionPreset, SampleComparison & {
    chapter: 'ch5' | 'ch6'
    detectors: Record<LiveDetector, { boxes: Detection[]; elapsed_ms: number; tiles: number }>
  }>
}

export type GarbageBinKey = 'recyclable' | 'hazardous' | 'kitchen' | 'other'
export type GarbageModelKey = 'yolo44' | 'yolo4'
export type MaterialHintKey = 'none' | 'metal' | 'plastic_paper' | 'organic_wet' | 'battery_chem'
export type GarbageDecision = 'auto_sort' | 'review'
export type GarbageScores = Record<GarbageBinKey, number>

export interface GarbageSettings {
  model: GarbageModelKey
  conf: number
  nms_iou: number
  tau_c: number
  tau_d: number
  multimodal: boolean
  material_hint: MaterialHintKey
}

export interface GarbageCandidate extends Detection {
  vision_bin: GarbageBinKey
  second_score: number
  second_bin: GarbageBinKey | null
  tip: string
  clip_probs: GarbageScores | null
  clip_top_bin: GarbageBinKey | null
  clip_top_score: number | null
}

export interface GarbageItem extends GarbageCandidate {
  vision_probs: GarbageScores
  vision_margin: number
  vision_decision: GarbageDecision
  uncertain: boolean
  decision: GarbageDecision
  weights: { vision: number; clip: number; sensor: number }
  fused_probs: GarbageScores
  fused_bin: GarbageBinKey
  fused_score: number
  fused_margin: number
  fused_decision: GarbageDecision
  rescued: boolean
  bin_corrected: boolean
  center: Point
  size: Point
  gripper_mm: number
}

export interface GarbageGraspStep {
  step: number
  item_index: number
  label: string
  bin: GarbageBinKey
  decision: GarbageDecision
  center: Point
  gripper_mm: number
  action: string
  tip: string
}

interface GarbageTimings { elapsed_ms: number; clip_ms: number; device: string }

export interface GarbageDetectResponse extends GarbageTimings {
  width: number
  height: number
  model: GarbageModelKey
  multimodal: boolean
  material_hint: MaterialHintKey
  items: GarbageItem[]
  grasp_queue: GarbageGraspStep[]
}

export interface GarbagePreset extends SampleComparison {
  id: string
  title: string
  scene_tag: string
  description: string
  recommended_hint: MaterialHintKey
  models: Record<GarbageModelKey, GarbageTimings & { candidates: GarbageCandidate[] }>
}

export interface GarbagePresetsPayload {
  conf_floor: number
  clip_limit: number
  presets: GarbagePreset[]
}

export interface FaceFold { fold: number; threshold: number; accuracy: number; true_accepts_at_target: number; false_accepts_at_target: number }
interface FaceEvaluation {
  accuracy: number; auc: number; tar: number; far: number; false_accepts: number; negative_count: number; folds: FaceFold[]
}

export interface GalleryFace { file: string; label: string; identity: string; source: string; detector_score: number; embedding: number[] }

export interface FaceVisuals {
  lbp_demo: { image: string; source: string }
  landmarks: Record<'group' | 'dense', { image: string; faces: number; threshold: number; cpu_ms: number; mean_score: number | null }> & { order: string[] }
  align_ablation: {
    image: string; threshold: number; rotation_deg: number
    pairs: Array<{
      pair: string; source: string; cos_box_crop: number; cos_aligned: number
      box_images?: [string, string]; aligned_images?: [string, string]
    }>
  }
  face_gallery: { image: string; faces: GalleryFace[]; cosine: number[][]; euclidean: number[][]; embedding_length: number;
    probe_images: Array<{ file: string; label: string }> }
  demo_pairs: { image: string; threshold: number; pairs: Array<{ a: string; b: string; truth: 'same' | 'different'; caption: string; score: number }> }
}

export interface FaceMetrics {
  model: string
  reference_threshold: number
  samples: Array<{ pair: [string, string]; truth: 'same' | 'different'; score: number }>
  lfw?: { pairs: number; images: number; detected_images: number; failed_pairs: number; target_far: number; device?: string;
    results: Record<'box_crop' | 'aligned', FaceEvaluation> } | null
  classroom?: { detected_faces: number; embedded_faces: number; embedding_length: number } | null
  visuals?: FaceVisuals
}

export type Tracker = 'deep_sort' | 'byte_track'

export interface MotMetric {
  hota: number; idf1: number; mota: number; idsw: number
  deta?: number; assa?: number; fp?: number; fn?: number; gt_dets?: number
}

export interface MotProtocol extends Record<Tracker, MotMetric> {
  id: string; scene: string; label: string; detector: string; frames: number; gt_dets: number; note: string
}

export type LazyReidMethod = Tracker | 'ungated_reid' | 'clean_reid'

interface LazyReidScores extends MotMetric {
  deta: number; assa: number; reid_calls: number; reid_batches: number; reid_crops: number
}

interface RelinkAudit { correct: number; wrong: number; unknown: number }

export interface LazyReidAblation {
  dataset: string; image: string
  sequences: Array<{
    name: string; frames: number; results: Record<LazyReidMethod, LazyReidScores>
    relinks: Record<'ungated_reid' | 'clean_reid', RelinkAudit>
  }>
  config: { clean_stride: number; clean_score: number; max_overlap: number; max_gap: number; ema: number }
  case: { frames: [number, number, number]; gt_id: number; baseline_ids: [number, number]; clean_id: number } | null
}

export interface TrackingVisuals {
  vtest_frames: { folder: string; count: number; width: number; bytes: number }
  lk_vs_farneback: { image: string; rows: Array<{ frame: number; corners: number; tracked: number; moving_trails: number; farneback_p95: number }> }
  mot_keyframes: { image: string; frames: number[]; times: number[]; summary: Record<Tracker, { new_ids: number; ids: number[] }> }
  traffic_counting: { image: string; video: string; seconds: number; processed_frames: number; tracks: number; class_counts: Record<string, number>;
    line_crossings: number; cpu_p50_ms: number; tracker: string; test_video_check: { frames: number; tracks: number; line_crossings: number; note: string } }
}

export interface TrackingMetrics {
  flow: { images: string[]; frame_pairs: number; median_lk_valid: number; fps: number; farneback_p95_px_per_frame: number[]; lk_valid_pairs_by_frame: number[] }
  kalman: {
    truth: Point[]; observed: Array<Point | null>; filtered: Point[]; gap_frames: number[]
    observation_rmse: number; filter_rmse: number; gap_rmse: number
  }
  tracking: { frame_count: number; fps: number; unique_ids: Record<Tracker, number>; detector_confidence: number }
  mot?: { dataset: string; frames: number; fps: number; detector: string; results: Record<Tracker, MotMetric> } | null
  mot_benchmark?: { default_id: string; protocols: MotProtocol[] }
  lazy_reid_ablation?: LazyReidAblation
  classroom?: { model: string; frames: number; fps: number; unique_ids: number } | null
  visuals?: TrackingVisuals
}

export interface Track { id: number; box: Box }
export interface TrackFrame { time: number; deep_sort: Track[]; byte_track: Track[] }
export interface TrackingReplay {
  fps: number; width: number; height: number; frames: TrackFrame[]
  engine?: string; trackers?: Partial<Record<Tracker, string>>
}

export type SotState = 'tracking' | 'predicted' | 'lost'
export type SotInitMethod = 'sam' | 'box' | 'point'
export interface SotFrame {
  frame: number; time: number; raw: Box | null; filtered: Box | null; score: number; state?: SotState
}
export interface SotTrackPreset {
  id?: string; label?: string; click?: Point; init_method?: SotInitMethod
  init_box: Box; init_polygon: Point[]; sam_ms: number; track_p50_ms: number | null; tracked_frames: number; frames: SotFrame[]
}
export interface SotDemo {
  source: string; tracker: string; width: number; height: number; fps: number; presets: SotTrackPreset[]
}
export type SotVideoResult = SotTrackPreset & Pick<SotDemo, 'tracker' | 'width' | 'height' | 'fps'>

export interface ActionVisuals {
  pose_cmp_frames: { folder: string; count: number; width: number }
  joint_frames: { folder: string; count: number; width: number }
  pose_3paradigms: { image: string; sample: number; video_frame: number; people: Record<'alphapose' | 'openpose' | 'yolov8_pose', number> }
  i3d_strips: Record<string, { image: string; frames: number[]; fps: number }>
}

interface Latency { p50: number; p95: number }
interface PoseTiming {
  model: string; device: string; frames: number; frames_with_detections: number; multiperson_frames: number
  mean_people: number; max_people: number; gpu_latency_ms?: Latency
}
export interface CocoKeypointModel {
  model: string; params_m: number; ap: number; ap50: number; ap75: number; ap_m: number; ap_l: number
  ar: number; p50_ms: number; fps: number
}

export type CiAkfMethod = 'raw' | 'fixed_15' | 'fixed_100' | 'confidence_r' | 'innovation_q' | 'ci_akf'

interface CiAkfScores {
  rmse_px: number; jitter_px_frame2: number; fast_rmse_px: number; angle_mae_deg: number; lag_frames: number
}

export interface CiAkfAblation {
  image: string; seed: number; frames: number; joints: number
  noise: { injected_outliers: number; scored_joints: number; scored_fast_joints: number }
  filter: { r0: number; q0: number; confidence_high: number; confidence_floor: number; tau: number; alpha: number; max_scale: number }
  results: Record<CiAkfMethod, CiAkfScores>
  scan: Record<string, CiAkfScores>
  videos: Record<'pose.mp4' | 'dance_demo.mp4', {
    frames: number; results: Record<'raw' | 'fixed_100' | 'ci_akf', CiAkfScores>
  }>
  figure_case: {
    frame: number; reference_deg: number
    fixed_100: { frame: number; degrees: number }; ci_akf: { frame: number; degrees: number }
  }
}

export interface ActionMetrics {
  i3d: { model: string; device: string; cases: Array<{ sample: string; frames: number; fps: number; windows: number; top5: Array<{ label: string; probability: number }> }> }
  joints: { frame_count: number; raw_accel_rms_px_frame2: number; filtered_accel_rms_px_frame2: number; matched_joint_triplets: number; confidence_threshold: number }
  alphapose?: { model: string; device: string; frames_with_detections: number; frame_count: number; latency_ms?: Latency }
  openpose?: { model: string; device: string; frames_with_detections: number; multiperson_frames: number; frames: number; latency_ms: Latency } | null
  yolov8_pose?: PoseTiming & { latency_ms: Latency }
  yolov8m_pose?: PoseTiming
  coco_keypoints?: { dataset: string; images: number; device: string; models: CocoKeypointModel[] }
  ci_akf_ablation?: CiAkfAblation
  visuals?: ActionVisuals
}

export interface JointFrame { frame: number; raw: Array<Point | null>; filtered: Array<Point | null> }
export interface JointReplay { width: number; height: number; fps: number; frames: JointFrame[]; model?: string }
export interface DanceSegment { id: string; label: string; start_frame: number; end_frame: number; focus: string }
export interface DancePoseData extends JointReplay {
  video: string; frame_count: number; duration_sec: number; valid_end_frame: number; segments: DanceSegment[]
  raw_accel_rms?: number; filtered_accel_rms?: number
}
export interface PoseComparisonReplay {
  width: number; height: number; fps: number
  frames: Array<{ alpha: Array<Array<Point | null>>; openpose: Array<Array<Point | null>> }>
}
export interface PoseYoloReplay { width: number; height: number; fps: number; model: string; device: string; frames: Array<{ people: Array<Array<Point | null>> }> }
