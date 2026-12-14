export type Point = [number, number]
export type Box = [number, number, number, number]
export type DetectionMode = 'full' | 'tiles'

export interface Detection {
  box: Box
  label: string
  score: number
}

export interface DetectionResult {
  boxes: Detection[]
  width: number
  height: number
  tiles: number
  model: string
  device: string
  elapsed_ms: number
}

export interface DetectionMetrics {
  image: string
  truth: Box[]
  sample_count: number
  results: Record<DetectionMode, DetectionResult & { tp: number; fp: number; fn: number; p50_ms: number; p95_ms: number }>
  coco?: { dataset: string; image_count: number; small_recovered: number; small_lost: number; results: Record<DetectionMode, CocoScores> } | null
  twostage?: { image_count: number; results: Array<CocoScores & { model: string; mask_ap?: number }> } | null
  classroom?: {
    yolov1?: { output_shape: number[]; initialized_loss: number; image: string } | null
    yolov3?: { scales: number[]; detections: Array<{ label: string; score: number }>; image: string } | null
    classical?: { hog: { training_patches: number; held_out_patches: number; balanced_accuracy: number; slide_windows: number; merged_regions: number };
      viola_jones: { parameters: Array<{ scale_factor: number; min_neighbors: number; boxes: number }> } } | null
  }
}

export interface CocoScores {
  ap: number; ap50: number; ap_small: number; ar_small: number; p50_ms: number; p95_ms: number
}

export interface FaceMetrics {
  model: string
  reference_threshold: number
  samples: Array<{ pair: [string, string]; truth: 'same' | 'different'; score: number }>
  lfw?: { pairs: number; images: number; detected_images: number; failed_pairs: number;
    results: Record<'box_crop' | 'aligned', FaceEvaluation> } | null
  classroom?: { detected_faces: number; embedded_faces: number; embedding_length: number } | null
}

interface FaceEvaluation {
  accuracy: number; auc: number; tar: number; far: number; false_accepts: number; negative_count: number
}

export interface TrackingMetrics {
  flow: { images: string[]; frame_pairs: number; median_lk_valid: number }
  kalman: {
    truth: Point[]; observed: Array<Point | null>; filtered: Point[]; gap_frames: number[]
    observation_rmse: number; filter_rmse: number; gap_rmse: number
  }
  tracking: { frame_count: number; fps: number; unique_ids: Record<Tracker, number> }
  mot?: { dataset: string; frames: number; fps: number; results: Record<Tracker, { hota: number; idf1: number; idsw: number; mota: number }> } | null
  classroom?: { frames: number; fps: number; unique_ids: number } | null
}

export type Tracker = 'deep_sort' | 'byte_track'
export interface Track { id: number; box: Box }
export interface TrackFrame { time: number; deep_sort: Track[]; byte_track: Track[] }
export interface TrackingReplay { fps: number; width: number; height: number; frames: TrackFrame[] }

export interface ActionMetrics {
  i3d: { cases: Array<{ sample: string; frames: number; top5: Array<{ label: string; probability: number }> }> }
  joints: { frame_count: number; raw_accel_rms_px_frame2: number; filtered_accel_rms_px_frame2: number; matched_joint_triplets: number }
  alphapose?: { frames_with_detections: number; frame_count: number }
  openpose?: { frames_with_detections: number; multiperson_frames: number; frames: number; latency_ms: { p50: number; p95: number } } | null
}

export interface JointFrame { frame: number; raw: Array<Point | null>; filtered: Array<Point | null> }
export interface JointReplay { width: number; height: number; fps: number; frames: JointFrame[]; model?: string }
export interface PoseComparisonReplay {
  width: number; height: number; fps: number
  frames: Array<{ alpha: Array<Array<Point | null>>; openpose: Array<Array<Point | null>> }>
}
