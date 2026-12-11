export type Paradigm = 'classical' | 'deep' | 'both'

export type ParadigmFilter = 'all' | 'classical' | 'deep'

export type ChapterViewMode = 'scroll-narrative' | 'pipeline-stepper'

export interface FormulaToken {
  label: string
  symbol: string
  color: 'signal' | 'cobalt' | 'positive' | 'negative' | 'focus'
  meaning: string
}

export interface ChapterSection {
  id: string
  code: string
  title: string
  paradigm: Paradigm
  summary: string
  keyPoints: string[]
  formula?: {
    latex: string
    caption: string
    tokens: FormulaToken[]
  }
  stageFocus: string
}

export interface PipelineStep {
  id: string
  stepNo: string
  title: string
  paradigm: Paradigm
  description: string
  inputShape: string
  outputShape: string
  keyOperator: string
}

export interface StageParam {
  id: string
  label: string
  unit?: string
  min: number
  max: number
  step: number
  defaultValue: number
  accent?: 'signal' | 'cobalt'
}

export interface ChapterMeta {
  id: string
  code: string           // 如 "Ch.02"
  figPrefix: string      // 如 "FIG. 02"
  title: string
  subtitle: string
  stageId: string
  paradigm: Paradigm
  defaultViewMode: ChapterViewMode
  supportsPipeline?: boolean
  estimatedMinutes: number
  visualMetaphor: string
  interactiveDemoTitle: string
  interactiveCarrier: string
  tags: string[]
  sections: ChapterSection[]
  pipelineSteps?: PipelineStep[]
  stageParams: StageParam[]
}

export interface StageMeta {
  id: string
  code: string           // "STAGE 01"
  index: number
  title: string
  coreQuestion: string
  cognitiveLeap: [string, string]
  visualMetaphor: string
  accent: 'cobalt' | 'signal'
  chapterIds: string[]
}

export interface QuizQuestion {
  id: string
  chapterId: string
  chapterCode: string
  sectionAnchor: string
  paradigm: Paradigm
  prompt: string
  options: string[]
  correctIndex: number
  explanation: string
}

export interface TuningChallenge {
  id: string
  chapterId: string
  chapterCode: string
  title: string
  goal: string
  targetRange: {
    paramA: [number, number]
    paramB: [number, number]
  }
  paramALabel: string
  paramBLabel: string
  opencvApiHint: string
}

export interface LabScaffold {
  id: string
  chapterId: string
  chapterCode: string
  title: string
  objective: string
  paradigm: Paradigm
  directoryTree: string
  functionSignature: string
  tensorSpec: {
    input: string
    output: string
    notes: string
  }
}

export interface ModelEntry {
  id: string
  name: string
  year: number
  task: 'classification' | 'segmentation' | 'detection' | 'recognition'
  paradigm: Paradigm
  metricLabel: string
  metricValue: number    // 0 - 100 标尺
  fps: number            // 推理速度参考
  paramsM: number
  innovation: string
  architectureLayers: string[]
}

export interface FrontierTopic {
  id: string
  code: string
  title: string
  enTitle: string
  category: string
  summary: string
  keyPapers: { title: string; venue: string; url: string }[]
  repoUrl: string
  demoUrl: string
}
