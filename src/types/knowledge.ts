import type { FormulaToken } from './curriculum'

export type KnowledgeChapterId = 'ch1' | 'ch2' | 'ch3' | 'ch4' | 'ch5' | 'ch6' | 'ch7' | 'ch8'

export interface KnowledgeTopic {
  id: string
  tab: string
  title: string
  reference: string
  overview: string
  concepts: { title: string; definition: string; details: [string, string, string?] }[]
  formulas?: { latex: string; caption: string; tokens: FormulaToken[] }[]
  steps?: { title: string; detail: string }[]
  tables?: { label: string; columns: string[]; rows: string[][] }[]
  practice: string[]
  reading?: { label: string; url: string }[]
}

export interface KnowledgeChapter {
  title: string
  topics: KnowledgeTopic[]
  questions: { prompt: string; conclusion: string; explanation: string }[]
}
