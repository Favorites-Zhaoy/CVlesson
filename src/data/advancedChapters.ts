import type { AdvancedChapter } from '../lib/api'

export const ADVANCED_IDS = ['ch5', 'ch6', 'ch7', 'ch8'] as const

export function isAdvancedChapter(value: string): value is AdvancedChapter {
  return ADVANCED_IDS.some(id => id === value)
}

export const ADVANCED_CHAPTERS = {
  ch5: {
    no: 'Ch.05', title: '目标检测', hw: '上机 5 全套、上机 6-1 / 6-2', lab: '小目标检测台',
    summary: '从手工特征和滑窗搜索到两阶段候选框、单阶段密集预测。',
  },
  ch6: {
    no: 'Ch.06', title: '识别', hw: '上机 6-3 / 6-4', lab: '人脸核验与考勤',
    summary: '从检测和对齐到特征嵌入、身份比对和未知拒识。',
  },
  ch7: {
    no: 'Ch.07', title: '目标跟踪', hw: '上机 7-4 / 7-5 / 7-7', lab: '点选目标追踪（SOT）',
    summary: '从相邻帧运动估计到状态预测、多目标关联和轨迹事件。',
  },
  ch8: {
    no: 'Ch.08', title: '人体动作识别', hw: '上机 7-1 / 7-2 / 7-3 / 7-6', lab: 'AI 舞蹈动作教学',
    summary: '由视频或关节点序列识别时序动作，并区分逐帧姿态、片段分类和动作定位。',
  },
} satisfies Record<AdvancedChapter, { no: string; title: string; hw: string; lab: string; summary: string }>
