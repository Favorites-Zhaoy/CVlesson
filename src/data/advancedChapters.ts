import type { AdvancedChapter } from '../lib/api'

export const ADVANCED_IDS = ['ch5', 'ch6', 'ch7', 'ch8'] as const

export function isAdvancedChapter(value: string): value is AdvancedChapter {
  return ADVANCED_IDS.some(id => id === value)
}

export const ADVANCED_CHAPTERS = {
  ch5: {
    no: '第 05 章', title: '目标检测', hw: '上机 5 全套、上机 6-1 / 6-2', summary: '从滑窗和级联检测过渡到两阶段候选区域、单阶段密集预测与端到端检测。',
    upgrade: '尺度门控 SAHI、COCO 五模型横评、透明包装微缺检测与智能垃圾分拣。',
    intro: '从边界框评价和候选框去重出发，通过滑窗、两阶段与单阶段上机实验比较检测范式。小目标漏检引出尺度门控切片推理，五模型横评进一步为工业微缺检测和垃圾分拣提供模型选型依据。',
  },
  ch6: {
    no: '第 06 章', title: '识别', hw: '上机 6-3 / 6-4', summary: '从人脸检测和对齐过渡到特征嵌入、身份核验与开集拒识。',
    upgrade: 'LFW 五点相似对齐消融与同图互斥聚类考勤。',
    intro: '从特征表示和阈值判决出发，在上机中练习人脸检测、合照比对与陌生人拒识。用 LFW 十折消融量化五点对齐的作用，再将对齐特征用于班级合照建库和点名。',
  },
  ch7: {
    no: '第 07 章', title: '目标跟踪', hw: '上机 7-4 / 7-5 / 7-7', summary: '从相邻帧运动估计与状态预测过渡到多目标身份关联和轨迹事件判定。',
    upgrade: 'MOT17 多协议评测、干净帧 EMA 按需重联、围栏回放与单目标交互追踪。',
    intro: '先用光流和卡尔曼仿真理解运动估计与遮挡预测，再通过车流计数观察轨迹关联。MOT17 对比揭示遮挡后的身份切换问题，由此引出干净帧外观重联，并在实验台上进一步体验单目标追踪。',
  },
  ch8: {
    no: '第 08 章', title: '人体动作识别', hw: '上机 7-1 / 7-2 / 7-3 / 7-6', summary: '从逐帧姿态估计过渡到骨架时序分析、视频动作分类与动作定位。',
    upgrade: '定参卡尔曼去抖、CI-AKF 双自适应滤波、COCO 关键点评测与舞蹈姿态分析。',
    intro: '通过真实视频比较逐帧姿态估计与片段动作分类，再以定参卡尔曼滤波建立骨架去抖基线。由抑抖与快速响应之间的矛盾引出 CI-AKF，并把平滑后的骨架与关节角度用于舞蹈动作分析。',
  },
} satisfies Record<AdvancedChapter, { no: string; title: string; hw: string; summary: string; upgrade: string; intro: string }>
