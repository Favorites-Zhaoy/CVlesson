import { useMemo, useState } from 'react'
import { expImgUrl } from '../../lib/api'
import { classCounts, filterAndSuppress, iou } from '../../lib/detection'
import type { Detection, DetectionPreset, LiveDetector, LivePresetCandidates } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { HorizontalBarList, MetricTile } from '../experiments/VisualWidgets'
import { BoxOverlay, chipButton, EngineBadge, ExperimentResource } from './shared'

const ORANGE = '#FF4D00', GREEN = '#047857', BLUE = '#1D4ED8'
type Detector = LiveDetector | 'street_compare'
const DETECTORS: Array<[LiveDetector, string]> = [
  ['yolov8n', 'YOLOv8n 全图'], ['yolov8n_tiles', 'YOLOv8n + SAHI'],
  ['faster_rcnn', 'Faster R-CNN'], ['viola_jones', 'Viola–Jones 人脸'],
]
const SCENES: Record<DetectionPreset, { title: string; detector: Detector }> = {
  dense_traffic: { title: '俯拍路口 · 密集小目标', detector: 'yolov8n_tiles' },
  street_occluded: { title: '林荫街景 · 多类别遮挡', detector: 'street_compare' },
  group_faces: { title: '多人正面合照', detector: 'viola_jones' },
}

function annotations(boxes: Detection[], color: string) {
  return boxes.map(row => ({ box: row.box, color: row.new_from_tiles ? GREEN : color, thick: row.new_from_tiles,
    title: `${row.new_from_tiles ? '切片新增 ' : ''}${row.label} ${row.score.toFixed(2)}` }))
}

export function Ch5SceneComparison() {
  return <BlueprintCard figNo="改进 5.3" tag="交互验证" title="三张实景样图的置信度与 NMS 阈值对照"
    headerRight={<EngineBadge online={false} offlineText="实时阈值交互筛选" />}>
    <p className="mb-3 text-xs leading-relaxed text-[#52514E]">前两节以统一评测衡量模型表现。这里从密集小目标、街景遮挡和人脸合照三个场景出发，调整置信度与 NMS 阈值，观察候选框如何被保留或抑制。</p>
    <ExperimentResource<LivePresetCandidates> chapter="ch5" filename="live_presets_candidates.json">
      {library => <SceneControls library={library} />}
    </ExperimentResource>
  </BlueprintCard>
}

function SceneControls({ library }: { library: LivePresetCandidates }) {
  const [preset, setPreset] = useState<DetectionPreset>('dense_traffic')
  const [detector, setDetector] = useState<Detector>('yolov8n_tiles')
  const [confidence, setConfidence] = useState(.25)
  const [nmsIou, setNmsIou] = useState(.45)
  const sample = library.presets[preset]
  const comparison = detector === 'street_compare'
  const tiled = detector === 'yolov8n_tiles'
  const selected = comparison ? 'faster_rcnn' : detector
  const matched = sample.detectors[selected]
  const image = expImgUrl(sample.chapter, sample.image)
  const { boxes, full, counts } = useMemo(() => {
    const kept = filterAndSuppress(matched.boxes, confidence, nmsIou).slice(0, 300)
    const full = tiled || comparison ? filterAndSuppress(sample.detectors.yolov8n.boxes, confidence, nmsIou).slice(0, 300) : []
    const boxes = tiled ? kept.map(row => ({ ...row, new_from_tiles: !full.some(other => other.label === row.label && iou(other.box, row.box) >= .5) })) : kept
    return { boxes, full, counts: classCounts(boxes) }
  }, [matched, sample, confidence, nmsIou, comparison, tiled])

  return <div className="space-y-3">
    <div className="grid grid-cols-3 gap-2" aria-label="实景样图">
      {(Object.keys(SCENES) as DetectionPreset[]).map(id => {
        const entry = library.presets[id]
        return <button key={id} type="button" aria-pressed={id === preset} onClick={() => { setPreset(id); setDetector(SCENES[id].detector) }}
          className="min-w-0 border border-[#161615]/40 bg-white p-1 text-left hover:border-[#161615] aria-pressed:border-[#161615] aria-pressed:bg-[#ECE8DD] aria-pressed:shadow-[2px_2px_0_0_#FF4D00]">
          <img src={expImgUrl(entry.chapter, entry.image)} alt="" className="h-14 w-full border border-[#161615]/30 object-cover sm:h-20" />
          <span className="block p-1 text-xs font-bold">{SCENES[id].title}</span>
        </button>
      })}
    </div>
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
      <div className="min-w-0 space-y-2">
        {comparison ? <div className="grid gap-2 sm:grid-cols-2">
          <figure className="space-y-1">
            <figcaption className="font-mono-tech text-xs font-bold">YOLOv8n（{full.length} 框）</figcaption>
            <BoxOverlay src={image} width={sample.width} height={sample.height} boxes={annotations(full, ORANGE)} alt="林荫街景的 YOLOv8n 检测框" />
          </figure>
          <figure className="space-y-1">
            <figcaption className="font-mono-tech text-xs font-bold">Faster R-CNN（{boxes.length} 框）</figcaption>
            <BoxOverlay src={image} width={sample.width} height={sample.height} boxes={annotations(boxes, BLUE)} alt="同一林荫街景的 Faster R-CNN 检测框" />
          </figure>
        </div> : <BoxOverlay src={image} width={sample.width} height={sample.height}
          boxes={annotations(boxes, selected === 'faster_rcnn' || selected === 'viola_jones' ? BLUE : ORANGE)} alt={`${SCENES[preset].title}的检测框`} />}
        {tiled && <ul className="list-disc pl-4 text-xs text-[#52514E]"><li>全图保留 {full.length} 框，切片保留 {boxes.length} 框。绿框为切片预测中与全图同类框 IoU 均低于 0.5 的结果。</li></ul>}
      </div>
      <div className="min-w-0 space-y-2.5">
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="检测器">
          {DETECTORS.map(([id, name]) => <button type="button" key={id} className={chipButton} aria-pressed={detector === id} onClick={() => setDetector(id)}>{name}</button>)}
          <button type="button" className={chipButton} aria-pressed={comparison} onClick={() => { setPreset('street_occluded'); setDetector('street_compare') }}>林荫街景双图对照</button>
        </div>
        <div className="grid grid-cols-2 gap-3">
          <label className="text-xs font-mono-tech">置信度阈值 {confidence.toFixed(2)}
            <input type="range" className="bp-slider mt-1" min={library.conf_floor} max={.95} step={.01} value={confidence} onChange={event => setConfidence(Number(event.target.value))} /></label>
          <label className="text-xs font-mono-tech">NMS 的 IoU 阈值 {nmsIou.toFixed(2)}
            <input type="range" className="bp-slider bp-slider-cobalt mt-1" min={.1} max={.9} step={.01} value={nmsIou} onChange={event => setNmsIou(Number(event.target.value))} /></label>
        </div>
        {selected === 'viola_jones' && <p className="text-xs text-[#52514E]">Haar 级联判别分数已通过 sigmoid 映射到 0–1。</p>}
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label="保留检测框" value={boxes.length} sub={comparison ? 'Faster R-CNN' : undefined} accent="cobalt" />
          <MetricTile label="参考推理耗时" value={`${matched.elapsed_ms} ms`} sub="离线预计算结果" />
        </div>
        {counts.length > 0 && <div className="grid gap-1 border border-[#161615]/40 bg-[#F6F4EE] p-2">
          <span className="font-mono-tech text-xs font-bold">{comparison ? 'Faster R-CNN 类别计数' : '检出数最多的类别'}</span>
          <HorizontalBarList unit="" items={counts.slice(0, 4).map(([label, value]) => ({ label, value, color: BLUE }))} />
        </div>}
      </div>
    </div>
  </div>
}
