import { useId, useState } from 'react'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { DataTable, PrincipleNote } from './ChapterKit'
import { knowledgeCh1to4 } from '../../data/knowledgeCh1to4'
import { knowledgeCh5to8 } from '../../data/knowledgeCh5to8'
import type { KnowledgeChapterId, KnowledgeTopic } from '../../types/knowledge'

const knowledge = { ...knowledgeCh1to4, ...knowledgeCh5to8 }
const topicButton = 'cursor-pointer border px-2.5 py-1.5 text-xs font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8]'

function TopicContent({ topic }: { topic: KnowledgeTopic }) {
  return (
    <article className="min-w-0 space-y-3 border-t border-[#161615]/25 pt-3">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h4 className="font-serif-title text-base font-bold text-[#161615]">{topic.title}</h4>
        <span className="font-mono-tech text-[11px] text-[#52514E]">{topic.reference}</span>
      </div>
      <PrincipleNote title="核心原理">{topic.overview}</PrincipleNote>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
        {topic.concepts.map(concept => (
          <div key={concept.title} className="min-w-0 border border-[#161615]/30 bg-white px-3 py-2.5">
            <h5 className="text-sm font-bold text-[#1D4ED8]">{concept.title}</h5>
            <p className="mt-1 text-xs font-semibold leading-relaxed text-[#161615]">{concept.definition}</p>
            <ul className="mt-1 list-disc space-y-0.5 pl-4 text-xs leading-relaxed text-[#52514E] marker:text-[#1D4ED8]">
              {concept.details.map(detail => <li key={detail}>{detail}</li>)}
            </ul>
          </div>
        ))}
      </div>

      {topic.formulas && (
        <div className="grid gap-2 lg:grid-cols-2 [&>div]:my-0 [&>div]:min-w-0 [&>div]:p-3">
          {topic.formulas.map(formula => <ColorMath key={formula.latex} {...formula} />)}
        </div>
      )}

      {topic.steps && (
        <div className="space-y-2">
          <h5 className="text-xs font-bold text-[#161615]">算法流程</h5>
          <ol className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,10rem),1fr))] gap-2">
            {topic.steps.map((step, index) => (
              <li key={step.title} className="border border-[#161615]/30 bg-white px-2.5 py-2 text-xs leading-relaxed">
                <span aria-hidden="true" className="mr-1.5 font-mono-tech text-[11px] font-bold text-[#1D4ED8]">
                  {String(index + 1).padStart(2, '0')}{index < topic.steps!.length - 1 && ' →'}
                </span>
                <strong className="text-[#161615]">{step.title}</strong>
                <p className="text-[#52514E]">{step.detail}</p>
              </li>
            ))}
          </ol>
        </div>
      )}

      {topic.tables?.map(table => (
        <div key={table.label} className="space-y-1.5">
          <h5 className="text-xs font-bold text-[#161615]">{table.label}</h5>
          <DataTable {...table} wrapCells />
        </div>
      ))}

      <div className="border-l-3 border-[#059669] bg-[#059669]/5 px-3 py-2 text-xs leading-relaxed">
        <h5 className="font-bold text-[#161615]">工程实践与易错要点</h5>
        <ul className="mt-1 list-disc space-y-1 pl-4 text-[#52514E] marker:text-[#059669]">
          {topic.practice.map(item => <li key={item}>{item}</li>)}
        </ul>
      </div>
      {topic.reading && (
        <ul aria-label="延伸阅读" className="flex flex-wrap gap-x-3 gap-y-1 text-xs">
          {topic.reading.map(source => (
            <li key={source.url}><a className="text-[#1D4ED8] underline underline-offset-2" href={source.url}>{source.label}</a></li>
          ))}
        </ul>
      )}
    </article>
  )
}

export function ChapterKnowledgeDeck({ chapter }: { chapter: KnowledgeChapterId }) {
  const { title, topics, questions } = knowledge[chapter]
  const [selectedIndex, setSelectedIndex] = useState(0)
  const [expanded, setExpanded] = useState(false)
  const topicsId = useId()
  const conceptCount = topics.reduce((count, topic) => count + topic.concepts.length, 0)
  const visibleTopics = expanded ? topics : [topics[selectedIndex]]

  return (
    <BlueprintCard
      figNo={`KNOWLEDGE · CH.${chapter.slice(2).padStart(2, '0')}`}
      title={title}
      className="min-w-0 bg-[#F6F4EE] [&>header>div:first-child]:flex-wrap [&>header_h3]:whitespace-normal [&>div:last-child]:p-3 sm:[&>div:last-child]:p-4"
      headerRight={
        <span className="border border-[#1D4ED8] bg-[#1D4ED8]/8 px-2 py-1 font-mono-tech text-[11px] font-bold text-[#1D4ED8]">
          {topics.length} 专题 · {conceptCount} 核心知识点 · {questions.length} 思考题
        </span>
      }
    >
      <div className="space-y-4">
        <nav aria-label={`${title}专题`} className="flex flex-wrap items-center gap-2">
          {topics.map((topic, index) => {
            const selected = !expanded && selectedIndex === index
            return (
              <button key={topic.id} type="button" aria-pressed={selected} aria-controls={topicsId}
                className={`${topicButton} ${selected ? 'border-[#161615] bg-[#161615] text-[#F6F4EE] shadow-[2px_2px_0_0_#FF4D00]' : 'border-[#161615]/40 bg-white text-[#161615] hover:border-[#161615]'}`}
                onClick={() => { setSelectedIndex(index); setExpanded(false) }}>
                {topic.tab}
              </button>
            )
          })}
          <button type="button" aria-expanded={expanded} aria-controls={topicsId}
            className={`${topicButton} border-[#1D4ED8] text-[#1D4ED8] hover:bg-[#1D4ED8]/10 sm:ml-auto`}
            onClick={() => setExpanded(value => !value)}>
            {expanded ? '返回单专题' : '展开全部专题'}
          </button>
        </nav>

        <div id={topicsId} className="space-y-5">
          {visibleTopics.map(topic => <TopicContent key={topic.id} topic={topic} />)}
        </div>

        <section className="space-y-2 border-t border-[#161615]/25 pt-3">
          <h4 className="font-serif-title text-sm font-bold text-[#161615]">课程思考题与考点精解</h4>
          {questions.map((question, index) => (
            <details key={question.prompt} open={index === 0} className="border border-[#161615]/40 bg-white open:border-[#1D4ED8]">
              <summary className="cursor-pointer px-3 py-2 text-xs font-bold leading-relaxed text-[#161615] marker:text-[#FF4D00] focus-visible:outline-2 focus-visible:outline-[#1D4ED8]">
                {index + 1}. {question.prompt}
              </summary>
              <div className="space-y-1 border-t border-[#161615]/15 px-3 py-2 text-xs leading-relaxed text-[#52514E]">
                <p className="font-semibold text-[#161615]">{question.conclusion}</p>
                <p>{question.explanation}</p>
              </div>
            </details>
          ))}
        </section>
      </div>
    </BlueprintCard>
  )
}
