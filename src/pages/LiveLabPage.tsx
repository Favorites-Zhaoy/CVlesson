import { useEffect, useRef, useState } from 'react'
import { Eraser, Play, RefreshCw, Upload } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { BlueprintCard } from '../components/blueprint/BlueprintCard'
import { AdvancedLabPanel } from '../components/chapters/AdvancedChapterView'
import { labButton } from '../components/chapters/AdvancedImageLabs'
import { HorizontalBarList, MetricTile } from '../components/experiments/VisualWidgets'
import { ADVANCED_CHAPTERS, ADVANCED_IDS, isAdvancedChapter } from '../data/advancedChapters'
import { expImgUrl, postJson, type BackendHealth } from '../lib/api'

type LabTab = 'mnist' | 'ch2' | 'cifar' | 'seg'

async function urlToDataUrl(url: string): Promise<string> {
  const res = await fetch(url)
  const blob = await res.blob()
  return await new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = reject
    reader.readAsDataURL(blob)
  })
}

type BackendProps = { backend: BackendHealth; onRecheckBackend: () => void }

export function LiveLabPage(props: BackendProps) {
  const [query] = useSearchParams()
  const chapter = query.get('chapter') ?? ''
  return <div className="space-y-5">
    <nav aria-label="实验台选择" className="flex flex-wrap gap-2">
      <Link className={labButton} to="/live" aria-current={!isAdvancedChapter(chapter) ? 'page' : undefined}>图像处理、分类与分割</Link>
      {ADVANCED_IDS.map(id => <Link key={id} className={labButton} aria-current={id === chapter ? 'page' : undefined} to={`/live?chapter=${id}`}>{ADVANCED_CHAPTERS[id].lab}</Link>)}
    </nav>
    {isAdvancedChapter(chapter) ? <AdvancedLabPanel chapter={chapter} key={chapter} {...props} /> : <LegacyLiveLab {...props} />}
  </div>
}

function LegacyLiveLab({
  backend,
  onRecheckBackend,
}: BackendProps) {
  const [tab, setTab] = useState<LabTab>('mnist')
  const isOnline = backend.status === 'online'

  // --- MNIST Canvas ---
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const drawingRef = useRef(false)
  const [autoCenter, setAutoCenter] = useState(true)
  const [mnistOut, setMnistOut] = useState<any>(null)
  const [busy, setBusy] = useState(false)
  const [errMsg, setErrMsg] = useState<string | null>(null)

  // --- Image Upload shared for Ch2 / Cifar / Seg ---
  const [inputImg, setInputImg] = useState<string | null>(null)
  const [ch2Op, setCh2Op] = useState('gamma')
  const [ch2Param, setCh2Param] = useState(1.6)
  const [ch2Out, setCh2Out] = useState<any>(null)

  const [cifarOut, setCifarOut] = useState<any>(null)

  const [segMethod, setSegMethod] = useState('deeplabv3')
  const [segParam, setSegParam] = useState(5)
  const [segOut, setSegOut] = useState<any>(null)

  useEffect(() => {
    clearCanvas()
    // Preload a clean default image from Ch.2 real assets
    urlToDataUrl(expImgUrl('ch2', '2a_lena_orig.png'))
      .then(setInputImg)
      .catch(() => {})
  }, [])

  function clearCanvas() {
    const cv = canvasRef.current
    if (!cv) return
    const ctx = cv.getContext('2d')!
    ctx.fillStyle = '#000000'
    ctx.fillRect(0, 0, cv.width, cv.height)
    setMnistOut(null)
  }

  function getPos(e: React.PointerEvent<HTMLCanvasElement>) {
    const cv = canvasRef.current!
    const rect = cv.getBoundingClientRect()
    return {
      x: ((e.clientX - rect.left) / rect.width) * cv.width,
      y: ((e.clientY - rect.top) / rect.height) * cv.height,
    }
  }

  function onPointerDown(e: React.PointerEvent<HTMLCanvasElement>) {
    drawingRef.current = true
    const ctx = canvasRef.current!.getContext('2d')!
    const { x, y } = getPos(e)
    ctx.strokeStyle = '#FFFFFF'
    ctx.lineWidth = 18
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    ctx.beginPath()
    ctx.moveTo(x, y)
  }

  function onPointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    if (!drawingRef.current) return
    const ctx = canvasRef.current!.getContext('2d')!
    const { x, y } = getPos(e)
    ctx.lineTo(x, y)
    ctx.stroke()
  }

  function onPointerUp() {
    drawingRef.current = false
  }

  function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => setInputImg(String(reader.result))
    reader.readAsDataURL(file)
  }

  async function runMnist() {
    if (!canvasRef.current) return
    setBusy(true)
    setErrMsg(null)
    try {
      const dataUrl = canvasRef.current.toDataURL('image/png')
      const res = await postJson('/api/ch3/mnist', { image: dataUrl, auto_center: autoCenter })
      setMnistOut(res)
    } catch (ex: any) {
      setErrMsg(ex?.message ?? String(ex))
    } finally {
      setBusy(false)
    }
  }

  async function runCh2() {
    if (!inputImg) return
    setBusy(true)
    setErrMsg(null)
    try {
      const res = await postJson('/api/ch2/process', { image: inputImg, op: ch2Op, param: ch2Param })
      setCh2Out(res)
    } catch (ex: any) {
      setErrMsg(ex?.message ?? String(ex))
    } finally {
      setBusy(false)
    }
  }

  async function runCifar() {
    if (!inputImg) return
    setBusy(true)
    setErrMsg(null)
    try {
      const res = await postJson('/api/ch3/classify', { image: inputImg })
      setCifarOut(res)
    } catch (ex: any) {
      setErrMsg(ex?.message ?? String(ex))
    } finally {
      setBusy(false)
    }
  }

  async function runSeg() {
    if (!inputImg) return
    setBusy(true)
    setErrMsg(null)
    try {
      const res = await postJson('/api/ch4/segment', { image: inputImg, method: segMethod, param: segParam })
      setSegOut(res)
    } catch (ex: any) {
      setErrMsg(ex?.message ?? String(ex))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-6">
      {/* 顶部后端状态条 */}
      <div className="bp-card p-5 bg-[#FFFFFF] flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 font-mono-tech text-xs">
            <span className={`w-2.5 h-2.5 rounded-full ${isOnline ? 'bg-[#10B981]' : 'bg-[#F43F5E]'}`} />
            <span className="font-bold text-[#161615]">
              {isOnline ? `本地 FastAPI 后端在线 (${backend.device})` : '本地 Python 后端未连接（离线兜底模式）'}
            </span>
          </div>
          <p className="text-xs text-[#52514E] mt-1">
            {isOnline
              ? `已就绪模块：${(backend.models ?? []).join(' · ')}`
              : '如需现场上传图片或手写数字实时推理，请在 CV/backend 目录执行：uvicorn app:app --host 127.0.0.1 --port 8000'}
          </p>
        </div>
        <button
          type="button"
          onClick={onRecheckBackend}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#F6F4EE] border-[1.5px] border-[#161615] font-mono-tech text-xs font-semibold hover:bg-[#ECE8DD] cursor-pointer shrink-0"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          重新检测连接
        </button>
      </div>

      {/* 实验切换 Tabs */}
      <div className="flex flex-wrap gap-2">
        {[
          { id: 'mnist' as LabTab, label: 'Ch.03 手写数字画板（LeNet-5 vs LeNet-Plus）' },
          { id: 'ch2' as LabTab, label: 'Ch.02 实时灰度/滤波/边缘处理' },
          { id: 'cifar' as LabTab, label: 'Ch.03 图像分类 + 实时 Grad-CAM' },
          { id: 'seg' as LabTab, label: 'Ch.04 实时分割（K-Means / Canny / DeepLabv3）' },
        ].map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => {
              setTab(t.id)
              setErrMsg(null)
            }}
            className={`px-3.5 py-2 text-xs font-bold border-[1.5px] cursor-pointer ${
              tab === t.id
                ? 'bg-[#161615] text-[#F6F4EE] border-[#161615] shadow-[2px_2px_0_0_#FF4D00]'
                : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/40 hover:border-[#161615]'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {errMsg && (
        <div className="p-3 border border-[#F43F5E] bg-[#F43F5E]/10 text-xs text-[#E11D48] font-mono-tech">
          推理请求错误：{errMsg}
        </div>
      )}

      {/* ---------------- 1. MNIST 手写画板 ---------------- */}
      {tab === 'mnist' && (
        <BlueprintCard figNo="LIVE. 01" tag="CH.03 · MNIST" title="在线手写数字识别（同步对比 LeNet-5 基线与 LeNet-Plus 改良模型）">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-4 space-y-3">
              <div className="font-mono-tech text-[11px] text-[#52514E]">
                在下方黑色画布中书写 0–9 单个数字（支持鼠标/触控）
              </div>
              <canvas
                ref={canvasRef}
                width={224}
                height={224}
                onPointerDown={onPointerDown}
                onPointerMove={onPointerMove}
                onPointerUp={onPointerUp}
                onPointerLeave={onPointerUp}
                className="w-56 h-56 border-[2px] border-[#161615] bg-black touch-none cursor-crosshair mx-auto block"
              />
              <label className="flex items-center gap-2 text-xs text-[#52514E]">
                <input
                  type="checkbox"
                  checked={autoCenter}
                  onChange={(e) => setAutoCenter(e.target.checked)}
                />
                启用自动裁剪居中预处理（对齐 MNIST 笔画形式）
              </label>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={!isOnline || busy}
                  onClick={runMnist}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 bg-[#FF4D00] text-white text-xs font-bold border border-[#161615] disabled:opacity-40 cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" />
                  {busy ? '推理中...' : '开始实时识别'}
                </button>
                <button
                  type="button"
                  onClick={clearCanvas}
                  className="px-3 py-2 bg-[#F6F4EE] text-[#161615] text-xs font-semibold border border-[#161615] inline-flex items-center gap-1 cursor-pointer"
                >
                  <Eraser className="w-3.5 h-3.5" /> 清空
                </button>
              </div>
            </div>

            <div className="lg:col-span-8 space-y-4">
              {mnistOut ? (
                <>
                  <div className="grid grid-cols-3 gap-3">
                    <MetricTile label="LeNet-5 预测" value={mnistOut.lenet5.pred} sub={`置信度 ${mnistOut.lenet5.probs[mnistOut.lenet5.pred]}%`} accent="cobalt" />
                    <MetricTile label="LeNet-Plus 预测" value={mnistOut.lenet_plus.pred} sub={`置信度 ${mnistOut.lenet_plus.probs[mnistOut.lenet_plus.pred]}%`} accent="signal" />
                    <MetricTile label="端到端耗时" value={`${mnistOut.time_ms} ms`} sub="双模型同步前向" />
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div className="bg-[#F6F4EE] border border-[#161615] p-3">
                      <div className="font-mono-tech text-[11px] font-bold mb-2">LeNet-5 (0–9 概率分布)</div>
                      <HorizontalBarList
                        unit="%"
                        maxVal={100}
                        items={mnistOut.lenet5.probs.map((p: number, d: number) => ({
                          label: `数字 ${d}`,
                          value: p,
                          color: d === mnistOut.lenet5.pred ? '#1D4ED8' : '#7C7A74',
                        }))}
                      />
                    </div>
                    <div className="bg-[#F6F4EE] border border-[#161615] p-3">
                      <div className="font-mono-tech text-[11px] font-bold mb-2">LeNet-Plus 改良 (0–9 概率分布)</div>
                      <HorizontalBarList
                        unit="%"
                        maxVal={100}
                        items={mnistOut.lenet_plus.probs.map((p: number, d: number) => ({
                          label: `数字 ${d}`,
                          value: p,
                          color: d === mnistOut.lenet_plus.pred ? '#FF4D00' : '#7C7A74',
                        }))}
                      />
                    </div>
                  </div>
                  <div className="bg-[#FFFFFF] border border-[#161615] p-3">
                    <div className="font-mono-tech text-[11px] font-bold mb-2">
                      28×28 模型输入与 LeNet-5 Conv1 6 通道特征图实时激活
                    </div>
                    <div className="grid grid-cols-7 gap-2">
                      <img src={mnistOut.input_28x28} alt="28x28输入" className="w-full aspect-square border border-[#161615]" />
                      {mnistOut.conv1_fmaps.map((src: string, idx: number) => (
                        <img key={idx} src={src} alt={`Conv1-${idx}`} className="w-full aspect-square border border-[#161615]/50" />
                      ))}
                    </div>
                  </div>
                </>
              ) : (
                <div className="bp-stage h-64 flex items-center justify-center text-xs font-mono-tech text-[#52514E] p-6 text-center">
                  {isOnline
                    ? '请在左侧画布书写一个数字，然后点击“开始实时识别”查看双模型概率与卷积特征图。'
                    : '本地 FastAPI 后端未启动。启动后即可现场手写测试 4090 训练的 LeNet-5 与 LeNet-Plus 权重。'}
                </div>
              )}
            </div>
          </div>
        </BlueprintCard>
      )}

      {/* ---------------- 2 / 3 / 4 通用上传推理工作区 ---------------- */}
      {tab !== 'mnist' && (
        <BlueprintCard
          figNo={tab === 'ch2' ? 'LIVE. 02' : tab === 'cifar' ? 'LIVE. 03' : 'LIVE. 04'}
          tag="REALTIME PYTHON BACKEND"
          title={
            tab === 'ch2'
              ? 'Ch.02 实时 OpenCV 图像变换、滤波与边缘检测'
              : tab === 'cifar'
                ? 'Ch.03 上传图像：CIFAR-100 ResNet18 Top-5 分类 + 实时 Grad-CAM'
                : 'Ch.04 上传图像：传统聚类/边缘与 DeepLabv3 语义分割实时推理'
          }
          headerRight={
            <label className="inline-flex items-center gap-1.5 px-3 py-1 bg-[#F6F4EE] border border-[#161615] text-xs font-semibold cursor-pointer hover:bg-[#ECE8DD]">
              <Upload className="w-3.5 h-3.5" />
              上传自定义图片
              <input type="file" accept="image/*" onChange={handleFileUpload} className="hidden" />
            </label>
          }
        >
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-5 space-y-3">
              <div className="font-mono-tech text-[11px] font-bold">输入图像（默认加载课程 Lena 图，可随时上传替换）</div>
              {inputImg && (
                <img src={inputImg} alt="输入图" className="w-full h-60 object-contain bg-[#ECE8DD] border border-[#161615]" />
              )}

              {tab === 'ch2' && (
                <div className="bg-[#F6F4EE] border border-[#161615] p-3 space-y-2.5 text-xs">
                  <div className="flex flex-wrap gap-1.5">
                    {[
                      ['gray', '加权灰度'],
                      ['gamma', 'Gamma 变换'],
                      ['gaussian', '高斯滤波'],
                      ['median', '中值滤波'],
                      ['sobel', 'Sobel 梯度'],
                      ['canny', 'Canny 边缘'],
                    ].map(([op, lbl]) => (
                      <button
                        key={op}
                        type="button"
                        onClick={() => {
                          setCh2Op(op)
                          setCh2Param(op === 'gamma' ? 1.6 : op === 'canny' ? 100 : 5)
                        }}
                        className={`px-2 py-1 border cursor-pointer ${
                          ch2Op === op ? 'bg-[#1D4ED8] text-white border-[#161615]' : 'bg-[#FFFFFF] border-[#161615]/30'
                        }`}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                  {ch2Op !== 'gray' && (
                    <label className="block">
                      <span className="font-mono-tech text-[11px]">参数值：{ch2Param}</span>
                      <input
                        type="range"
                        min={ch2Op === 'gamma' ? 0.3 : ch2Op === 'canny' ? 40 : 3}
                        max={ch2Op === 'gamma' ? 3.0 : ch2Op === 'canny' ? 220 : 15}
                        step={ch2Op === 'gamma' ? 0.1 : 2}
                        value={ch2Param}
                        onChange={(e) => setCh2Param(Number(e.target.value))}
                        className="bp-slider mt-1"
                      />
                    </label>
                  )}
                  <button
                    type="button"
                    disabled={!isOnline || busy}
                    onClick={runCh2}
                    className="w-full py-2 bg-[#161615] text-[#F6F4EE] font-bold border border-[#161615] disabled:opacity-40 cursor-pointer"
                  >
                    {busy ? '处理中...' : '执行实时处理'}
                  </button>
                </div>
              )}

              {tab === 'cifar' && (
                <button
                  type="button"
                  disabled={!isOnline || busy}
                  onClick={runCifar}
                  className="w-full py-2.5 bg-[#FF4D00] text-white text-xs font-bold border border-[#161615] disabled:opacity-40 cursor-pointer"
                >
                  {busy ? 'ResNet18 推理与 Grad-CAM 计算中...' : '运行 ResNet18 分类 + Grad-CAM 热力图'}
                </button>
              )}

              {tab === 'seg' && (
                <div className="bg-[#F6F4EE] border border-[#161615] p-3 space-y-2.5 text-xs">
                  <div className="flex flex-wrap gap-1.5">
                    {[
                      ['deeplabv3', 'DeepLabv3 (21类)'],
                      ['kmeans', 'K-Means (RGB+XY)'],
                      ['adaptive', '局部自适应阈值'],
                      ['canny', 'Canny 边缘'],
                    ].map(([m, lbl]) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => setSegMethod(m)}
                        className={`px-2 py-1 border cursor-pointer ${
                          segMethod === m ? 'bg-[#FF4D00] text-white border-[#161615]' : 'bg-[#FFFFFF] border-[#161615]/30'
                        }`}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                  {segMethod !== 'deeplabv3' && (
                    <label className="block">
                      <span className="font-mono-tech text-[11px]">参数调节：{segParam}</span>
                      <input
                        type="range"
                        min={2}
                        max={12}
                        value={segParam}
                        onChange={(e) => setSegParam(Number(e.target.value))}
                        className="bp-slider mt-1"
                      />
                    </label>
                  )}
                  <button
                    type="button"
                    disabled={!isOnline || busy}
                    onClick={runSeg}
                    className="w-full py-2 bg-[#161615] text-[#F6F4EE] font-bold border border-[#161615] disabled:opacity-40 cursor-pointer"
                  >
                    {busy ? '分割计算中...' : '执行实时分割'}
                  </button>
                </div>
              )}
            </div>

            <div className="lg:col-span-7">
              {tab === 'ch2' && ch2Out && (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-3">
                    <MetricTile label="单图处理耗时" value={`${ch2Out.time_ms} ms`} accent="positive" />
                    <MetricTile label="参数信息" value={JSON.stringify(ch2Out.info)} />
                  </div>
                  <img src={ch2Out.result_image} alt="处理结果" className="w-full h-72 object-contain bg-[#161615] border border-[#161615]" />
                </div>
              )}

              {tab === 'cifar' && cifarOut && (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-3">
                    <img src={cifarOut.gradcam_image} alt="Grad-CAM" className="w-full h-56 object-contain bg-[#161615] border border-[#161615]" />
                    <div className="bg-[#F6F4EE] border border-[#161615] p-3">
                      <div className="font-mono-tech text-xs font-bold mb-2">
                        CIFAR-100 Top-5 预测（耗时 {cifarOut.time_ms} ms）
                      </div>
                      <HorizontalBarList
                        unit="%"
                        maxVal={100}
                        items={cifarOut.top5.map((x: any, i: number) => ({
                          label: x.label,
                          value: x.prob,
                          highlight: i === 0,
                        }))}
                      />
                    </div>
                  </div>
                </div>
              )}

              {tab === 'seg' && segOut && (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-3">
                    <MetricTile label="分割推理耗时" value={`${segOut.time_ms} ms`} accent="signal" />
                    <MetricTile label="输出摘要" value={JSON.stringify(segOut.info)} />
                  </div>
                  <img src={segOut.result_image} alt="分割输出" className="w-full h-72 object-contain bg-[#161615] border border-[#161615]" />
                </div>
              )}

              {((tab === 'ch2' && !ch2Out) || (tab === 'cifar' && !cifarOut) || (tab === 'seg' && !segOut)) && (
                <div className="bp-stage h-72 flex items-center justify-center font-mono-tech text-xs text-[#52514E] p-6 text-center">
                  {isOnline ? '点击左侧按钮调用本地 FastAPI 后端实时运行推理。' : '本地后端未连接，请先启动 CV/backend/app.py。'}
                </div>
              )}
            </div>
          </div>
        </BlueprintCard>
      )}
    </div>
  )
}
