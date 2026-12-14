/** 浏览器端经典图像处理：Ch.2 与 Ch.4 实时实验台的离线引擎（Canvas ImageData，零后端）。 */

export async function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image()
    image.onload = () => resolve(image)
    image.onerror = () => reject(new Error('无法读取图像'))
    image.src = src
  })
}

/** 把图像缩放到长边不超过 maxSide 后读出 RGBA 像素。 */
export function imageToData(image: HTMLImageElement, maxSide = 480): ImageData {
  const scale = Math.min(1, maxSide / Math.max(image.naturalWidth, image.naturalHeight))
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.round(image.naturalWidth * scale))
  canvas.height = Math.max(1, Math.round(image.naturalHeight * scale))
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) throw new Error('浏览器不支持 Canvas 2D')
  context.drawImage(image, 0, 0, canvas.width, canvas.height)
  return context.getImageData(0, 0, canvas.width, canvas.height)
}

export function dataToUrl(data: ImageData): string {
  const canvas = document.createElement('canvas')
  canvas.width = data.width
  canvas.height = data.height
  canvas.getContext('2d')!.putImageData(data, 0, 0)
  return canvas.toDataURL('image/png')
}

/** 加权灰度 Gray = 0.299R + 0.587G + 0.114B（与课件 0.30/0.59/0.11 取整版本一致）。 */
export function toGray({ data, width, height }: ImageData): Float32Array {
  const gray = new Float32Array(width * height)
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) gray[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]
  return gray
}

export function grayToData(values: ArrayLike<number>, width: number, height: number): ImageData {
  const out = new ImageData(width, height)
  for (let i = 0, p = 0; i < width * height; i++, p += 4) {
    const v = Math.max(0, Math.min(255, values[i]))
    out.data[p] = out.data[p + 1] = out.data[p + 2] = v
    out.data[p + 3] = 255
  }
  return out
}

export function gammaRgb(source: ImageData, gamma: number): ImageData {
  const lut = new Uint8ClampedArray(256)
  for (let v = 0; v < 256; v++) lut[v] = Math.round(255 * Math.pow(v / 255, gamma))
  const out = new ImageData(source.width, source.height)
  for (let p = 0; p < source.data.length; p += 4) {
    out.data[p] = lut[source.data[p]]
    out.data[p + 1] = lut[source.data[p + 1]]
    out.data[p + 2] = lut[source.data[p + 2]]
    out.data[p + 3] = 255
  }
  return out
}

function gaussianKernel(size: number, sigma?: number) {
  // OpenCV 的默认 σ：0.3·((k−1)·0.5 − 1) + 0.8
  const s = sigma ?? 0.3 * ((size - 1) * 0.5 - 1) + 0.8
  const half = Math.floor(size / 2)
  const kernel = new Float32Array(size)
  let sum = 0
  for (let i = 0; i < size; i++) sum += kernel[i] = Math.exp(-((i - half) ** 2) / (2 * s * s))
  return kernel.map(v => v / sum)
}

/** 可分离高斯滤波（边界复制）。 */
export function gaussianBlur(values: Float32Array, width: number, height: number, size: number, sigma?: number): Float32Array {
  const kernel = gaussianKernel(size, sigma)
  const half = Math.floor(size / 2)
  const temp = new Float32Array(values.length)
  const out = new Float32Array(values.length)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let acc = 0
      for (let k = -half; k <= half; k++) acc += kernel[k + half] * values[y * width + Math.min(width - 1, Math.max(0, x + k))]
      temp[y * width + x] = acc
    }
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let acc = 0
      for (let k = -half; k <= half; k++) acc += kernel[k + half] * temp[Math.min(height - 1, Math.max(0, y + k)) * width + x]
      out[y * width + x] = acc
    }
  }
  return out
}

function channels(source: ImageData) {
  const n = source.width * source.height
  const result = [new Float32Array(n), new Float32Array(n), new Float32Array(n)]
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    result[0][i] = source.data[p]
    result[1][i] = source.data[p + 1]
    result[2][i] = source.data[p + 2]
  }
  return result
}

function merge(planes: ArrayLike<number>[], width: number, height: number): ImageData {
  const out = new ImageData(width, height)
  for (let i = 0, p = 0; i < width * height; i++, p += 4) {
    out.data[p] = planes[0][i]
    out.data[p + 1] = planes[1][i]
    out.data[p + 2] = planes[2][i]
    out.data[p + 3] = 255
  }
  return out
}

export function gaussianRgb(source: ImageData, size: number): ImageData {
  return merge(channels(source).map(plane => gaussianBlur(plane, source.width, source.height, size)), source.width, source.height)
}

/** 中值滤波：每个通道在 k×k 窗口内取中位数，适合抑制椒盐噪声。 */
export function medianRgb(source: ImageData, size: number): ImageData {
  const { width, height } = source
  const half = Math.floor(size / 2)
  const window = new Float32Array(size * size)
  const planes = channels(source).map(plane => {
    const out = new Float32Array(plane.length)
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        let n = 0
        for (let dy = -half; dy <= half; dy++) {
          const row = Math.min(height - 1, Math.max(0, y + dy)) * width
          for (let dx = -half; dx <= half; dx++) window[n++] = plane[row + Math.min(width - 1, Math.max(0, x + dx))]
        }
        // 插入排序：窗口最多 49 个元素
        for (let i = 1; i < n; i++) {
          const v = window[i]
          let j = i - 1
          while (j >= 0 && window[j] > v) { window[j + 1] = window[j]; j-- }
          window[j + 1] = v
        }
        out[y * width + x] = window[n >> 1]
      }
    }
    return out
  })
  return merge(planes, width, height)
}

export function sobel(gray: Float32Array, width: number, height: number) {
  const gx = new Float32Array(gray.length)
  const gy = new Float32Array(gray.length)
  const magnitude = new Float32Array(gray.length)
  const at = (x: number, y: number) => gray[Math.min(height - 1, Math.max(0, y)) * width + Math.min(width - 1, Math.max(0, x))]
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x
      gx[i] = at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1)
      gy[i] = at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1) - at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1)
      magnitude[i] = Math.hypot(gx[i], gy[i])
    }
  }
  return { gx, gy, magnitude }
}

/** Canny：高斯平滑 → Sobel 梯度 → 沿梯度方向非极大值抑制 → 双阈值 → 8 邻域滞后连接。 */
export function canny(gray: Float32Array, width: number, height: number, low: number, high: number, sigma = 1.0): Uint8Array {
  const size = Math.max(3, 2 * Math.ceil(2 * sigma) + 1)
  const { gx, gy, magnitude } = sobel(gaussianBlur(gray, width, height, size, sigma), width, height)
  const thin = new Float32Array(gray.length)
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x
      const angle = ((Math.atan2(gy[i], gx[i]) * 180) / Math.PI + 180) % 180
      let a: number, b: number
      if (angle < 22.5 || angle >= 157.5) { a = magnitude[i - 1]; b = magnitude[i + 1] }
      else if (angle < 67.5) { a = magnitude[i - width + 1]; b = magnitude[i + width - 1] }
      else if (angle < 112.5) { a = magnitude[i - width]; b = magnitude[i + width] }
      else { a = magnitude[i - width - 1]; b = magnitude[i + width + 1] }
      if (magnitude[i] >= a && magnitude[i] >= b) thin[i] = magnitude[i]
    }
  }
  const edges = new Uint8Array(gray.length)
  const stack: number[] = []
  for (let i = 0; i < thin.length; i++) if (thin[i] >= high) { edges[i] = 255; stack.push(i) }
  while (stack.length) {
    const i = stack.pop()!
    const x = i % width, y = (i - x) / width
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) continue
        const j = ny * width + nx
        if (!edges[j] && thin[j] >= low) { edges[j] = 255; stack.push(j) }
      }
    }
  }
  return edges
}

/** Otsu：在 256 级直方图上最大化类间方差 σ_B²(t)。 */
export function otsu(gray: Float32Array) {
  const hist = new Float64Array(256)
  for (const v of gray) hist[Math.max(0, Math.min(255, Math.round(v)))]++
  const total = gray.length
  let sumAll = 0
  for (let t = 0; t < 256; t++) sumAll += t * hist[t]
  let weightB = 0, sumB = 0, best = 0, threshold = 0
  for (let t = 0; t < 256; t++) {
    weightB += hist[t]
    if (!weightB) continue
    const weightF = total - weightB
    if (!weightF) break
    sumB += t * hist[t]
    const between = weightB * weightF * (sumB / weightB - (sumAll - sumB) / weightF) ** 2
    if (between > best) { best = between; threshold = t }
  }
  const mask = new Uint8Array(total)
  let foreground = 0
  for (let i = 0; i < total; i++) if (gray[i] > threshold) { mask[i] = 255; foreground++ }
  return { threshold, mask, foregroundRatio: foreground / total, histogram: Array.from(hist) }
}

/** 局部自适应阈值：T(x, y) = 邻域均值 − C（积分图求均值，O(1) 每像素）。 */
export function adaptiveThreshold(gray: Float32Array, width: number, height: number, block: number, offset: number): Uint8Array {
  const integral = new Float64Array((width + 1) * (height + 1))
  for (let y = 0; y < height; y++) {
    let row = 0
    for (let x = 0; x < width; x++) {
      row += gray[y * width + x]
      integral[(y + 1) * (width + 1) + x + 1] = integral[y * (width + 1) + x + 1] + row
    }
  }
  const half = Math.floor(block / 2)
  const out = new Uint8Array(gray.length)
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - half), y1 = Math.min(height - 1, y + half)
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - half), x1 = Math.min(width - 1, x + half)
      const area = (x1 - x0 + 1) * (y1 - y0 + 1)
      const sum = integral[(y1 + 1) * (width + 1) + x1 + 1] - integral[y0 * (width + 1) + x1 + 1]
        - integral[(y1 + 1) * (width + 1) + x0] + integral[y0 * (width + 1) + x0]
      out[y * width + x] = gray[y * width + x] > sum / area - offset ? 255 : 0
    }
  }
  return out
}

function seeded(seed: number) {
  let state = seed >>> 0
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0
    return state / 4294967296
  }
}

/** K-Means（RGB + 加权 XY，k-means++ 初始化）：在 1/4 抽样像素上迭代求中心，再给全部像素赋簇。 */
export function kmeansRgbXY(source: ImageData, k: number, spatialWeight: number, iterations = 12, seed = 42) {
  const { width, height, data } = source
  const n = width * height
  const features = new Float32Array(n * 5)
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    features[i * 5] = data[p]
    features[i * 5 + 1] = data[p + 1]
    features[i * 5 + 2] = data[p + 2]
    features[i * 5 + 3] = ((i % width) / width) * spatialWeight
    features[i * 5 + 4] = (Math.floor(i / width) / height) * spatialWeight
  }
  const random = seeded(seed)
  const sample: number[] = []
  for (let i = 0; i < n; i += 4) sample.push(i)
  const distance = (i: number, centers: Float32Array, c: number) => {
    let d = 0
    for (let f = 0; f < 5; f++) d += (features[i * 5 + f] - centers[c * 5 + f]) ** 2
    return d
  }
  const centers = new Float32Array(k * 5)
  const first = sample[Math.floor(random() * sample.length)]
  centers.set(features.subarray(first * 5, first * 5 + 5), 0)
  const nearest = new Float32Array(sample.length).fill(Infinity)
  for (let c = 1; c < k; c++) {
    let total = 0
    sample.forEach((i, s) => { nearest[s] = Math.min(nearest[s], distance(i, centers, c - 1)); total += nearest[s] })
    let target = random() * total
    let pick = sample[sample.length - 1]
    for (let s = 0; s < sample.length; s++) { target -= nearest[s]; if (target <= 0) { pick = sample[s]; break } }
    centers.set(features.subarray(pick * 5, pick * 5 + 5), c * 5)
  }
  const assign = (i: number) => {
    let best = 0, bestD = Infinity
    for (let c = 0; c < k; c++) { const d = distance(i, centers, c); if (d < bestD) { bestD = d; best = c } }
    return best
  }
  let rounds = 0
  for (; rounds < iterations; rounds++) {
    const sums = new Float64Array(k * 5)
    const counts = new Float64Array(k)
    for (const i of sample) {
      const c = assign(i)
      counts[c]++
      for (let f = 0; f < 5; f++) sums[c * 5 + f] += features[i * 5 + f]
    }
    let shift = 0
    for (let c = 0; c < k; c++) {
      if (!counts[c]) continue
      for (let f = 0; f < 5; f++) {
        const next = sums[c * 5 + f] / counts[c]
        shift = Math.max(shift, Math.abs(next - centers[c * 5 + f]))
        centers[c * 5 + f] = next
      }
    }
    if (shift < 0.5) { rounds++; break }
  }
  const labels = new Uint8Array(n)
  const out = new ImageData(width, height)
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const c = labels[i] = assign(i)
    out.data[p] = centers[c * 5]
    out.data[p + 1] = centers[c * 5 + 1]
    out.data[p + 2] = centers[c * 5 + 2]
    out.data[p + 3] = 255
  }
  return { out, labels, iterations: rounds }
}

/** 4 连通区域计数，用于量化 K-Means 的空间碎片程度。 */
export function countRegions(labels: Uint8Array, width: number, minimum = 20) {
  const seen = new Uint8Array(labels.length)
  const stack: number[] = []
  let regions = 0
  for (let start = 0; start < labels.length; start++) {
    if (seen[start]) continue
    let size = 0
    seen[start] = 1
    stack.push(start)
    while (stack.length) {
      const i = stack.pop()!
      size++
      const x = i % width
      for (const j of [x > 0 ? i - 1 : -1, x < width - 1 ? i + 1 : -1, i - width, i + width]) {
        if (j >= 0 && j < labels.length && !seen[j] && labels[j] === labels[i]) { seen[j] = 1; stack.push(j) }
      }
    }
    if (size >= minimum) regions++
  }
  return regions
}

/** 二值图叠加到原图：前景保留原色，背景压暗。 */
export function overlayMask(source: ImageData, mask: Uint8Array, tint: [number, number, number] = [255, 77, 0]): ImageData {
  const out = new ImageData(source.width, source.height)
  for (let i = 0, p = 0; i < mask.length; i++, p += 4) {
    const on = mask[i] > 0
    for (let c = 0; c < 3; c++) out.data[p + c] = on ? 0.55 * source.data[p + c] + 0.45 * tint[c] : 0.35 * source.data[p + c]
    out.data[p + 3] = 255
  }
  return out
}
