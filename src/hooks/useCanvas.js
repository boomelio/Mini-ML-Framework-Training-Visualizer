import { useCallback, useEffect, useRef } from 'react'

export const CANVAS_SIZE = 28
const RESOLUTION = 280 // internal canvas pixels: 10 per MNIST pixel
const BRUSH_WIDTH = 22

// A 28x28 drawing surface. The canvas is white paper with a dark stroke, MNIST is
// white ink on black, so serialize28x28() inverts before it hands back the 784 values.
export function useCanvas() {
  const canvasRef = useRef(null)
  const drawing = useRef(false)
  const lastPoint = useRef(null)

  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const context = canvas.getContext('2d')
    context.fillStyle = '#ffffff'
    context.fillRect(0, 0, canvas.width, canvas.height)
  }, [])

  useEffect(() => {
    clearCanvas()
  }, [clearCanvas])

  const pointAt = (event) => {
    const canvas = canvasRef.current
    const rect = canvas.getBoundingClientRect()
    return {
      x: ((event.clientX - rect.left) / rect.width) * canvas.width,
      y: ((event.clientY - rect.top) / rect.height) * canvas.height,
    }
  }

  const stroke = (from, to) => {
    const canvas = canvasRef.current
    if (!canvas) return
    const context = canvas.getContext('2d')
    context.strokeStyle = '#111111'
    context.lineWidth = BRUSH_WIDTH
    context.lineCap = 'round'
    context.lineJoin = 'round'
    context.beginPath()
    context.moveTo(from.x, from.y)
    context.lineTo(to.x, to.y)
    context.stroke()
  }

  const startStroke = useCallback((event) => {
    const canvas = canvasRef.current
    if (!canvas) return
    event.preventDefault()
    try {
      canvas.setPointerCapture?.(event.pointerId)
    } catch {
      // Synthetic or already-released pointer: drawing still works without capture.
    }
    drawing.current = true
    const point = pointAt(event)
    lastPoint.current = point
    stroke({ x: point.x, y: point.y + 0.01 }, point)
  }, [])

  const moveStroke = useCallback((event) => {
    if (!drawing.current) return
    event.preventDefault()
    const point = pointAt(event)
    stroke(lastPoint.current ?? point, point)
    lastPoint.current = point
  }, [])

  const endStroke = useCallback((event) => {
    const canvas = canvasRef.current
    if (canvas && event.pointerId != null) {
      try {
        canvas.releasePointerCapture?.(event.pointerId)
      } catch {
        // Nothing captured, nothing to release.
      }
    }
    drawing.current = false
    lastPoint.current = null
  }, [])

  // 784 floats, row-major from the top left, 1 = full ink, cropped to the drawing,
  // scaled to 20x20 and centred by mass the way MNIST digits are.
  const serialize28x28 = useCallback(() => {
    const blank = new Array(CANVAS_SIZE * CANVAS_SIZE).fill(0)
    const canvas = canvasRef.current
    if (!canvas) return blank

    const { width } = canvas
    const image = canvas.getContext('2d').getImageData(0, 0, width, canvas.height).data
    const cell = width / CANVAS_SIZE

    const ink = new Float32Array(CANVAS_SIZE * CANVAS_SIZE)
    let minX = CANVAS_SIZE
    let minY = CANVAS_SIZE
    let maxX = -1
    let maxY = -1

    for (let row = 0; row < CANVAS_SIZE; row += 1) {
      for (let column = 0; column < CANVAS_SIZE; column += 1) {
        const x0 = Math.floor(column * cell)
        const x1 = Math.floor((column + 1) * cell)
        const y0 = Math.floor(row * cell)
        const y1 = Math.floor((row + 1) * cell)
        let sum = 0
        let count = 0
        for (let y = y0; y < y1; y += 1) {
          for (let x = x0; x < x1; x += 1) {
            const index = (y * width + x) * 4
            const luminance = (image[index] + image[index + 1] + image[index + 2]) / 3
            sum += 1 - luminance / 255 // invert: ink on white paper becomes 1
            count += 1
          }
        }
        const value = count ? sum / count : 0
        ink[row * CANVAS_SIZE + column] = value > 0.08 ? Math.min(1, value) : 0
        if (value > 0.08) {
          if (column < minX) minX = column
          if (column > maxX) maxX = column
          if (row < minY) minY = row
          if (row > maxY) maxY = row
        }
      }
    }

    if (maxX < minX) return blank

    const boxWidth = maxX - minX + 1
    const boxHeight = maxY - minY + 1
    const scale = 20 / Math.max(boxWidth, boxHeight)
    const outWidth = Math.max(1, Math.round(boxWidth * scale))
    const outHeight = Math.max(1, Math.round(boxHeight * scale))
    const offsetX = Math.floor((CANVAS_SIZE - outWidth) / 2)
    const offsetY = Math.floor((CANVAS_SIZE - outHeight) / 2)

    const output = new Array(CANVAS_SIZE * CANVAS_SIZE).fill(0)
    for (let y = 0; y < outHeight; y += 1) {
      for (let x = 0; x < outWidth; x += 1) {
        const sourceX = minX + Math.min(boxWidth - 1, Math.floor(x / scale))
        const sourceY = minY + Math.min(boxHeight - 1, Math.floor(y / scale))
        const value = ink[sourceY * CANVAS_SIZE + sourceX]
        if (value <= 0) continue
        const targetX = offsetX + x
        const targetY = offsetY + y
        if (targetX < 0 || targetX >= CANVAS_SIZE || targetY < 0 || targetY >= CANVAS_SIZE) continue
        output[targetY * CANVAS_SIZE + targetX] = value
      }
    }

    // Centre by mass, like MNIST itself.
    let massX = 0
    let massY = 0
    let mass = 0
    for (let index = 0; index < output.length; index += 1) {
      const value = output[index]
      if (!value) continue
      massX += (index % CANVAS_SIZE) * value
      massY += Math.floor(index / CANVAS_SIZE) * value
      mass += value
    }
    if (mass > 0) {
      const shiftX = Math.round(13.5 - massX / mass)
      const shiftY = Math.round(13.5 - massY / mass)
      if (shiftX !== 0 || shiftY !== 0) {
        const shifted = new Array(CANVAS_SIZE * CANVAS_SIZE).fill(0)
        for (let index = 0; index < output.length; index += 1) {
          const value = output[index]
          if (!value) continue
          const x = (index % CANVAS_SIZE) + shiftX
          const y = Math.floor(index / CANVAS_SIZE) + shiftY
          if (x < 0 || x >= CANVAS_SIZE || y < 0 || y >= CANVAS_SIZE) continue
          shifted[y * CANVAS_SIZE + x] = value
        }
        return shifted
      }
    }

    return output
  }, [])

  return { canvasRef, clearCanvas, serialize28x28, startStroke, moveStroke, endStroke }
}
