import { useEffect, useRef, useState } from 'react'
import { useTraining } from '../hooks/useTraining'

// Diverging scale: negative weights blue, zero white, positive red.
function colorFor(position) {
  if (position < 0.5) {
    const t = position / 0.5
    return [Math.round(40 + 215 * t), Math.round(80 + 175 * t), Math.round(200 + 55 * t)]
  }
  const t = (position - 0.5) / 0.5
  return [Math.round(255 - 35 * t), Math.round(255 - 190 * t), Math.round(255 - 215 * t)]
}

export default function WeightHeatmap() {
  const { weights } = useTraining()
  const [layer, setLayer] = useState('hidden1')
  const canvasRef = useRef(null)
  const payload = weights?.[layer] ?? null

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !payload) return

    const { rows, cols } = payload.preview
    canvas.width = cols
    canvas.height = rows
    const context = canvas.getContext('2d')
    const image = context.createImageData(cols, rows)
    const span = Math.max(payload.max - payload.min, 1e-6)

    for (let index = 0; index < payload.values.length; index += 1) {
      const position = (payload.values[index] - payload.min) / span
      const [red, green, blue] = colorFor(Math.min(1, Math.max(0, position)))
      image.data[index * 4] = red
      image.data[index * 4 + 1] = green
      image.data[index * 4 + 2] = blue
      image.data[index * 4 + 3] = 255
    }
    context.putImageData(image, 0, 0)
  }, [payload])

  return (
    <section className="box">
      <h2>Weights</h2>
      <p>
        {layer === 'hidden1'
          ? 'One hidden unit: its 784 input weights as a 28x28 image.'
          : 'Every output weight: 128 hidden units down, 10 digits across.'}
      </p>

      <div className="button-row">
        <button
          type="button"
          className={layer === 'hidden1' ? 'is-active' : ''}
          onClick={() => setLayer('hidden1')}
        >
          Hidden unit
        </button>
        <button
          type="button"
          className={layer === 'output' ? 'is-active' : ''}
          onClick={() => setLayer('output')}
        >
          Output layer
        </button>
      </div>

      {payload ? (
        <>
          <canvas
            ref={canvasRef}
            className={`heatmap-canvas ${layer === 'output' ? 'is-tall' : ''}`}
            aria-label={`Weight heatmap for ${layer}`}
          />
          <p className="panel-note">
            Epoch {payload.epoch}
            {layer === 'hidden1' ? ` · unit ${payload.neuron}` : ''} · range {payload.min.toFixed(3)} to{' '}
            {payload.max.toFixed(3)}
          </p>
        </>
      ) : (
        <p className="panel-note panel-empty">Waiting for weights.</p>
      )}
    </section>
  )
}
