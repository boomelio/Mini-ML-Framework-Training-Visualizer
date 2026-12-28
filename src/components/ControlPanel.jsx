import { useState } from 'react'
import { useTraining } from '../hooks/useTraining'

const MIN_RATE = 1e-5
const MAX_RATE = 1e-1

const sliderToRate = (position) => 10 ** (Math.log10(MIN_RATE) + (position / 1000) * (Math.log10(MAX_RATE) - Math.log10(MIN_RATE)))
const rateToSlider = (rate) => Math.round(((Math.log10(rate) - Math.log10(MIN_RATE)) / (Math.log10(MAX_RATE) - Math.log10(MIN_RATE))) * 1000)

export default function ControlPanel() {
  const { startTraining, pauseTraining, resetTraining, setLearningRate, status, connected } = useTraining()
  const [rate, setRate] = useState(0.001)
  const [epochs, setEpochs] = useState(10)

  const training = status === 'training'
  const canStart = connected && !training

  return (
    <section className="box">
      <h2>Controls</h2>
      <p>Training controls. The bridge applies a learning rate at the next step.</p>

      <p className="button-row">
        <button type="button" onClick={() => startTraining({ learningRate: rate, epochs })} disabled={!canStart}>
          Start
        </button>
        <button type="button" onClick={pauseTraining} disabled={!connected || !training}>
          Pause
        </button>
        <button type="button" onClick={resetTraining} disabled={!connected}>
          Reset
        </button>
      </p>

      <label className="control-field">
        <span>Learning rate</span>
        <input
          type="range"
          min="0"
          max="1000"
          value={rateToSlider(rate)}
          onChange={(event) => setRate(sliderToRate(Number(event.target.value)))}
          onPointerUp={() => training && setLearningRate(rate)}
          onKeyUp={() => training && setLearningRate(rate)}
        />
        <output>{rate.toExponential(1)}</output>
      </label>

      <label className="control-field">
        <span>Epochs</span>
        <input
          type="number"
          min="1"
          max="50"
          value={epochs}
          onChange={(event) => setEpochs(Number(event.target.value) || 1)}
        />
        <output>{epochs > 0 ? `${epochs} more` : ''}</output>
      </label>
    </section>
  )
}
