import { useCanvas } from '../hooks/useCanvas'
import { useTraining } from '../hooks/useTraining'

const PREDICTABLE = ['ready', 'training', 'paused', 'complete']

export default function DigitCanvas() {
  const { canvasRef, clearCanvas, serialize28x28, startStroke, moveStroke, endStroke } = useCanvas()
  const { predict, predictPending, predictResult, connected, status } = useTraining()

  const canPredict = connected && !predictPending && PREDICTABLE.includes(status)
  const probs = predictResult?.probs
  const confidence = probs ? Math.max(...probs) : null

  return (
    <section className="box">
      <h2>Digit Canvas</h2>
      <p>Draw a digit with a finger or the mouse, then press Predict.</p>
      <canvas
        ref={canvasRef}
        className="digit-canvas"
        width={280}
        height={280}
        aria-label="Digit drawing canvas"
        onPointerDown={startStroke}
        onPointerMove={moveStroke}
        onPointerUp={endStroke}
        onPointerCancel={endStroke}
        onPointerLeave={endStroke}
      />
      <p className="button-row">
        <button type="button" onClick={clearCanvas}>
          Clear
        </button>
        <button type="button" onClick={() => predict(serialize28x28())} disabled={!canPredict}>
          {predictPending ? 'Predicting...' : 'Predict'}
        </button>
      </p>
      <p className="panel-note">
        {predictResult?.error
          ? `Bridge: ${predictResult.error}`
          : probs
            ? `Predicted ${predictResult.predicted} with ${(confidence * 100).toFixed(1)}% confidence.`
            : connected
              ? 'Nothing predicted yet.'
              : 'Waiting for the training bridge.'}
      </p>
    </section>
  )
}
