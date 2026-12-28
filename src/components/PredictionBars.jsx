import { useTraining } from '../hooks/useTraining'

export default function PredictionBars() {
  const { predictions, predictResult } = useTraining()

  // A drawing beats the epoch's test image, because it is the newer answer and the
  // one the user just asked for.
  const drawn = predictResult?.probs ? predictResult : null
  const source = drawn ?? predictions
  const probs = source?.probs ?? null
  const predicted = source?.predicted ?? null
  const origin = drawn ? 'your drawing' : predictions ? `test image, label ${predictions.actual}` : null

  return (
    <section className="box">
      <h2>Predictions</h2>
      <p>{origin ? `Softmax output for ${origin}.` : 'Digit confidence scores.'}</p>

      {probs ? (
        <ul className="prediction-list">
          {probs.map((probability, digit) => (
            <li key={digit} className={digit === predicted ? 'is-predicted' : ''}>
              <span className="prediction-digit">{digit}</span>
              <span className="prediction-track">
                <span className="prediction-fill" style={{ width: `${probability * 100}%` }} />
              </span>
              <span className="prediction-value">{(probability * 100).toFixed(1)}%</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="panel-note panel-empty">Waiting for predictions.</p>
      )}
    </section>
  )
}
