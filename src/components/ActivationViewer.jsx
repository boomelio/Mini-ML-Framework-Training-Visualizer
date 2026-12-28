import { useTraining } from '../hooks/useTraining'

export default function ActivationViewer() {
  const { activations } = useTraining()
  const values = activations?.values ?? []
  const max = activations?.max ?? 0

  return (
    <section className="box">
      <h2>Activations</h2>
      <p>Hidden layer signal strength for one test image.</p>

      {values.length ? (
        <>
          <div className="activation-strip" role="img" aria-label="128 hidden unit activations">
            {values.map((value, index) => (
              <span
                key={index}
                className="activation-bar"
                style={{ height: `${max > 0 ? Math.max(2, (value / max) * 100) : 0}%` }}
                title={`unit ${index}: ${value.toFixed(3)}`}
              />
            ))}
          </div>
          <p className="panel-note">
            Epoch {activations.epoch} · {values.filter((value) => value > 0).length} of {values.length}{' '}
            units firing · peak {max.toFixed(3)}
          </p>
        </>
      ) : (
        <p className="panel-note panel-empty">Waiting for activations.</p>
      )}
    </section>
  )
}
