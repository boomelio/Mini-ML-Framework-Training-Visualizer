import { useTraining } from '../hooks/useTraining'

const DOT_LIMIT = 160 // above this a layer is drawn as a block with its count

function Layer({ layer }) {
  const dots = layer.size <= DOT_LIMIT

  return (
    <div className="layer">
      <p className="layer-name">{layer.name}</p>
      {dots ? (
        <div className="layer-dots" aria-hidden="true">
          {Array.from({ length: layer.size }, (_, index) => (
            <span key={index} className="layer-dot" />
          ))}
        </div>
      ) : (
        <div className="layer-block" aria-hidden="true">
          {layer.size.toLocaleString()}
        </div>
      )}
      <p className="layer-size">
        {layer.size.toLocaleString()}
        {layer.activation ? ` · ${layer.activation}` : ''}
      </p>
    </div>
  )
}

export default function NetworkTopology() {
  const { topology } = useTraining()

  return (
    <section className="box wide">
      <h2>Network Topology</h2>
      <p>Dense feed-forward network, read from the bridge on connect.</p>

      {topology?.layers ? (
        <>
          <div className="topology">
            {topology.layers.map((layer, index) => (
              <div className="topology-step" key={layer.name}>
                {index > 0 ? <span className="topology-arrow">→</span> : null}
                <Layer layer={layer} />
              </div>
            ))}
          </div>
          <p className="panel-note">{topology.totalParams.toLocaleString()} trainable parameters.</p>
        </>
      ) : (
        <p className="panel-note panel-empty">Waiting for topology.</p>
      )}
    </section>
  )
}
