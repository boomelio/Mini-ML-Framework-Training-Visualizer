// Socket-facing half of the bridge: one trainer, every client, the twelve events
// from the contract.

import { createTrainer } from './trainer.js'

export function startBridge(io, { log = console.log } = {}) {
  const trainer = createTrainer({ emit: (event, payload) => io.emit(event, payload), log })

  io.on('connection', (socket) => {
    log(`client connected: ${socket.id}`)

    // topology, status, then the last visual state so a reconnect is seamless.
    for (const [event, payload] of trainer.snapshot()) socket.emit(event, payload)
    trainer.startOnFirstClient()

    socket.on('training:start', (payload) => trainer.start(payload || {}))
    socket.on('training:pause', () => trainer.pause())
    socket.on('training:reset', () => trainer.reset())
    socket.on('config:update', (payload) => {
      if (payload && payload.learningRate != null) trainer.setLearningRate(payload.learningRate)
    })

    socket.on('predict:request', (payload) => {
      const requestId = payload && payload.requestId != null ? String(payload.requestId) : null
      const result = trainer.predict(payload && payload.pixels)
      if (result.error) {
        socket.emit('predict:result', { requestId, error: result.error })
        return
      }
      socket.emit('predict:result', {
        requestId,
        probs: result.probs,
        predicted: result.predicted,
        latencyMs: result.latencyMs,
      })
    })

    socket.on('disconnect', (reason) => log(`client disconnected: ${reason}`))
  })

  trainer.init().catch((error) => {
    log(`bridge failed to start: ${error.message}`)
  })

  return trainer
}
