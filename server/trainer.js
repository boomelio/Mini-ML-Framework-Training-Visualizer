// The trainer: loads MNIST, runs epochs, and hands every contract payload to `emit`.
// It owns the state the visualizer sees, including the snapshot a reconnecting
// client gets back.

import {
  createNetwork, argmax,
  INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, TOTAL_PARAMS,
} from './model.js'
import { loadMNIST } from './mnist.js'

const BATCH_SIZE = Number(process.env.BATCH_SIZE || 64)
const EPOCHS = Number(process.env.EPOCHS || 10)
const LEARNING_RATE = Number(process.env.LEARNING_RATE || 0.001)
const TRAIN_LIMIT = Number(process.env.TRAIN_LIMIT || 0) // 0 = all 60000
const AUTOSTART = process.env.AUTOSTART !== '0'
const PREVIEW_INDEX = Number(process.env.PREVIEW_INDEX || 0)
const YIELD_EVERY = 16 // batches between event-loop yields, so sockets stay responsive

const round = (value, digits = 5) => (Number.isFinite(value) ? Number(value.toFixed(digits)) : 0)
const roundAll = (values, digits = 5) => Array.from(values, (value) => round(value, digits))

const TOPOLOGY = {
  layers: [
    { name: 'input', size: INPUT_SIZE, activation: null },
    { name: 'hidden1', size: HIDDEN_SIZE, activation: 'relu' },
    { name: 'output', size: OUTPUT_SIZE, activation: 'softmax' },
  ],
  totalParams: TOTAL_PARAMS,
}

export function createTrainer({ emit, log = console.log }) {
  let data = null
  let network = createNetwork({ learningRate: LEARNING_RATE })
  let state = 'idle'
  let message = 'Starting the bridge.'
  let epoch = 0
  let loss = null
  let accuracy = null
  let learningRate = LEARNING_RATE
  let targetEpoch = EPOCHS
  let paused = false
  let running = false
  let generation = 0
  let job = null
  let batchesSinceYield = 0

  const cached = { hidden1: null, output: null, activations: null, predictions: null }

  const batchInputs = new Float32Array(BATCH_SIZE * INPUT_SIZE)
  const batchLabels = new Uint8Array(BATCH_SIZE)
  let order = null

  function send(event, payload) {
    emit(event, payload)
  }

  function setStatus(nextState, nextMessage) {
    state = nextState
    message = nextMessage
    send('status', { state, message })
    log(`[${state}] ${message}`)
  }

  // ---- data ----------------------------------------------------------------

  async function init() {
    setStatus('idle', 'Loading MNIST (about 11 MB, cached after the first run).')
    data = await loadMNIST({ log })

    const limit = TRAIN_LIMIT > 0 ? Math.min(TRAIN_LIMIT, data.train.count) : data.train.count
    data.train.limit = limit
    order = new Uint32Array(limit)
    for (let i = 0; i < limit; i += 1) order[i] = i

    const pixels = new Float32Array(INPUT_SIZE)
    for (let i = 0; i < INPUT_SIZE; i += 1) {
      pixels[i] = data.test.pixels[PREVIEW_INDEX * INPUT_SIZE + i] / 255
    }
    data.preview = { pixels, label: data.test.labels[PREVIEW_INDEX] }

    setStatus('ready', `Loaded MNIST: ${limit} training images, ${data.test.count} test images.`)
  }

  // Called when the first dashboard connects, so a run always starts on screen
  // instead of burning its first epochs while nobody is watching.
  let autoStarted = false
  function startOnFirstClient() {
    if (autoStarted || !AUTOSTART || !data) return
    autoStarted = true
    start({ learningRate, epochs: EPOCHS })
  }

  // ---- training ------------------------------------------------------------

  function start(options = {}) {
    if (!data) {
      setStatus('error', 'MNIST is still loading. Try Start again in a moment.')
      return
    }
    if (typeof options.learningRate === 'number' && Number.isFinite(options.learningRate)) {
      learningRate = clampRate(options.learningRate)
    }
    const epochs = Number(options.epochs)
    targetEpoch = Number.isFinite(epochs) && epochs > 0 ? epoch + Math.floor(epochs) : Infinity
    paused = false
    if (running) {
      setStatus('training', `Training continues. Target epoch ${targetEpoch === Infinity ? 'none' : targetEpoch}.`)
      return
    }
    runEpochs().catch((error) => {
      setStatus('error', `Training stopped: ${error.message}`)
    })
  }

  function pause() {
    if (!running) {
      setStatus(state === 'idle' ? 'idle' : 'paused', 'Nothing is training right now.')
      return
    }
    paused = true
    setStatus('paused', `Paused after batch ${job ? job.cursor : 0} of epoch ${epoch + 1}.`)
  }

  function reset() {
    generation += 1
    running = false
    paused = false
    job = null
    epoch = 0
    loss = null
    accuracy = null
    targetEpoch = EPOCHS
    network = createNetwork({ learningRate })
    cached.hidden1 = null
    cached.output = null
    cached.activations = null
    cached.predictions = null
    setStatus('ready', 'Weights re-initialised. Epoch counter back to 0.')
  }

  function setLearningRate(value) {
    learningRate = clampRate(value)
    setStatus(state, `Learning rate set to ${learningRate}.`)
  }

  function clampRate(value) {
    const rate = Number(value)
    if (!Number.isFinite(rate)) return learningRate
    return Math.min(0.1, Math.max(1e-5, rate))
  }

  async function runEpochs() {
    if (running) return
    running = true
    const myGeneration = generation
    try {
      while (myGeneration === generation) {
        if (paused) {
          running = false
          return
        }
        if (epoch >= targetEpoch) {
          running = false
          setStatus('complete', `Training complete after ${epoch} epoch${epoch === 1 ? '' : 's'}.`)
          return
        }
        if (!job) {
          job = { epoch: epoch + 1, cursor: 0, lossSum: 0, seen: 0, order: shuffledOrder() }
          const total = Math.ceil(data.train.limit / BATCH_SIZE)
          setStatus('training', `Epoch ${job.epoch}${targetEpoch === Infinity ? '' : ` of ${targetEpoch}`} running: ${data.train.limit} images in ${total} batches.`)
        }
        const finished = await runBatches(myGeneration)
        if (myGeneration !== generation) return
        if (!finished) continue

        epoch = job.epoch
        loss = job.lossSum / Math.max(job.seen, 1)
        accuracy = network.evaluate(data.test.pixels, data.test.labels, data.test.count)
        job = null
        emitEpochUpdate()
        emitEpochVisuals()
      }
    } finally {
      if (myGeneration === generation) running = false
    }
  }

  async function runBatches(myGeneration) {
    const { train } = data
    while (job.cursor < job.order.length) {
      if (paused || myGeneration !== generation) return false

      const size = Math.min(BATCH_SIZE, job.order.length - job.cursor)
      for (let s = 0; s < size; s += 1) {
        const index = job.order[job.cursor + s]
        const source = index * INPUT_SIZE
        const target = s * INPUT_SIZE
        for (let i = 0; i < INPUT_SIZE; i += 1) batchInputs[target + i] = train.pixels[source + i] / 255
        batchLabels[s] = train.labels[index]
      }

      const batchLoss = network.trainBatch(batchInputs, batchLabels, size, learningRate)
      job.lossSum += batchLoss * size
      job.seen += size
      job.cursor += size

      batchesSinceYield += 1
      if (batchesSinceYield >= YIELD_EVERY) {
        batchesSinceYield = 0
        await new Promise((resolve) => setImmediate(resolve))
      }
    }
    return true
  }

  function shuffledOrder() {
    const shuffled = Uint32Array.from(order.subarray(0, data.train.limit))
    for (let i = shuffled.length - 1; i > 0; i -= 1) {
      const j = Math.floor(Math.random() * (i + 1))
      const swap = shuffled[i]
      shuffled[i] = shuffled[j]
      shuffled[j] = swap
    }
    return shuffled
  }

  // ---- payloads ------------------------------------------------------------

  function emitEpochUpdate() {
    send('training:update', {
      epoch,
      loss: round(loss, 6),
      accuracy: round(accuracy, 6),
      status: epoch >= targetEpoch ? 'complete' : 'training',
      message: `Epoch ${epoch} loss ${round(loss, 4)} accuracy ${(accuracy * 100).toFixed(2)}%`,
    })
  }

  function emitEpochVisuals() {
    // One forward pass on the fixed preview image gives activations and predictions.
    const probs = network.predict(data.preview.pixels)
    const hidden = network.hiddenActivations()

    let neuron = 0
    for (let h = 1; h < hidden.length; h += 1) if (hidden[h] > hidden[neuron]) neuron = h

    const column = new Float32Array(INPUT_SIZE)
    for (let i = 0; i < INPUT_SIZE; i += 1) column[i] = network.w1[neuron * INPUT_SIZE + i]
    let columnMin = Infinity
    let columnMax = -Infinity
    for (let i = 0; i < INPUT_SIZE; i += 1) {
      if (column[i] < columnMin) columnMin = column[i]
      if (column[i] > columnMax) columnMax = column[i]
    }
    cached.hidden1 = {
      epoch,
      layer: 'hidden1',
      shape: [INPUT_SIZE, HIDDEN_SIZE],
      neuron,
      preview: { rows: 28, cols: 28 },
      values: roundAll(column, 4),
      min: round(columnMin, 4),
      max: round(columnMax, 4),
    }
    send('weights', cached.hidden1)

    const outputWeights = network.w2
    let outputMin = Infinity
    let outputMax = -Infinity
    for (let i = 0; i < outputWeights.length; i += 1) {
      if (outputWeights[i] < outputMin) outputMin = outputWeights[i]
      if (outputWeights[i] > outputMax) outputMax = outputWeights[i]
    }
    cached.output = {
      epoch,
      layer: 'output',
      shape: [HIDDEN_SIZE, OUTPUT_SIZE],
      neuron: 0,
      preview: { rows: HIDDEN_SIZE, cols: OUTPUT_SIZE },
      values: roundAll(outputWeights, 4),
      min: round(outputMin, 4),
      max: round(outputMax, 4),
    }
    send('weights', cached.output)

    let hiddenMax = 0
    for (let h = 0; h < hidden.length; h += 1) if (hidden[h] > hiddenMax) hiddenMax = hidden[h]
    cached.activations = {
      epoch,
      layer: 'hidden1',
      shape: [HIDDEN_SIZE],
      values: roundAll(hidden, 4),
      min: 0,
      max: round(hiddenMax, 4),
    }
    send('activations', cached.activations)

    cached.predictions = {
      epoch,
      probs: roundAll(probs, 8),
      predicted: argmax(probs),
      actual: data.preview.label,
    }
    send('predictions', cached.predictions)
  }

  function predict(pixels) {
    if (!data) return { error: 'MNIST is still loading.' }
    if (epoch === 0) return { error: 'Model not trained yet. Press Start first.' }
    if (!pixels || pixels.length !== INPUT_SIZE) return { error: `Expected ${INPUT_SIZE} pixels, got ${pixels ? pixels.length : 0}.` }

    const input = new Float32Array(INPUT_SIZE)
    for (let i = 0; i < INPUT_SIZE; i += 1) {
      const value = Number(pixels[i])
      input[i] = Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0
    }
    const started = process.hrtime.bigint()
    const probs = network.predict(input)
    const latencyMs = Number(process.hrtime.bigint() - started) / 1e6
    return { probs: roundAll(probs, 8), predicted: argmax(probs), latencyMs: round(latencyMs, 2) }
  }

  // What a client gets the moment it connects: topology, status, then the last
  // visual state, so a reconnect does not blank the panels.
  function snapshot() {
    const messages = [['topology', TOPOLOGY], ['status', { state, message }]]
    if (cached.hidden1) messages.push(['weights', cached.hidden1])
    if (cached.output) messages.push(['weights', cached.output])
    if (cached.activations) messages.push(['activations', cached.activations])
    if (cached.predictions) messages.push(['predictions', cached.predictions])
    return messages
  }

  return {
    init, start, startOnFirstClient, pause, reset, setLearningRate, predict, snapshot,
    getState: () => ({ state, epoch, loss, accuracy, learningRate, running, paused }),
  }
}
