// A 784 -> 128 -> 10 network in plain JavaScript.
// Float32Array weights, ReLU hidden layer, softmax output, cross-entropy loss,
// mini-batch Adam. No dependencies, no native modules, no BLAS.

export const INPUT_SIZE = 784
export const HIDDEN_SIZE = 128
export const OUTPUT_SIZE = 10
export const TOTAL_PARAMS =
  HIDDEN_SIZE * INPUT_SIZE + HIDDEN_SIZE + OUTPUT_SIZE * HIDDEN_SIZE + OUTPUT_SIZE

// Seeded RNG so a reset reproduces the same starting weights.
function mulberry32(seed) {
  let a = seed >>> 0
  return function random() {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function gaussian(random) {
  let u = 0
  let v = 0
  while (u === 0) u = random()
  while (v === 0) v = random()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

export function createNetwork({ seed = 20261227, learningRate = 0.001 } = {}) {
  const random = mulberry32(seed)

  const w1 = new Float32Array(HIDDEN_SIZE * INPUT_SIZE)
  const b1 = new Float32Array(HIDDEN_SIZE)
  const w2 = new Float32Array(OUTPUT_SIZE * HIDDEN_SIZE)
  const b2 = new Float32Array(OUTPUT_SIZE)

  const w1Std = Math.sqrt(2 / INPUT_SIZE)
  const w2Std = Math.sqrt(1 / HIDDEN_SIZE)
  for (let i = 0; i < w1.length; i += 1) w1[i] = gaussian(random) * w1Std
  for (let i = 0; i < w2.length; i += 1) w2[i] = gaussian(random) * w2Std

  const gradW1 = new Float32Array(w1.length)
  const gradB1 = new Float32Array(HIDDEN_SIZE)
  const gradW2 = new Float32Array(w2.length)
  const gradB2 = new Float32Array(OUTPUT_SIZE)

  const adamM1 = new Float32Array(w1.length)
  const adamV1 = new Float32Array(w1.length)
  const adamMB1 = new Float32Array(HIDDEN_SIZE)
  const adamVB1 = new Float32Array(HIDDEN_SIZE)
  const adamM2 = new Float32Array(w2.length)
  const adamV2 = new Float32Array(w2.length)
  const adamMB2 = new Float32Array(OUTPUT_SIZE)
  const adamVB2 = new Float32Array(OUTPUT_SIZE)

  const hidden = new Float32Array(HIDDEN_SIZE)
  const probs = new Float32Array(OUTPUT_SIZE)
  const deltaOut = new Float32Array(OUTPUT_SIZE)
  const deltaHidden = new Float32Array(HIDDEN_SIZE)

  const adam = { beta1: 0.9, beta2: 0.999, epsilon: 1e-8, step: 0 }

  function forwardAt(inputs, offset, scale) {
    for (let h = 0; h < HIDDEN_SIZE; h += 1) {
      const rowOffset = h * INPUT_SIZE
      let sum = b1[h]
      for (let i = 0; i < INPUT_SIZE; i += 1) sum += w1[rowOffset + i] * (inputs[offset + i] * scale)
      hidden[h] = sum > 0 ? sum : 0
    }
    let max = -Infinity
    for (let k = 0; k < OUTPUT_SIZE; k += 1) {
      const rowOffset = k * HIDDEN_SIZE
      let sum = b2[k]
      for (let h = 0; h < HIDDEN_SIZE; h += 1) sum += w2[rowOffset + h] * hidden[h]
      probs[k] = sum
      if (sum > max) max = sum
    }
    let total = 0
    for (let k = 0; k < OUTPUT_SIZE; k += 1) {
      probs[k] = Math.exp(probs[k] - max)
      total += probs[k]
    }
    for (let k = 0; k < OUTPUT_SIZE; k += 1) probs[k] /= total
    return probs
  }

  // inputs: Float32Array of size*784 already scaled to 0..1
  function trainBatch(inputs, labels, size, lr) {
    gradW1.fill(0)
    gradB1.fill(0)
    gradW2.fill(0)
    gradB2.fill(0)

    let lossSum = 0
    for (let s = 0; s < size; s += 1) {
      const offset = s * INPUT_SIZE
      forwardAt(inputs, offset, 1)
      const label = labels[s]
      const correct = probs[label] > 0 ? probs[label] : 1e-12
      lossSum -= Math.log(correct)

      for (let k = 0; k < OUTPUT_SIZE; k += 1) deltaOut[k] = probs[k] - (k === label ? 1 : 0)
      for (let k = 0; k < OUTPUT_SIZE; k += 1) {
        const d = deltaOut[k]
        gradB2[k] += d
        const rowOffset = k * HIDDEN_SIZE
        for (let h = 0; h < HIDDEN_SIZE; h += 1) gradW2[rowOffset + h] += d * hidden[h]
      }
      deltaHidden.fill(0)
      for (let k = 0; k < OUTPUT_SIZE; k += 1) {
        const d = deltaOut[k]
        const rowOffset = k * HIDDEN_SIZE
        for (let h = 0; h < HIDDEN_SIZE; h += 1) deltaHidden[h] += w2[rowOffset + h] * d
      }
      for (let h = 0; h < HIDDEN_SIZE; h += 1) {
        if (hidden[h] <= 0) continue
        const d = deltaHidden[h]
        gradB1[h] += d
        const rowOffset = h * INPUT_SIZE
        for (let i = 0; i < INPUT_SIZE; i += 1) gradW1[rowOffset + i] += d * inputs[offset + i]
      }
    }

    adam.step += 1
    const scale = 1 / size
    const bias1 = 1 - Math.pow(adam.beta1, adam.step)
    const bias2 = 1 - Math.pow(adam.beta2, adam.step)
    const stepSize = lr * Math.sqrt(bias2) / bias1
    const { beta1, beta2, epsilon } = adam

    applyAdam(w1, gradW1, adamM1, adamV1, scale, stepSize, beta1, beta2, epsilon)
    applyAdam(b1, gradB1, adamMB1, adamVB1, scale, stepSize, beta1, beta2, epsilon)
    applyAdam(w2, gradW2, adamM2, adamV2, scale, stepSize, beta1, beta2, epsilon)
    applyAdam(b2, gradB2, adamMB2, adamVB2, scale, stepSize, beta1, beta2, epsilon)

    return lossSum / size
  }

  function applyAdam(weights, grads, m, v, scale, stepSize, beta1, beta2, epsilon) {
    for (let i = 0; i < weights.length; i += 1) {
      const g = grads[i] * scale
      m[i] = beta1 * m[i] + (1 - beta1) * g
      v[i] = beta2 * v[i] + (1 - beta2) * g * g
      weights[i] -= stepSize * m[i] / (Math.sqrt(v[i]) + epsilon)
    }
  }

  // Accuracy over the first `count` test images. images is a Uint8Array of raw 0..255 pixels.
  function evaluate(images, labels, count) {
    let correct = 0
    for (let n = 0; n < count; n += 1) {
      forwardAt(images, n * INPUT_SIZE, 1 / 255)
      let best = 0
      for (let k = 1; k < OUTPUT_SIZE; k += 1) if (probs[k] > probs[best]) best = k
      if (best === labels[n]) correct += 1
    }
    return correct / count
  }

  function predict(pixels) {
    forwardAt(pixels, 0, 1)
    return Float32Array.from(probs)
  }

  function hiddenActivations() {
    return Float32Array.from(hidden)
  }

  return {
    w1, b1, w2, b2,
    trainBatch, evaluate, predict, hiddenActivations,
    get step() { return adam.step },
  }
}

export function argmax(values) {
  let best = 0
  for (let i = 1; i < values.length; i += 1) if (values[i] > values[best]) best = i
  return best
}
