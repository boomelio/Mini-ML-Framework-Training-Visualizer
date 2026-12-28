// Downloads and parses the MNIST IDX files. Standard library only: fetch, zlib, fs.
// Files are cached in server/.data so a second run is offline.

import fs from 'node:fs'
import fsp from 'node:fs/promises'
import path from 'node:path'
import zlib from 'node:zlib'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
export const DATA_DIR = process.env.MNIST_DIR || path.join(HERE, '.data')

const MIRRORS = [
  'https://storage.googleapis.com/cvdf-datasets/mnist',
  'https://ossci-datasets.s3.amazonaws.com/mnist',
]

const FILES = {
  trainImages: 'train-images-idx3-ubyte.gz',
  trainLabels: 'train-labels-idx1-ubyte.gz',
  testImages: 't10k-images-idx3-ubyte.gz',
  testLabels: 't10k-labels-idx1-ubyte.gz',
}

async function download(name, log) {
  const target = path.join(DATA_DIR, name)
  if (fs.existsSync(target) && fs.statSync(target).size > 0) return target

  await fsp.mkdir(DATA_DIR, { recursive: true })
  let lastError
  for (const mirror of MIRRORS) {
    try {
      log(`Downloading ${name} from ${mirror}`)
      const response = await fetch(`${mirror}/${name}`)
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      const buffer = Buffer.from(await response.arrayBuffer())
      await fsp.writeFile(target, buffer)
      return target
    } catch (error) {
      lastError = error
    }
  }
  throw new Error(`Could not download ${name} (${lastError && lastError.message}). Put it in ${DATA_DIR} by hand.`)
}

function readImages(file) {
  const raw = zlib.gunzipSync(fs.readFileSync(file))
  const count = raw.readUInt32BE(4)
  const rows = raw.readUInt32BE(8)
  const columns = raw.readUInt32BE(12)
  const pixels = new Uint8Array(raw.buffer, raw.byteOffset + 16, count * rows * columns)
  return { count, rows, columns, pixels }
}

function readLabels(file) {
  const raw = zlib.gunzipSync(fs.readFileSync(file))
  const count = raw.readUInt32BE(4)
  const labels = new Uint8Array(raw.buffer, raw.byteOffset + 8, count)
  return { count, labels }
}

export async function loadMNIST({ log = console.log } = {}) {
  const paths = {}
  for (const [key, name] of Object.entries(FILES)) {
    paths[key] = await download(name, log)
  }

  const trainImages = readImages(paths.trainImages)
  const trainLabels = readLabels(paths.trainLabels)
  const testImages = readImages(paths.testImages)
  const testLabels = readLabels(paths.testLabels)

  if (trainImages.count !== trainLabels.count || testImages.count !== testLabels.count) {
    throw new Error('MNIST image and label counts do not match; delete server/.data and try again.')
  }

  return {
    train: { ...trainImages, labels: trainLabels.labels },
    test: { ...testImages, labels: testLabels.labels },
  }
}
