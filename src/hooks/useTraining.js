/* eslint-disable react-refresh/only-export-components */

import { createContext, createElement, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { useSocketContext } from '../context/SocketContext'

const HISTORY_LIMIT = 200

// Everything the dashboard knows, in one place. One set of listeners feeds every
// panel; the panels read this context instead of each opening their own socket
// subscriptions.
const initialState = {
  epoch: null,
  loss: null,
  accuracy: null,
  status: 'idle',
  lossHistory: [],
  logEntries: [],
  topology: null,
  weights: { hidden1: null, output: null },
  activations: null,
  predictions: null,
  predictResult: null,
  predictPending: false,
}

const noop = () => {}
const TrainingContext = createContext({
  ...initialState,
  connected: false,
  statusMessage: '',
  predict: noop,
  startTraining: noop,
  pauseTraining: noop,
  resetTraining: noop,
  setLearningRate: noop,
})

export function TrainingProvider({ children }) {
  const { socket, connected, statusMessage } = useSocketContext()
  const [training, setTraining] = useState(initialState)
  const latestRequest = useRef(null)

  useEffect(() => {
    if (!socket) return undefined

    const handleStatus = (payload) =>
      setTraining((current) => ({
        ...current,
        status: payload?.state ?? current.status,
        logEntries: payload?.message
          ? appendEntry(current.logEntries, payload.message)
          : current.logEntries,
      }))

    const handleTrainingUpdate = (payload = {}) =>
      setTraining((current) => ({
        ...current,
        epoch: payload.epoch ?? current.epoch,
        loss: payload.loss ?? current.loss,
        accuracy: payload.accuracy ?? current.accuracy,
        status: payload.status ?? current.status,
        lossHistory:
          typeof payload.loss === 'number'
            ? upsertLossPoint(current.lossHistory, payload.epoch, payload.loss)
            : current.lossHistory,
        logEntries: payload.message
          ? appendEntry(current.logEntries, payload.message)
          : current.logEntries,
      }))

    const handleTopology = (payload) =>
      setTraining((current) => ({ ...current, topology: payload }))

    const handleWeights = (payload) =>
      setTraining((current) => ({
        ...current,
        weights: { ...current.weights, [payload.layer]: payload },
      }))

    const handleActivations = (payload) =>
      setTraining((current) => ({ ...current, activations: payload }))

    const handlePredictions = (payload) =>
      setTraining((current) => ({ ...current, predictions: payload }))

    const handlePredictResult = (payload) =>
      setTraining((current) => {
        // Drop an answer to a drawing the user has already replaced.
        if (payload?.requestId && payload.requestId !== latestRequest.current) return current
        return { ...current, predictResult: payload, predictPending: false }
      })

    socket.on('status', handleStatus)
    socket.on('training:update', handleTrainingUpdate)
    socket.on('topology', handleTopology)
    socket.on('weights', handleWeights)
    socket.on('activations', handleActivations)
    socket.on('predictions', handlePredictions)
    socket.on('predict:result', handlePredictResult)

    return () => {
      socket.off('status', handleStatus)
      socket.off('training:update', handleTrainingUpdate)
      socket.off('topology', handleTopology)
      socket.off('weights', handleWeights)
      socket.off('activations', handleActivations)
      socket.off('predictions', handlePredictions)
      socket.off('predict:result', handlePredictResult)
    }
  }, [socket])

  const predict = useCallback(
    (pixels) => {
      if (!socket || !socket.connected) return
      const requestId =
        typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : `req-${Date.now()}-${Math.random().toString(16).slice(2)}`
      latestRequest.current = requestId
      setTraining((current) => ({ ...current, predictPending: true, predictResult: null }))
      socket.emit('predict:request', { pixels, requestId })
    },
    [socket],
  )

  const startTraining = useCallback(
    ({ learningRate, epochs } = {}) => {
      if (!socket) return
      const payload = {}
      if (typeof learningRate === 'number') payload.learningRate = learningRate
      if (typeof epochs === 'number' && Number.isFinite(epochs) && epochs > 0) payload.epochs = epochs
      socket.emit('training:start', payload)
    },
    [socket],
  )

  const pauseTraining = useCallback(() => {
    if (socket) socket.emit('training:pause')
  }, [socket])

  const resetTraining = useCallback(() => {
    if (!socket) return
    socket.emit('training:reset')
    // The bridge re-initialises its weights, so drop everything it sent for the old run.
    setTraining((current) => ({
      ...current,
      epoch: null,
      loss: null,
      accuracy: null,
      status: 'ready',
      lossHistory: [],
      logEntries: [],
      weights: { hidden1: null, output: null },
      activations: null,
      predictions: null,
      predictResult: null,
      predictPending: false,
    }))
  }, [socket])

  const setLearningRate = useCallback(
    (learningRate) => {
      if (socket && Number.isFinite(learningRate)) socket.emit('config:update', { learningRate })
    },
    [socket],
  )

  const value = useMemo(
    () => ({
      ...training,
      connected,
      statusMessage,
      predict,
      startTraining,
      pauseTraining,
      resetTraining,
      setLearningRate,
    }),
    [training, connected, statusMessage, predict, startTraining, pauseTraining, resetTraining, setLearningRate],
  )

  // createElement, not JSX: this file is .js and the repo's babel preset only
  // transforms JSX inside .jsx files.
  return createElement(TrainingContext.Provider, { value }, children)
}

export function useTraining() {
  return useContext(TrainingContext)
}

// A reconnect or a reset can re-send an epoch that is already on the chart. Replace
// that epoch's point instead of appending a duplicate, and keep the list in order.
function upsertLossPoint(history, epoch, loss) {
  const nextEpoch = epoch ?? (history.length ? history[history.length - 1].epoch + 1 : 1)
  const next = history.filter((point) => point.epoch !== nextEpoch)
  next.push({ epoch: nextEpoch, loss })
  next.sort((a, b) => a.epoch - b.epoch)
  return next.slice(-HISTORY_LIMIT)
}

function appendEntry(entries, message) {
  return [...entries, { id: `${Date.now()}-${entries.length}`, message }].slice(-HISTORY_LIMIT)
}
