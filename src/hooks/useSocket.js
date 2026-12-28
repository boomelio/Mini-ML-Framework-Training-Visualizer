import { useEffect, useState } from 'react'
import { io } from 'socket.io-client'

// VITE_SOCKET_URL wins when it is set. Left unset, the client connects to its own
// origin, which in development is the Vite proxy in vite.config.js
// (/socket.io -> http://localhost:3001). Set it for a build that talks to another host.
const SOCKET_URL = import.meta.env.VITE_SOCKET_URL || undefined

// One socket for the whole app. StrictMode mounts every effect twice in development,
// so creating the connection inside the effect would open two sockets, double every
// listener and draw each epoch twice.
let sharedSocket = null

function getSocket() {
  if (sharedSocket) return sharedSocket
  sharedSocket = io(SOCKET_URL, {
    transports: ['websocket', 'polling'],
    reconnection: true,
    reconnectionDelay: 1000,
    reconnectionDelayMax: 5000,
    reconnectionAttempts: Infinity,
  })
  return sharedSocket
}

export function useSocket() {
  const [socketState, setSocketState] = useState({
    connected: false,
    socket: null,
    statusMessage: 'Connecting to the training bridge...',
  })

  useEffect(() => {
    const socket = getSocket()
    const update = (connected, statusMessage) => setSocketState({ connected, socket, statusMessage })

    const handleConnect = () => update(true, 'Connected to the training bridge.')
    const handleDisconnect = () => update(false, 'Reconnecting to the training bridge...')
    const handleError = () =>
      update(false, 'Cannot reach the training bridge. Is "npm run bridge" running?')

    socket.on('connect', handleConnect)
    socket.on('disconnect', handleDisconnect)
    socket.on('connect_error', handleError)

    if (socket.connected) handleConnect()
    else update(false, 'Connecting to the training bridge...')

    // Listeners are removed, the connection is not closed: the socket is shared and
    // outlives any one component.
    return () => {
      socket.off('connect', handleConnect)
      socket.off('disconnect', handleDisconnect)
      socket.off('connect_error', handleError)
    }
  }, [])

  return socketState
}
