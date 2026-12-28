/* global process */

import http from 'node:http'
import { Server } from 'socket.io'
import { startBridge } from './bridge.js'

const PORT = Number(process.env.PORT || 3001)

const server = http.createServer((request, response) => {
  response.writeHead(200, { 'content-type': 'text/plain; charset=utf-8' })
  response.end(
    `MNIST training bridge is running on port ${PORT}.\n` +
    'The dashboard talks to it over socket.io at /socket.io.\n' +
    'Start the dashboard with: npm run dev\n',
  )
})

const io = new Server(server, {
  cors: { origin: '*' },
})

startBridge(io)

server.listen(PORT, () => {
  console.log('')
  console.log(`Training bridge listening on http://localhost:${PORT}`)
  console.log('Dashboard: run "npm run dev" in another terminal, then open the URL it prints.')
  console.log('')
})
