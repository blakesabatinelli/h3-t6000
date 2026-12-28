// Starts the model on this Mac whenever OpenCode wants to ask it something and it is not running. It stops by itself after five quiet minutes.
// Written by `llm code MODEL --always`. To get rid of it, delete this file. https://github.com/blakesabatinelli/trio
import { spawn } from "node:child_process"
import { closeSync, openSync, readFileSync, renameSync } from "node:fs"
import net from "node:net"

const { llm, log, port, path } = SETTINGS

const sleep = (ms) => new Promise((done) => setTimeout(done, ms))
const up = () =>
  new Promise((done) => {
    const s = net.connect({ port, host: "127.0.0.1" })
    const end = (yes) => (s.destroy(), done(yes))
    s.once("connect", () => end(true)).once("error", () => end(false)).setTimeout(3000, () => end(false))
  })

const why = () => {
  try {
    const said = readFileSync(log, "utf8").match(/^==.*==$/gm)
    if (said) return said.at(-1).replaceAll("==", "").trim()
  } catch {}
  return `The reason is at the end of ${log}`
}

async function start(model) {
  if (await up()) return
  try {
    renameSync(log, log.replace(/\.log$/, ".before.log"))
  } catch {}
  const out = openSync(log, "w")
  const env = { ...process.env, PATH: [path, process.env.PATH, "/usr/bin:/bin"].filter(Boolean).join(":") }
  const p = spawn("bash", [llm, "serve", model, "--port", String(port), "--idle", "5"], { detached: true, stdio: ["ignore", out, out], env })
  closeSync(out)
  let over = 0
  p.once("exit", () => (over = Date.now())).once("error", () => (over = Date.now())).unref()
  for (const at = Date.now(); Date.now() - at < 180000; await sleep(300)) {
    if (await up()) return
    if (over && Date.now() - over > 5000) break // somebody else may have started it at the same moment
  }
  throw new Error(`The model on this Mac did not start. ${why()}`)
}

let starting
const ready = async (model) => {
  if (model?.providerID !== "trio") return
  starting ??= start(model.id).finally(() => (starting = undefined))
  await starting
}

export default {
  id: "trio",
  // OpenCode 2
  async setup(ctx) {
    if (ctx.session?.hook) await ctx.session.hook("http.request", (e) => ready(e.model))
  },
  // OpenCode 1
  async server() {
    return { "chat.params": (e) => ready(e.model) }
  },
}
