/-
Jobs for the compute engine, queued and sent together.

A runner owns two megabytes of memory shared with the card, mapped into its channel's address space:
room for programs, for the description and table of arrays of each queued job, for the list of
commands that launches them, and for the mark the card writes when the engine is idle again. Jobs
are queued with `add` and sent with `go`, which returns when the mark has been written. Jobs sent
together run in the order they were added. A queue can also be kept and sent again and again
(`again`), which is how a model's fixed sequence of jobs is run for each token.
-/
import Uniml.Gpu.Compute

namespace Uniml.Gpu

open Kernel

structure Runner where
  channel : Channel
  engine : Engine
  /-- The shared memory, and where the channel sees it. -/
  room : UInt64
  base : UInt64
  /-- Bytes of the room's first megabyte, which holds programs, in use. -/
  programs : Nat := 0
  /-- Commands queued and not yet sent, and how many jobs they launch. -/
  queued : Array UInt32 := #[]
  jobs : Nat := 0
  mark : UInt32 := 0
  /-- The compute engine has been bound on the channel. -/
  bound : Bool := false
  /-- How many of the queued commands come before the first launch. -/
  lead : Nat := 0

namespace Runner

def roomBytes : Nat := 0x200000
def slotsAt : UInt64 := 0x100000
def slotBytes : UInt64 := 0x300
def slots : Nat := 1024
def listAt : UInt64 := 0x1c0000
def numbersAt : UInt64 := 0x1e0000
def markAt : UInt64 := 0x1e1000

/-- The most arrays one job may name. -/
def mostArrays : Nat := 16

/-- A runner on a channel, its room mapped at `base`: a stretch of the channel's address space that
nothing else uses, clear of the two the engine keeps for threads' own memory (see `computeReady`). -/
def fresh (channel : Channel) (engine : Engine) (base : UInt64 := 0x1000000000) : Job Runner := do
  let room ← share roomBytes
  Hw.store room (zeros roomBytes)
  channel.session.space.map base room roomBytes (system := true)
  discard <| channel.session.space.flush
  discard <| make channel.session.client channel.handle 0xbeef00c0 0xcbc0
  return { channel, engine, room, base }

/-- Puts a program in the room and gives its address. Every program has a place of its own for good:
the card remembers a program by where it is. -/
def load (r : Runner) (p : Program) : Job (Runner × UInt64) := do
  let bytes := p.words.foldl push32 ByteArray.empty
  let at_ := roundUp r.programs 0x1000
  if at_ + bytes.size > 0x100000 then refuse "no room left for programs"
  Hw.store (r.room + at_.toUInt64) bytes
  return ({ r with programs := at_ + bytes.size }, r.base + at_.toUInt64)

/-- Sends a list of commands and waits until the engine is idle again. -/
def send (r : Runner) (commands_ : Array UInt32) (jobs : Nat) (ms : Nat) : Job Runner := do
  let mark := r.mark + 1
  let done := r.base + markAt
  -- Last in the list: when the engine has nothing left to do, write the mark.
  let list := commands_ ++ #[commands 0 0x005c 5, done.toUInt32 &&& 0xfffffffc, (done >>> 32).toUInt32, mark, 0, 0x00100001]
  if list.size * 4 > 0x20000 then refuse "too many commands queued"
  Hw.store (r.room + listAt) (list.foldl push32 ByteArray.empty)
  let channel ← r.channel.run r.engine (r.base + listAt) list.size
  let room := r.room
  let finished ← waitFor ms do return (← Hw.load32 (room + markAt)) == mark
  discard <| heard
  if !finished then
    -- What the card's memory unit noted of a fault, if there was one: the address, whose it was,
    -- and what kind.
    let card := (← get).card
    let mut noted := ""
    for register in [0x00b83080, 0x00b83084, 0x00b83088, 0x00b8308c, 0x00b83090, 0x00b83094] do
      noted := noted ++ " " ++ hex (← card.read register).toNat 8
    refuse s!"the card did not finish {jobs} jobs in {ms} ms; its note of a fault reads{noted}"
  return { r with channel, mark }

/-- Sends what is queued, waits until the engine is idle again, and empties the queue. -/
def go (r : Runner) (ms : Nat := 20000) : Job Runner := do
  if r.queued.isEmpty then return r
  let r ← r.send r.queued r.jobs ms
  return { r with queued := #[], jobs := 0, lead := 0 }

/-- Sends the first `jobs` of what is queued and keeps all of it queued, to be sent again: for a
sequence of jobs that is run over and over, with only what is in the arrays changing. -/
def again (r : Runner) (jobs : Nat) (ms : Nat := 20000) : Job Runner := do
  if jobs == 0 || jobs > r.jobs then refuse "asked to send jobs that are not queued"
  r.send (if jobs == r.jobs then r.queued else r.queued.extract 0 (r.lead + computeLaunchWords * jobs)) jobs ms

/-- Changes how many groups of threads a queued job runs in. -/
def resize (r : Runner) (job groups : Nat) : Job Unit := do
  if job ≥ r.jobs then refuse "asked to change a job that is not queued"
  Hw.store32 (r.room + slotsAt + job.toUInt64 * slotBytes + 128) groups.toUInt32

/-- Queues one job: the program at `code`, in `groups` groups of threads, over the arrays given (each
an address in the channel's space and a length in bytes), in the order the program names them. -/
def add (r : Runner) (p : Program) (code : UInt64) (groups : Nat) (arrays : Array (UInt64 × Nat)) : Job Runner := do
  if arrays.size > mostArrays then refuse "a job with more arrays than there is room to name"
  let r ← if r.jobs == slots then r.go else pure r
  let slot := slotsAt + r.jobs.toUInt64 * slotBytes
  let mut names := zeros (16 * mostArrays)
  for i in [0:arrays.size] do
    names := set64 names (16 * i) arrays[i]!.1
    names := set32 names (16 * i + 8) arrays[i]!.2.toUInt32
  Hw.store (r.room + slot + 0x200) names
  Hw.store (r.room + slot) (describe p code groups #[(r.base + numbersAt, 0x800), (r.base + slot + 0x200, 16 * mostArrays)])
  let ready := if r.bound then #[] else computeReady
  let lead := if r.jobs == 0 then ready.size else r.lead
  return { r with queued := r.queued ++ ready ++ computeLaunch (r.base + slot), jobs := r.jobs + 1, bound := true, lead }

end Runner

end Uniml.Gpu
