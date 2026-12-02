/-
Asking the card's firmware for things once it is up, and reaching the card's own memory.

The firmware keeps objects in a tree: a client, under it a device, under that an address space, a
channel and so on. Each is made by one request that names its parent, a handle of our choosing and
a class number. A control is a request to an object that exists. Both travel over the queues that
`Uniml.Gpu.Queue` lays out. The layouts are those of NVIDIA's firmware release 570.144, read from
the open Linux driver.

The card's memory is reached through a one-megabyte opening in its registers that can be pointed
at any megabyte of it. That is slow, four bytes a turn, and is used for what is small: tables, a
channel's own pages. Everything in card memory is handed out from the top of what the firmware said
is usable, downwards, and never taken back.
-/
import Uniml.Gpu.Start

namespace Uniml.Gpu

open Kernel

/-- In confidential mode the processor does not reach card memory. Bytes go to it and come from
it by asking the firmware, through shared memory, hidden under a key for each direction
(`trial/cc/README.md`, 6.6). -/
structure Carrier where
  out : ByteArray
  back : ByteArray
  sent : UInt64 := 0
  received : UInt64 := 0
  /-- The firmware's own handles, which this request is made on. -/
  client : UInt32
  subdevice : UInt32
  /-- Shared memory the bytes cross in, and how much of it there is. -/
  staging : UInt64
  room : Nat

/-- What work on a started card is done against. -/
structure World where
  card : Card
  queues : Queues
  /-- Card memory from here up is in use; what is handed out next ends here. -/
  free : UInt64
  /-- Nothing is handed out below this. -/
  floor : UInt64 := 0
  /-- Which megabyte of card memory the opening in the registers shows now. -/
  shown : UInt64 := 0xffffffffffffffff
  /-- The processor reaches the opening itself, without asking the host for each four bytes. -/
  direct : Bool := false
  /-- Set in confidential mode. -/
  carrier : Option Carrier := none
  say : String → IO Unit

abbrev Job := StateT World IO

def refuse {α : Type} (words : String) : Job α := throw (IO.userError words)

def tell (words : String) : Job Unit := do (← get).say words

/-- One request to the firmware and its answer. -/
def call (function : UInt32) (body : ByteArray) (ms : Nat := 4000) : Job Message := do
  let w ← get
  let queues ← w.queues.push w.card function body
  set { w with queues }
  let (answer, queues) ← await queues function ms w.say
  set { w with queues }
  return answer

/-- Says whatever the firmware has sent unasked: its notes, and its word of anything gone wrong on
the card. -/
def heard : Job Nat := do
  let w ← get
  let mut count := 0
  let mut queues := w.queues
  for _ in [0:64] do
    let (message, after) ← queues.pull
    queues := after
    match message with
    | some m => w.say (notice m); count := count + 1
    | none => break
  set { w with queues }
  return count

/-- Makes an object. The answer is the parameters as the firmware filled them in. -/
def make (client parent object kind : UInt32) (parameters : ByteArray := ByteArray.empty) : Job ByteArray := do
  let mut b := zeros 32
  b := set32 b 0 client
  b := set32 b 4 parent
  b := set32 b 8 object
  b := set32 b 12 kind
  b := set32 b 20 parameters.size.toUInt32
  let m ← call 103 (b ++ parameters)
  let status := get32 m.body 16
  if status != 0 then refuse s!"firmware: making a {hex kind.toNat 4} as {hex object.toNat} failed with {hex status.toNat}"
  return m.body.extract 32 m.body.size

/-- A control on an object. The answer is the parameters as the firmware filled them in. -/
def control (client object command : UInt32) (parameters : ByteArray) : Job ByteArray := do
  let mut b := zeros 24
  b := set32 b 0 client
  b := set32 b 4 object
  b := set32 b 8 command
  b := set32 b 16 parameters.size.toUInt32
  let m ← call 76 (b ++ parameters)
  let status := get32 m.body 12
  if status != 0 then refuse s!"firmware: control {hex command.toNat} on {hex object.toNat} failed with {hex status.toNat}"
  return m.body.extract 24 m.body.size

/-- Frees an object and all under it. -/
def free (client object : UInt32) : Job Unit := do
  let mut b := zeros 16
  b := set32 b 0 client
  b := set32 b 8 object
  let m ← call 10 b
  let status := get32 m.body 12
  if status != 0 then refuse s!"firmware: freeing {hex object.toNat} failed with {hex status.toNat}"

/-! ## The card's memory -/

/-- The register that shows the four bytes of card memory at `address`, the opening moved if need be. -/
def opening (address : UInt64) : Job UInt32 := do
  let w ← get
  let base := address &&& ~~~(0xfffff : UInt64)
  if w.shown != base then
    w.card.write 0x0010fd40 (base >>> 16).toUInt32
    set { w with shown := base }
  return 0x00700000 + (address &&& 0xfffff).toUInt32

/-- Card memory is the card's own hardware. Where the opening has been made the processor's to
reach (`Hw.openDirect`), it is read and written by the processor itself and not by asking the host
for each four bytes, which takes microseconds a time. -/
def peek (address : UInt64) : Job UInt32 := do
  let r ← opening address
  let w ← get
  if w.direct then Hw.readDirect (w.card.registers + r.toUInt64) else w.card.read r

def poke (address : UInt64) (value : UInt32) : Job Unit := do
  let r ← opening address
  let w ← get
  if w.direct then Hw.writeDirect (w.card.registers + r.toUInt64) value else w.card.write r value

def peek64 (address : UInt64) : Job UInt64 := do
  return (← peek address).toUInt64 ||| (← peek (address + 4)).toUInt64 <<< 32

def poke64 (address value : UInt64) : Job Unit := do
  poke address value.toUInt32
  poke (address + 4) (value >>> 32).toUInt32

/-- Zeroes card memory. `address` and `bytes` are multiples of four. -/
def clear (address : UInt64) (bytes : Nat) : Job Unit := do
  let card := (← get).card
  let direct := (← get).direct
  let mut at_ := address
  let mut left := bytes
  for _ in [0:bytes / 0x100000 + 2] do
    if left == 0 then break
    let r ← opening at_
    let run := min left (0x100000 - (at_ &&& 0xfffff).toNat)
    if direct then
      for i in [0:run / 4] do
        Hw.writeDirect (card.registers + r.toUInt64 + (4 * i).toUInt64) 0
    else
      for i in [0:run / 4] do
        card.write (r + (4 * i).toUInt32) 0
    at_ := at_ + run.toUInt64
    left := left - run

/-! ## Card memory by way of the firmware, in confidential mode -/

/-- One request to move or set bytes. A place is where it starts, how long it is, and whether it is
card memory (2) or this machine's (1). -/
def carry (k : Carrier) (source target : UInt64 × UInt32) (bytes : Nat) (tag : ByteArray) (set_ : Option UInt32 := none) : Job ByteArray := do
  let place (p : UInt64 × UInt32) : ByteArray :=
    set32 (set64 (set64 (zeros 0x20) 0x00 p.1) 0x08 bytes.toUInt64) 0x18 p.2
  let mut last := set64 (zeros 16) 0 bytes.toUInt64
  match set_ with
  | some value => last := set32 (set32 last 8 value) 12 1
  | none => pure ()
  let b := place source ++ (tag ++ zeros 16).extract 0 16 ++ place target ++ last
  control k.client k.subdevice 0x20800afa b

/-- Writes `bytes` to card memory at `address`. -/
def cardWrite (address : UInt64) (bytes : ByteArray) : Job Unit := do
  let w ← get
  let some k := w.carrier | refuse "card memory by way of the firmware is for confidential mode"
  if bytes.size > k.room then refuse "more bytes than cross in one request"
  let (hidden, tag) := Crypto.Gcm.encrypt k.out (Cipher.nonce (k.sent + 1)) ByteArray.empty bytes
  Hw.store k.staging hidden
  set { w with carrier := some { k with sent := k.sent + 1 } }
  discard <| carry k (k.staging, 1) (address, 2) bytes.size tag

/-- Reads `bytes` bytes of card memory at `address`. -/
def cardRead (address : UInt64) (bytes : Nat) : Job ByteArray := do
  let w ← get
  let some k := w.carrier | refuse "card memory by way of the firmware is for confidential mode"
  if bytes > k.room then refuse "more bytes than cross in one request"
  let answer ← carry k (address, 2) (k.staging, 1) bytes (zeros 16)
  let w ← get
  let hidden ← Hw.load k.staging bytes.toUSize
  let some plain := Crypto.Gcm.decrypt? k.back (Cipher.nonce (k.received + 1)) ByteArray.empty hidden (answer.extract 0x20 0x30)
    | refuse s!"card memory came back and does not open under the agreed key (tag {shown (answer.extract 0x20 0x30)}, first bytes {shown (hidden.extract 0 16)})"
  set { w with carrier := some { k with received := k.received + 1 } }
  return plain

/-- Sets `bytes` bytes of card memory at `address` to `value`. -/
def cardSet (address : UInt64) (bytes : Nat) (value : UInt32) : Job Unit := do
  let some k := (← get).carrier | refuse "card memory by way of the firmware is for confidential mode"
  discard <| carry k (0, 0) (address, 2) bytes (zeros 16) (some value)

/-- Card memory of our own: whole pages, aligned, zeroed unless told not to. -/
def grab (bytes : Nat) (aligned : Nat := 4096) (zeroed : Bool := true) : Job UInt64 := do
  let w ← get
  let size := (roundUp (max bytes 1) 4096).toUInt64
  if size > w.free then refuse "no card memory left"
  let at_ := (w.free - size) / aligned.toUInt64 * aligned.toUInt64
  if at_ < w.floor then refuse "no card memory left"
  set { w with free := at_ }
  if zeroed then clear at_ size.toNat
  return at_

/-- Shared memory of our own, which the card reaches as system memory at the same address. -/
def share (bytes : Nat) : Job UInt64 := do
  let size := roundUp (max bytes 1) 4096
  let at_ ← Hw.allocSecond size.toUSize
  if at_ == 0 then refuse "no shared memory left for the card"
  if at_ &&& 0xfff != 0 then refuse "shared memory came unaligned"
  return at_

end Uniml.Gpu
