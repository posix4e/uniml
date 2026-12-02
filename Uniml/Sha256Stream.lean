/-
SHA-256 of bytes that arrive in pieces, on top of the copied `Uniml/Sha256.lean`.
-/
import Uniml.Sha256

namespace Uniml.Sha256

/-- A hash part way through. -/
structure Stream where
  state : State := start
  /-- Fewer than 64 bytes that have arrived and not yet been taken into the state. -/
  held : ByteArray := ByteArray.empty
  /-- Bytes so far. -/
  total : Nat := 0

namespace Stream

/-- The whole blocks of `b` taken in, the rest held. -/
def whole (state : State) (total : Nat) (b : ByteArray) : Stream :=
  let count := b.size / 64
  { state := blocks b count 0 state, held := b.extract (count * 64) b.size, total }

/-- More bytes. -/
def take (s : Stream) (b : ByteArray) : Stream :=
  if s.held.isEmpty then whole s.state (s.total + b.size) b
  else
    let need := 64 - s.held.size
    if b.size < need then { s with held := s.held ++ b, total := s.total + b.size }
    else
      let first := s.held ++ b.extract 0 need
      whole (blocks first 1 0 s.state) (s.total + b.size) (b.extract need b.size)

/-- The hash of all that arrived: 32 bytes. -/
def done (s : Stream) : ByteArray :=
  let room := if s.held.size + 9 ≤ 64 then 64 else 128
  let bits := (s.total * 8).toUInt64
  let last := (s.held.push 0x80 ++ ByteArray.mk (Array.replicate (room - s.held.size - 9) 0)) ++
    ByteArray.mk ((List.range 8).map fun i => (bits >>> (56 - 8 * i).toUInt64).toUInt8).toArray
  let st := blocks last (last.size / 64) 0 s.state
  [st.a, st.b, st.c, st.d, st.e, st.f, st.g, st.h].foldl word (ByteArray.emptyWithCapacity 32)

end Stream

end Uniml.Sha256
