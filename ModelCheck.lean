import Uniml.Sha256Stream

/-! Checks, as an ordinary process, of the parts of running a model that need no card. So far:
SHA-256 against the standard's examples, and the hash of bytes that arrive in pieces against the
hash of the same bytes whole.

    lake exe model-check -/

open Uniml

def hexOf (bytes : ByteArray) : String :=
  bytes.foldl (fun s b => s ++ String.singleton (Nat.digitChar (b.toNat / 16)) ++ String.singleton (Nat.digitChar (b.toNat % 16))) ""

/-- FIPS 180-4's examples and the empty message. -/
def examples : List (ByteArray × String) :=
  [("".toUTF8, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
   ("abc".toUTF8, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
   ("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".toUTF8,
     "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
   (ByteArray.mk (Array.replicate 1000000 'a'.toNat.toUInt8),
     "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0")]

def main : IO UInt32 := do
  let mut failed := 0
  for (message, expected) in examples do
    if hexOf (Sha256.hash message) != expected then
      IO.println s!"FAILED: SHA-256 of a message of {message.size} bytes"
      failed := failed + 1
  -- In pieces of every awkward size, against the whole.
  let message := ByteArray.mk ((Array.range 5000).map fun i => (i * 131 + i / 7).toUInt8)
  let whole := Sha256.hash message
  for piece in [1, 3, 55, 56, 63, 64, 65, 119, 128, 1000, 4999, 5000] do
    let mut stream : Sha256.Stream := {}
    for i in [0:(message.size + piece - 1) / piece] do
      stream := stream.take (message.extract (i * piece) (min message.size ((i + 1) * piece)))
    if stream.done != whole then
      IO.println s!"FAILED: SHA-256 in pieces of {piece} bytes"
      failed := failed + 1
  if failed == 0 then IO.println "model-check: SHA-256 right on the standard's examples, and in pieces"
  return (if failed == 0 then 0 else 1)
