import Uniml.Sha256Stream
import Uniml.Text.Tokens

/-! Checks, as an ordinary process, of the parts of running a model that need no card: SHA-256
against the standard's examples, the hash of bytes that arrive in pieces against the hash of the
same bytes whole, and, when given a packed tokenizer and reference cases (both made by
`scripts/pack-tokenizer`), the tokenizer against the ids a reference tokenizer gave.

    lake exe model-check [tokens.bin reference.txt] -/

open Uniml

def hexOf (bytes : ByteArray) : String :=
  bytes.foldl (fun s b => s ++ String.singleton (Nat.digitChar (b.toNat / 16)) ++ String.singleton (Nat.digitChar (b.toNat % 16))) ""

def unhex (s : String) : ByteArray := Id.run do
  let digit (c : Char) : UInt8 := (if c.isDigit then c.toNat - 48 else c.toNat - 87).toUInt8
  let cs := s.toList.toArray
  let mut out := ByteArray.emptyWithCapacity (cs.size / 2)
  for i in [0:cs.size / 2] do
    out := out.push (digit cs[2 * i]! * 16 + digit cs[2 * i + 1]!)
  return out

/-- FIPS 180-4's examples and the empty message. -/
def examples : List (ByteArray × String) :=
  [("".toUTF8, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
   ("abc".toUTF8, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
   ("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".toUTF8,
     "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
   (ByteArray.mk (Array.replicate 1000000 'a'.toNat.toUInt8),
     "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0")]

def hashes : IO Nat := do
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
  return failed

/-- Each reference case: the same ids, and the ids back to the same text. A case whose text is not
composed must be refused. -/
def tokens (packed reference : String) : IO Nat := do
  let t ← match Text.Tokens.read (← IO.FS.readBinFile packed) with
    | .ok t => pure t
    | .error why => IO.println s!"FAILED: {why}"; return 1
  let mut failed := 0
  let mut cases := 0
  let mut refused := 0
  for line in (← IO.FS.readFile reference).splitOn "\n" do
    let parts := (line.splitOn " ").toArray
    if parts.size < 2 then continue
    cases := cases + 1
    let text := if parts[0]! == "-" then ByteArray.empty else unhex parts[0]!
    let expected := (parts.extract 2 parts.size).map fun p => p.toNat!.toUInt32
    match t.ids text with
    | .ok got =>
      if parts[1]! != "C" then
        IO.println s!"FAILED: case {cases} is not composed text and was not refused"
        failed := failed + 1
      else if got != expected then
        IO.println s!"FAILED: case {cases}: got {got}, the reference has {expected}"
        failed := failed + 1
      else if t.text got != text then
        IO.println s!"FAILED: case {cases}: its ids do not give back its text"
        failed := failed + 1
    | .error why =>
      if parts[1]! == "C" then
        IO.println s!"FAILED: case {cases} refused: {why}"
        failed := failed + 1
      else refused := refused + 1
  if failed == 0 then
    IO.println s!"model-check: the tokenizer gives the reference's ids for {cases - refused} texts and refuses {refused} that are not composed"
  return failed

def main (args : List String) : IO UInt32 := do
  let mut failed ← hashes
  match args with
  | [packed, reference] => failed := failed + (← tokens packed reference)
  | [] => IO.println "model-check: no packed tokenizer given, so the tokenizer was not checked"
  | _ => IO.println "usage: model-check [tokens.bin reference.txt]"; return 2
  return (if failed == 0 then 0 else 1)
