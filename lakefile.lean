import Lake
open Lake DSL

/-! uniml: a language model on a graphics card, driven from a Lean unikernel in a trust domain
(README.md). The unikernel is silo-os, from the cluck repository, taken as it is at one commit. What is
here is what a graphics card adds to it. -/

package «uniml»

/-- The unikernel this runs on, at the commit it was built and run against. -/
require «silo-os» from git "https://github.com/posix4e/cluck" @ "f2c73d6066bf6f72d5567cc1c287f7b8f71d46b8"

/-- What is added to the unikernel's way to hardware, and in time the card's driver. -/
@[default_target]
lean_lib Uniml

/-- The unikernel's own cryptography (hashes, signatures checked, certificates read), built here from
its source where the unikernel's checkout has it. It is in a package of the unikernel's, `evm`, that
also holds an Ethereum client; requiring that package would bring the client and what it needs. These
files import none of it. -/
lean_lib Tls where
  srcDir := ".lake" / "packages" / "silo-os" / "evm"

/-- The one file of the unikernel's fast byte access that its cryptography is written over. -/
lean_lib Fast where
  srcDir := ".lake" / "packages" / "silo-os" / "evm"
  roots := #[`Fast.Bytes]

/-- The platform as an ordinary process, from the unikernel's own source. An ordinary process has no
hardware; these are there so that a program links and can be type-checked and built by `lake build`. -/
target platformHosted pkg : System.FilePath := do
  let src ← inputTextFile (pkg.dir / ".lake" / "packages" / "silo-os" / "rt" / "hosted" / "platform.c")
  buildO (pkg.buildDir / "rt" / "platform_hosted.o") src
    #["-I", (← getLeanIncludeDir).toString] #["-O2", "-fPIC"] "cc"

/-- The EFI services as an ordinary process finds them: absent. -/
target efiHosted pkg : System.FilePath := do
  let src ← inputTextFile (pkg.dir / ".lake" / "packages" / "silo-os" / "rt" / "hosted" / "efi.c")
  buildO (pkg.buildDir / "rt" / "efi_hosted.o") src
    #["-I", (← getLeanIncludeDir).toString] #["-O2", "-fPIC"] "cc"

/-- The second device as an ordinary process finds it: absent. -/
target secondHosted pkg : System.FilePath := do
  let src ← inputTextFile (pkg.dir / "rt" / "hosted.c")
  buildO (pkg.buildDir / "rt" / "second_hosted.o") src
    #["-I", (← getLeanIncludeDir).toString] #["-O2", "-fPIC"] "cc"

/-- The processor's instructions for AES and for multiplying without carries. The same file goes
into the image. -/
target cipherHosted pkg : System.FilePath := do
  let src ← inputTextFile (pkg.dir / "boot" / "cipher.c")
  buildO (pkg.buildDir / "rt" / "cipher_hosted.o") src
    #["-I", (← getLeanIncludeDir).toString] #["-O2", "-fPIC"] "cc"

/-- The unikernel's two constant-time functions for secrets (`Secret.lean`, over `Mini/Secret.lean`)
printed as C by `silo-os`'s `mini-print` and compiled for hosted executables. The EFI image build
prints them with the rest of the minimal runtime (`scripts/build-efi`). -/
target secretHosted pkg : System.FilePath := do
  let some printer ← findLeanExe? `«mini-print» | error "no mini-print"
  let printed ← (← printer.fetch).mapM fun exe => do
    let c := pkg.buildDir / "printed" / "secret.c"
    IO.FS.createDirAll (pkg.buildDir / "printed")
    IO.FS.writeFile c (← captureProc { cmd := exe.toString, args := #["secret"] })
    return c
  buildO (pkg.buildDir / "printed" / "secret.o") printed
    #["-I", (← getLeanIncludeDir).toString] #["-O2", "-fPIC"] "cc"

/-- Starts the card's firmware from files sent to it over TCP, and says what the firmware reports. -/
lean_exe «gpu-boot» where
  root := `GpuBoot
  moreLinkObjs := #[platformHosted, efiHosted, secondHosted, cipherHosted, secretHosted]

/-- Reads the three firmware files as the image would, as an ordinary process, and says what it finds. -/
lean_exe «firmware-check» where
  root := `FirmwareCheck
  moreLinkObjs := #[platformHosted, efiHosted, secondHosted, cipherHosted]

/-- Looks for an NVIDIA card passed through to the guest and says what it finds. Reads only. -/
lean_exe «gpu-probe» where
  root := `GpuProbe
  moreLinkObjs := #[platformHosted, efiHosted, secondHosted]

/-- Checks of what running a model needs that can be made without a card. -/
lean_exe «model-check» where
  root := `ModelCheck
  moreLinkObjs := #[secretHosted]

/-- Checks of the cryptography written here against published examples. -/
lean_exe «crypto-check» where
  root := `CryptoCheck
  moreLinkObjs := #[platformHosted, efiHosted, secondHosted, cipherHosted]
