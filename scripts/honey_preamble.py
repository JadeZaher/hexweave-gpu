"""In-register preambles for the rubric: whole training documents of one register.

`hexweave complete` and `hexweave score` otherwise fill the window before a short prompt with a fixed
encyclopedia passage. A preamble of real documents of the prompt's own register (each followed by
the corpus document separator 0x03) replaces it. See docs/HONEY-GROUPS.md section 18.5.
"""
import functools, hashlib, json, pathlib

SEPARATOR = b"\x03"
MINIMUM_BYTES = 4096            # a preamble reaches at least this long, so it fills a 4,095-byte window
LARGEST_DOCUMENT = 8192         # longer documents are skipped, which keeps a prompt file under 16 KB
READ_BYTES = 8_000_000          # documents are taken from this much text after the start offset
REGISTERS = ("story", "wiki")
MANIFEST = "preamble-manifest.json"
MARKERS = (b" = ", b" @-@ ", b"<unk>")


def classify(document):
    """Encyclopedia text carries ` = ` headings, ` @-@ ` joins or `<unk>`; everything else is a story."""
    return "wiki" if any(marker in document for marker in MARKERS) else "story"


def documents(raw):
    """Whole documents of `raw`: split on the separator, dropping the cut first and last pieces."""
    pieces = raw.split(SEPARATOR)
    return pieces[1:-1]


def build(raw, minimum=MINIMUM_BYTES, largest=LARGEST_DOCUMENT):
    """{register: preamble bytes}: leading whole documents of each register the text has enough of
    (a stories-only corpus yields only `story`), each then a separator; ValueError when none does."""
    return build_report(raw, minimum, largest)[0]


def build_report(raw, minimum=MINIMUM_BYTES, largest=LARGEST_DOCUMENT):
    """(`build`'s preambles, report): per register the documents seen, bytes kept and, when it has too
    little for a preamble, the reason it is dropped."""
    chosen = {register: bytearray() for register in REGISTERS}
    seen = dict.fromkeys(REGISTERS, 0)
    for document in documents(raw):
        register = classify(document)
        seen[register] += 1
        if not document.strip() or len(document) > largest or len(chosen[register]) >= minimum:
            continue
        try:
            document.decode("utf-8")
        except UnicodeDecodeError:
            continue
        chosen[register] += document + SEPARATOR
    enough = {register: bytes(text) for register, text in chosen.items() if len(text) >= minimum}
    registers = {}
    for register in REGISTERS:
        entry = {"documents": seen[register], "bytes": len(chosen[register]), "kept": register in enough}
        if register not in enough:
            entry["reason"] = (f"{seen[register]} {register} documents in the text read held {len(chosen[register])} "
                               f"usable bytes (under {minimum}); classified by `classify`: a document with "
                               f"{', '.join(repr(marker.decode()) for marker in MARKERS)} is wiki, any other is story")
        registers[register] = entry
    if not enough:
        raise ValueError("not enough documents of any register in the text read")
    return enough, registers


@functools.lru_cache(maxsize=8)
def _digest(path, size, modified):
    """sha256 of a file, remembered for one (path, size, mtime) so a process hashes it once."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def train_stamp(train):
    """What identifies a corpus text: its resolved path, size and sha256 (a cache built from another text is stale)."""
    train = pathlib.Path(train).resolve()
    status = train.stat()
    return {"corpus": str(train), "train_bytes": status.st_size,
            "train_sha256": _digest(str(train), status.st_size, status.st_mtime_ns)}


def manifest(out):
    """The preamble manifest under `out`, or None."""
    path = pathlib.Path(out) / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load(train, start, out):
    """Cached preambles under `out` (preamble-<register>.bin) from `train` after byte `start`. Which
    registers exist is read from `preamble-manifest.json` (the classification, how each register was
    decided and the corpus stamp), never from which files are present; a stale manifest rebuilds."""
    stamp = {**train_stamp(train), "start": start, "read_bytes": READ_BYTES, "minimum": MINIMUM_BYTES,
             "largest_document": LARGEST_DOCUMENT}
    out = pathlib.Path(out)
    recorded = manifest(out)
    if recorded is None or recorded.get("stamp") != stamp:
        with pathlib.Path(train).open("rb") as handle:
            handle.seek(start)
            built, registers = build_report(handle.read(READ_BYTES), MINIMUM_BYTES, LARGEST_DOCUMENT)
        out.mkdir(parents=True, exist_ok=True)
        for register in REGISTERS:
            (out / f"preamble-{register}.bin").unlink(missing_ok=True)
        for register, text in built.items():
            (out / f"preamble-{register}.bin").write_bytes(text)
        recorded = {"stamp": stamp, "registers": registers,
                    "decision": "register of a document: wiki when it holds a ' = ' heading, ' @-@ ' join or "
                                "'<unk>', else story; a register is kept when its leading whole documents "
                                f"reach {MINIMUM_BYTES} bytes"}
        (out / MANIFEST).write_text(json.dumps(recorded, indent=1), encoding="utf-8")
    paths = {register: out / f"preamble-{register}.bin" for register in REGISTERS
             if recorded["registers"][register]["kept"]}
    return {register: {"path": path, "bytes": path.read_bytes(),
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:12]}
            for register, path in paths.items()}


def dropped(out):
    """{register: reason} of registers the corpus lacked, from the manifest under `out`."""
    recorded = manifest(out) or {"registers": {}}
    return {register: entry["reason"] for register, entry in recorded["registers"].items() if not entry["kept"]}


def opposite(register):
    """The other register."""
    return "wiki" if register == "story" else "story"
