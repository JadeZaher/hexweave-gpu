"""In-register preambles for the rubric: whole training documents of one register.

`hexweave complete` and `hexweave score` otherwise fill the window before a short prompt with a fixed
encyclopedia passage. A preamble of real documents of the prompt's own register (each followed by
the corpus document separator 0x03) replaces it. See docs/HONEY-GROUPS.md section 18.5.
"""
import hashlib, pathlib

SEPARATOR = b"\x03"
MINIMUM_BYTES = 4096            # a preamble reaches at least this long, so it fills a 4,095-byte window
LARGEST_DOCUMENT = 8192         # longer documents are skipped, which keeps a prompt file under 16 KB
READ_BYTES = 8_000_000          # documents are taken from this much text after the start offset
REGISTERS = ("story", "wiki")


def classify(document):
    """Encyclopedia text carries ` = ` headings, ` @-@ ` joins or `<unk>`; everything else is a story."""
    markers = (b" = ", b" @-@ ", b"<unk>")
    return "wiki" if any(marker in document for marker in markers) else "story"


def documents(raw):
    """Whole documents of `raw`: split on the separator, dropping the cut first and last pieces."""
    pieces = raw.split(SEPARATOR)
    return pieces[1:-1]


def build(raw, minimum=MINIMUM_BYTES, largest=LARGEST_DOCUMENT):
    """{register: preamble bytes}: leading whole documents of each register the text has enough of
    (a stories-only corpus yields only `story`), each then a separator; ValueError when none does."""
    chosen = {register: bytearray() for register in REGISTERS}
    for document in documents(raw):
        register = classify(document)
        if not document.strip() or len(document) > largest or len(chosen[register]) >= minimum:
            continue
        try:
            document.decode("utf-8")
        except UnicodeDecodeError:
            continue
        chosen[register] += document + SEPARATOR
    enough = {register: bytes(text) for register, text in chosen.items() if len(text) >= minimum}
    if not enough:
        raise ValueError("not enough documents of any register in the text read")
    return enough


def load(train, start, out):
    """Cached preambles under `out` (preamble-<register>.bin; only registers `train` has) from `train` after byte `start`."""
    paths = {register: out / f"preamble-{register}.bin" for register in REGISTERS}
    if not any(path.exists() for path in paths.values()):
        with train.open("rb") as handle:
            handle.seek(start)
            built = build(handle.read(READ_BYTES))
        out.mkdir(parents=True, exist_ok=True)
        for register, text in built.items():
            paths[register].write_bytes(text)
    return {register: {"path": path, "bytes": path.read_bytes(),
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:12]}
            for register, path in paths.items() if path.exists()}


def opposite(register):
    """The other register."""
    return "wiki" if register == "story" else "story"
