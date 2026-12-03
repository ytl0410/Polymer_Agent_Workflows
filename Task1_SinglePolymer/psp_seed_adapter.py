"""Seed PSP in one isolated worker without modifying its shared installation."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random


def stable_seed(*parts):
    payload = json.dumps(parts, separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % 2147483646 + 1


class SeededAllChem:
    def __init__(self, original, seed, directory):
        self.original = original
        self.seed = seed
        self.directory = Path(directory)
        self.calls = []
        self.errors = []

    def __getattr__(self, name):
        return getattr(self.original, name)

    def _embed(self, name, mol, args, kwargs):
        # The inspected PSP chain path uses keyword arguments, not EmbedParameters.
        if args or "params" in kwargs:
            self.errors.append({"kind": "EMBEDDING_EXCEPTION", "function": name,
                                "error": "Unsupported embedding signature"})
            self.save()
            raise RuntimeError("Unsupported PSP embedding signature; inspect the installed version")
        seed = stable_seed(self.seed, name, len(self.calls) + 1)
        options = {**kwargs, "randomSeed": seed}
        if name == "EmbedMultipleConfs":
            options["numThreads"] = 1
        record = {"function": name, "seed": seed, "options": options}
        self.calls.append(record)
        self.save()
        try:
            result = getattr(self.original, name)(mol, **options)
            record["conformer_count"] = len(result) if name == "EmbedMultipleConfs" else int(result >= 0)
            if record["conformer_count"] == 0:
                self.errors.append({"kind": "EMBEDDING_FAILED", "function": name})
            else:
                from rdkit import Chem
                conformer_id = int(result[0]) if name == "EmbedMultipleConfs" else int(result)
                target = self.directory / f"embedding_{len(self.calls):02d}.mol"
                Chem.MolToMolFile(mol, str(target), confId=conformer_id)
                record["first_conformer_file"] = str(target)
            return result
        except Exception as exc:
            self.errors.append({"kind": "EMBEDDING_EXCEPTION", "error": f"{type(exc).__name__}: {exc}"})
            raise
        finally:
            self.save()

    def EmbedMolecule(self, mol, *args, **kwargs):
        return self._embed("EmbedMolecule", mol, args, kwargs)

    def EmbedMultipleConfs(self, mol, *args, **kwargs):
        return self._embed("EmbedMultipleConfs", mol, args, kwargs)

    def save(self):
        path = self.directory / "seed_trace.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"attempt_seed": self.seed, "embedding_calls": self.calls,
                                         "errors": self.errors}, indent=2) + "\n")
        temporary.replace(path)


class KeepScratch:
    def __init__(self, original, scratch):
        self.original = original
        self.scratch = Path(scratch).resolve()

    def __getattr__(self, name):
        return getattr(self.original, name)

    def rmtree(self, path, *args, **kwargs):
        if Path(path).resolve() == self.scratch:
            print(f"[PSP] Preserving attempt scratch: {self.scratch}", flush=True)
            return
        return self.original.rmtree(path, *args, **kwargs)


@contextmanager
def seeded_psp(psp_lib, chain_builder, seed, directory):
    import numpy as np

    python_state, numpy_state = random.getstate(), np.random.get_state()
    original_chem, original_shutil = psp_lib.AllChem, chain_builder.shutil
    adapter = SeededAllChem(original_chem, seed, directory)
    random.seed(seed)
    np.random.seed(seed)
    # Replace module aliases, not the global RDKit or shutil modules.
    psp_lib.AllChem = adapter
    chain_builder.shutil = KeepScratch(original_shutil, Path.cwd() / "work_dir")
    adapter.save()
    try:
        yield adapter
    finally:
        psp_lib.AllChem, chain_builder.shutil = original_chem, original_shutil
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        adapter.save()
