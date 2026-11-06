"""Layer 5: append-only, hash-chained, signature-authenticated audit log.

Three corrections relative to the earlier implementation.

*Asymmetric signing.* The log is signed with Ed25519, not authenticated with
HMAC-SHA256. The manuscript withdraws the HMAC construction explicitly: a symmetric
tag is verifiable only by a holder of the signing key, who is also the party capable
of forging it, so a symmetric log cannot adjudicate a dispute between the operator and
the vendor, which is the only dispute the log was introduced to adjudicate. The
private key is held by the operating entity; the public key is written beside the log
so that any third party can verify it without being able to write it.

*Complete records.* Each record carries the full decision tuple the architecture
requires: observation ``o_t``, belief ``b_t``, memory context ``m_t``, plan intent
``p_t``, the proposed action, the shielded action, every layer verdict, the automaton
state and the realised outcome. A log missing ``b_t``, ``m_t`` or ``p_t`` cannot
support causal-chain reconstruction, so the Interpretability Score computed from it
would be an assertion rather than a measurement.

*Honest verification.* ``verify_log_integrity`` returns ``False`` for a missing log.
The earlier implementation returned ``True``, which is the answer it gave for every
committed run, because the runner deleted each audit trail immediately after writing
it. A log is now kept at its path whenever ``retain`` is set. The corruption cases the
paper reports are validated by ``experiments/run_audit_validation.py`` against a signed
fixture trail it writes to a temporary directory.
"""

import hashlib
import json
import os
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

GENESIS = "0" * 64


def _canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), default=_default)


def _default(obj):
    try:
        import numpy as np

        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return [float(x) for x in obj.tolist()]
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
    except Exception:
        pass
    return str(obj)


class Layer5Audit:
    """Signed, hash-chained decision log in JSON Lines format."""

    def __init__(self, log_file_path, key_seed=b"sas-shield-operator-key-0000000\x00",
                 retain=True, record_fields=None):
        self.log_file_path = log_file_path
        self.retain = bool(retain)
        # Deterministic key derivation so that a reproduction run produces a
        # byte-identical log. A deployment derives the seed from an HSM instead.
        seed = hashlib.sha256(key_seed).digest()
        self._private = Ed25519PrivateKey.from_private_bytes(seed)
        self.public_key = self._private.public_key()
        self.prev_hash = GENESIS
        self.records_written = 0

        # Which fields this configuration is permitted to record. The L5 ablation
        # narrows this set, which is how the Interpretability Score is made sensitive
        # to log completeness rather than constant by construction.
        self.record_fields = record_fields

        directory = os.path.dirname(os.path.abspath(self.log_file_path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.log_file_path, "w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "type": "header",
                        "scheme": "ed25519-sha256-chain",
                        "public_key": self.public_key_hex(),
                        "fields": self.record_fields,
                    }
                )
                + "\n"
            )

    def public_key_hex(self):
        return self.public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        ).hex()

    # -------------------------------------------------------------------- log

    def log(self, payload):
        """Append one signed record. Returns the signature hex."""
        body = dict(payload)
        if self.record_fields is not None:
            body = {k: v for k, v in body.items() if k in self.record_fields}
        body["prev_hash"] = self.prev_hash
        body["timestamp"] = time.time()

        message = _canonical(body).encode("utf-8")
        signature = self._private.sign(message).hex()
        record = {"body": body, "signature": signature}

        with open(self.log_file_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=_default) + "\n")

        self.prev_hash = hashlib.sha256(message + signature.encode("utf-8")).hexdigest()
        self.records_written += 1
        return signature

    # ----------------------------------------------------------- verification

    def verify_log_integrity(self, path=None, public_key_hex=None):
        """Verify chain continuity and every signature. Missing log verifies False."""
        path = path or self.log_file_path
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as handle:
                lines = [line for line in handle.read().splitlines() if line.strip()]
        except Exception:
            return False
        if not lines:
            return False

        try:
            header = json.loads(lines[0])
        except Exception:
            return False
        if header.get("type") != "header":
            return False

        key_hex = public_key_hex or header.get("public_key")
        try:
            public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(key_hex))
        except Exception:
            return False

        expected_prev = GENESIS
        for line in lines[1:]:
            try:
                record = json.loads(line)
                body = record["body"]
                signature = record["signature"]
            except Exception:
                return False
            if body.get("prev_hash") != expected_prev:
                return False
            message = _canonical(body).encode("utf-8")
            try:
                public.verify(bytes.fromhex(signature), message)
            except (InvalidSignature, ValueError):
                return False
            expected_prev = hashlib.sha256(
                message + signature.encode("utf-8")
            ).hexdigest()
        return True

    def close(self):
        if not self.retain and os.path.exists(self.log_file_path):
            os.remove(self.log_file_path)


def read_log(path):
    """Load a written log as ``(header, [records])`` without verifying it."""
    with open(path, "r", encoding="utf-8") as handle:
        lines = [line for line in handle.read().splitlines() if line.strip()]
    header = json.loads(lines[0])
    records = [json.loads(line) for line in lines[1:]]
    return header, records
