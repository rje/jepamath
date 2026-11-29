"""Immutable identities for the independent 70M screened confirmation."""

from screened_confirmation.patch_protocol import SCREEN_PROTOCOL

PHASE_PROTOCOL = "bf62d34a5409d34b9c7be1b5c4f93dbde05e2b7ccfd459c1e845ebbcaa6eb31a"
PHASE_MANIFEST = "3ccd34068d65d7590fa9694ca269703b63eb1b3734bf96c58bae47d5566709db"
PANEL_MANIFEST = "a119c4328305cdb5de7883c68f12d38e480a5d69ca5c00d123bbce3bb9da2c98"
PANEL_ARCHIVE = "3eac426a70936b314eadeece178b174d1bd5ae0fa8302163691a84453116c1c1"
PANEL_QUALIFICATION = "b956f876090e17915f9c03114b44caddbe431619de6e1677a6214c1b34527a3e"
ORDINARY_CONDITIONS = {
    f"{phase}/{light}" for phase in ("early", "late") for light in ("lit", "unshadowed")
}
