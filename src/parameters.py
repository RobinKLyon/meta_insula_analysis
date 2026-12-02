"""Band names and publication labels shared by the PBLT analyses."""


BANDS = {
    "Theta": (4, 8),
    "Alpha": (8, 12),
    "Beta": (12, 30),
    "Gamma": (30, 50),
    "HFA": (50, 150),
}


BAND_DISPLAY_NAMES = {"HFA": "BGA", "aperiodic_exponent": "Exposant apériodique",
                      "aperiodic_offset": "Offset apériodique"}


def format_band_label(band):
    """Return the publication label and frequency range for a band."""
    display_name = BAND_DISPLAY_NAMES.get(band, band)
    if band in BANDS:
        low, high = BANDS[band]
        return f"{display_name} ({low:g}-{high:g} Hz)"
    return display_name


ALPHA_DEFAULT = 0.05
