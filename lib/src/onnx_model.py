"""Shared ONNX selection and production loader; optional imports stay lazy."""

DEFAULT_MODEL = 'nemo-parakeet-tdt-0.6b-v3'
# prepare() exit code for a cache miss or corrupt file that a download can fix.
NEEDS_DOWNLOAD = 3


def resolve_model(settings, explicit=None):
    # Orukeet ships only int8 files and ignores quantization, so the user's
    # Parakeet setting is carried through untouched.
    model = explicit or settings.get('onnx_asr_model', DEFAULT_MODEL)
    return model, settings.get('onnx_asr_quantization', 'int8'), settings.get('onnx_asr_use_vad', True)


def clean_vad_batch_size(value):
    """onnx_asr_vad_batch_size as onnx-asr needs it: a whole number, at least 1."""
    if isinstance(value, bool) or not isinstance(value, int):
        return 1
    return max(1, value)


def effective_quantization(model, quantization):
    """Orukeet ships only int8 files, whatever onnx_asr_quantization says."""
    return 'int8' if model == 'orukeet' else quantization


def load_model(model, quantization='int8', use_vad=True, *, vad_batch_size=1, offline=False, repair=False):
    import onnx_asr
    quantization = effective_quantization(model, quantization)
    if model == 'orukeet':
        try:
            from .orukeet import download_model
        except ImportError:
            from orukeet import download_model
        directory = download_model(offline=offline, repair=repair)
        loaded = onnx_asr.load_model('nemo-conformer-tdt', path=directory, quantization=quantization)
    elif quantization:
        loaded = onnx_asr.load_model(model, quantization=quantization)
    else:
        loaded = onnx_asr.load_model(model)
    # One segment per inference by default. onnx-asr's own default of 8 pads
    # segments to the longest and runs them together; a 2-minute dictation then
    # peaks near 4 GB, which ONNX Runtime's arena keeps until unload (#302).
    # Batching is only faster on long GPU recordings, by roughly 10%.
    vad_model = _with_vad(loaded, onnx_asr.load_vad('silero'), vad_batch_size) if use_vad else None
    return loaded, vad_model


def _with_vad(loaded, vad, batch_size):
    try:
        return loaded.with_vad(vad, batch_size=batch_size)
    except TypeError:
        # onnx-asr 0.13 takes the batch size per recognize() call (#322).
        return _BatchedVad(loaded.with_vad(vad), batch_size)


class _BatchedVad:
    def __init__(self, model, batch_size):
        self._model = model
        self._batch_size = batch_size

    def recognize(self, *args, **kwargs):
        return self._model.recognize(*args, batch_size=self._batch_size, **kwargs)


def active_provider(model):
    """The execution provider a loaded model runs on, or None if it can't be read.

    onnx-asr keeps its ONNX Runtime session on private attributes, so this is
    best effort and only feeds the load log.
    """
    try:
        asr = model.asr
        session = getattr(asr, '_encoder', None) or getattr(asr, '_model', None)
        provider = session.get_providers()[0]
        return provider if isinstance(provider, str) else None
    except Exception:
        return None


def prepare(selection, offline):
    """Setup's readiness check, run in the backend venv; returns an exit code."""
    try:
        from .orukeet import ChecksumError
    except ImportError:
        from orukeet import ChecksumError
    try:
        load_model(*selection, offline=offline, repair=not offline)
    except (FileNotFoundError, ChecksumError):
        # Offline misses (Hub and Orukeet alike) and corrupt files are fixable by
        # downloading; anything else is a real error and propagates.
        if offline:
            return NEEDS_DOWNLOAD
        raise
    return 0
