"""Unit tests for the TTS provider interface and OpenRouter implementation.

Validates: Requirements 5.4, 5.6

These tests never construct the real OpenAI client and make no network calls.
A fake client stands in for the OpenAI SDK's audio/speech API so we can assert
that ``synthesize`` returns the provider's audio bytes unchanged and forwards
the configured model, voice, and verbatim input text.
"""
import inspect

from vg.generate_voice import OpenRouterTTSProvider, TTSProvider


class _FakeBinaryResponse:
    """Mimics OpenAI's HttpxBinaryResponseContent: exposes `.content` bytes."""

    def __init__(self, content: bytes) -> None:
        self.content = content


class _FakeSpeech:
    """Records the create() kwargs and returns canned audio bytes."""

    def __init__(self, audio: bytes) -> None:
        self._audio = audio
        self.calls: list[dict] = []

    def create(self, **kwargs) -> _FakeBinaryResponse:
        self.calls.append(kwargs)
        return _FakeBinaryResponse(self._audio)


class _FakeAudio:
    def __init__(self, speech: _FakeSpeech) -> None:
        self.speech = speech


class _FakeClient:
    """Fake OpenAI client: only the audio.speech.create path is implemented."""

    def __init__(self, audio_bytes: bytes) -> None:
        self.audio = _FakeAudio(_FakeSpeech(audio_bytes))


def _provider_with_fake(audio_bytes: bytes) -> tuple[OpenRouterTTSProvider, _FakeClient]:
    """Build an OpenRouterTTSProvider wired to a fake client (no network).

    The real __init__ constructs the OpenAI client, so we bypass it with
    __new__ and inject the fake directly — guaranteeing no real client is ever
    constructed in this test.
    """
    provider = OpenRouterTTSProvider.__new__(OpenRouterTTSProvider)
    fake_client = _FakeClient(audio_bytes)
    provider._client = fake_client
    return provider, fake_client


def test_satisfies_tts_provider_protocol() -> None:
    """OpenRouterTTSProvider structurally matches TTSProvider.synthesize (Req 5.6).

    The Protocol is intentionally not runtime_checkable, so we compare method
    signatures to confirm the concrete class conforms to the vendor-neutral
    interface the Voice_Module depends on.
    """
    assert hasattr(OpenRouterTTSProvider, "synthesize")
    expected = inspect.signature(TTSProvider.synthesize)
    actual = inspect.signature(OpenRouterTTSProvider.synthesize)
    assert actual == expected


def test_synthesize_returns_mocked_bytes() -> None:
    """synthesize returns the provider's raw audio bytes unchanged (Req 5.4)."""
    audio = b"\x00\x01RIFFfake-audio-bytes\xff"
    provider, _ = _provider_with_fake(audio)

    result = provider.synthesize(
        text="hello world", model="tts-model", voice="narrator", timeout_s=120
    )

    assert result == audio


def test_synthesize_forwards_model_voice_and_verbatim_input() -> None:
    """synthesize passes model, voice, and the verbatim text through (Req 5.4)."""
    provider, fake_client = _provider_with_fake(b"audio")
    text = "Verbatim narration — kept character for character."

    provider.synthesize(text=text, model="eleven-tts", voice="rachel", timeout_s=90)

    assert len(fake_client.audio.speech.calls) == 1
    kwargs = fake_client.audio.speech.calls[0]
    assert kwargs["model"] == "eleven-tts"
    assert kwargs["voice"] == "rachel"
    assert kwargs["input"] == text
    assert kwargs["timeout"] == 90
    # mp3 is requested explicitly: OpenRouter's TTS only accepts "mp3"/"pcm"
    # (wav is rejected with a 400). The caller transcodes the returned mp3 to
    # WAV before saving voiceover.wav.
    assert kwargs["response_format"] == "mp3"


def test_synthesize_uses_config_tts_format() -> None:
    """synthesize uses config.tts_format when initialized with Config."""
    from vg.models import Config
    config = Config(
        _env_file=None,
        openrouter_api_key="sk-test",
        llm_model="model",
        tts_provider="openrouter",
        tts_model="google/gemini-3.8-flash-lite-tts",
        tts_voice="puck",
        tts_format="wav",
    )
    fake_client = _FakeClient(b"wav-bytes")
    provider = OpenRouterTTSProvider(config, client=fake_client)

    provider.synthesize(text="hello", model="google/gemini-3.8-flash-lite-tts", voice="puck", timeout_s=60)

    assert len(fake_client.audio.speech.calls) == 1
    assert fake_client.audio.speech.calls[0]["response_format"] == "wav"


def test_synthesize_allows_explicit_response_format_override() -> None:
    """synthesize allows explicit response_format keyword argument."""
    provider, fake_client = _provider_with_fake(b"audio")
    provider.synthesize(
        text="hello",
        model="some-model",
        voice="some-voice",
        timeout_s=60,
        response_format="opus",
    )
    assert len(fake_client.audio.speech.calls) == 1
    assert fake_client.audio.speech.calls[0]["response_format"] == "opus"


def test_config_tts_format_aliases() -> None:
    """Config loads tts_format from TTS_FORMAT or TTS_RESPONSE_FORMAT."""
    from vg.models import Config
    c1 = Config(
        _env_file=None,
        openrouter_api_key="sk-test",
        llm_model="model",
        tts_provider="openrouter",
        tts_model="m",
        tts_voice="v",
        tts_format="flac",
    )
    assert c1.tts_format == "flac"
    assert c1.tts_response_format == "flac"

    c2 = Config(
        _env_file=None,
        openrouter_api_key="sk-test",
        llm_model="model",
        tts_provider="openrouter",
        tts_model="m",
        tts_voice="v",
        tts_response_format="aac",
    )
    assert c2.tts_format == "aac"
    assert c2.tts_response_format == "aac"


def test_pcm_synthesis_wraps_in_wav() -> None:
    """synthesize converts raw PCM to WAV format with RIFF header."""
    raw_pcm = b"\x00\x00" * 2400  # 16-bit mono 0.1s at 24kHz
    provider, _ = _provider_with_fake(raw_pcm)
    result = provider.synthesize(
        text="test pcm",
        model="google/gemini-3.8-flash-lite-tts",
        voice="puck",
        timeout_s=60,
        response_format="pcm",
    )
    assert result.startswith(b"RIFF")
    assert b"WAVE" in result[:12]


def test_audio_to_wav_bytes_pcm() -> None:
    """_audio_to_wav_bytes handles raw PCM data cleanly."""
    from vg.generate_voice import _audio_to_wav_bytes
    raw_pcm = b"\x00\x00" * 4800
    wav = _audio_to_wav_bytes(raw_pcm, audio_format="pcm")
    assert wav.startswith(b"RIFF")
