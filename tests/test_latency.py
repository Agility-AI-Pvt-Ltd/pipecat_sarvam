from pipecat_sarvam_vobiz.latency import LatencyTracker


def test_latency_breakdown_uses_one_turn_and_one_clock():
    tracker = LatencyTracker()
    tracker.speech_started(10.0)
    tracker.speech_stopped(11.0)
    tracker.transcription(11.2, "hello")
    tracker.llm_text(11.55)

    assert tracker.first_audio(11.9) == {
        "turn": 1,
        "transcript": "hello",
        "speech_ms": 1000,
        "stt_ms": 200,
        "llm_ms": 350,
        "tts_ms": 350,
        "response_ms": 900,
    }
    assert tracker.first_audio(12.0) is None


def test_unanswered_turn_does_not_capture_previous_audio():
    tracker = LatencyTracker()
    tracker.speech_started(1.0)
    tracker.speech_stopped(1.5)
    tracker.transcription(1.6, "first")
    tracker.llm_text(1.7)
    tracker.first_audio(1.8)
    tracker.speech_started(2.0)
    tracker.speech_stopped(2.5)

    assert tracker.first_audio(2.6) is None
    tracker.transcription(2.7, "second")
    tracker.llm_text(2.8)
    assert tracker.first_audio(2.9)["turn"] == 2


def test_crm_results_are_bounded_and_do_not_duplicate_transcript():
    results = []
    tracker = LatencyTracker(results=results)
    tracker.speech_started(1.0)
    tracker.speech_stopped(1.2)
    tracker.transcription(1.3, "private customer words")
    tracker.llm_text(1.4)
    tracker.first_audio(1.5)

    assert results == [{
        "turn": 1,
        "speech_ms": 200,
        "stt_ms": 100,
        "llm_ms": 100,
        "tts_ms": 100,
        "response_ms": 300,
    }]


