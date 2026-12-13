from experiments.benchmark_cpu import summarize_latencies
from scripts.audit_pangram import levenshtein_align


def test_levenshtein_and_cer():
    subs, ins, dels, edits, _ = levenshtein_align("THEQUICKBROWN", "THEQUICKBRVVON")
    assert edits == 3
    assert ins == 1

    subs2, ins2, dels2, edits2, _ = levenshtein_align("FOXJUMPSOVER", "FOXJUMPSOVER")
    assert (subs2, ins2, dels2, edits2) == (0, 0, 0, 0)


def test_benchmark_summary():
    s = summarize_latencies([10.0, 20.0, 30.0, 40.0])
    assert s["mean_ms"] == 25.0
    assert s["median_ms"] == 25.0
    assert s["sustained_fps"] == 40.0

