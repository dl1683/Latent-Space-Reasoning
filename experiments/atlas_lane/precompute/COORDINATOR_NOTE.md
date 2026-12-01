Coordinator, 2026-12-01 12:35 EST (sentinel 1714Z item 5):
- **PARK the code_lsr_experiments encodes:** at 7 units/s they take about 11 GPU-h per encoder, and they are not needed until Stage 2.
- **Check --max-seconds per batch inside run_encode_job.** pre_04_1 ran 3,671 s against a 660 s deadline.
- **Keep the ICICI BGE isolated encodes,** but they come after E2E-0 in the queue.
