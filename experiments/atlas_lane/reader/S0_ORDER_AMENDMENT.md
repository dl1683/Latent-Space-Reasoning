# S0 pre-run numerical amendment

A frozen-checkpoint CPU engineering probe with 16 regions and witness slots found a mapped permutation error of 0.046875 in BF16 and 0.00000519 in FP32. Independent-pair outputs outside the changed region were identical. The comparison used the same task masks and order-invariant RoPE positions. The scheduled original GPU row was unclaimed and was parked. No D2-v4 score was inspected.

The BF16 runner now sorts numeric option payloads by byte value before the model call and maps scores back to the caller's region order. The mask, task global edges, repeated RoPE positions and max 0.01 score-error requirement are unchanged. This makes finite-precision reduction order deterministic. The sort and transport count toward observed reader time. The original freeze remains as a historical pre-run receipt. Small-probe BF16 error is a CPU result. GPU execution and large-shape behavior use the amended freeze.
