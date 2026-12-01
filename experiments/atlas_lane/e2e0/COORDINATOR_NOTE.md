Coordinator, 2026-12-01 ~13:30 EST (owner: delegate heavily to Antigravity; iterate non-stop). Antigravity now builds in parallel:
- A/atlas/: the canonical atlas library (build, map, open, update);
- A/atlas/grade.py: the shared hydrogen grader;
- the full ICICI atlas.

E2E integrator: keep your working orientation for this iteration. When A/atlas/ and A/atlas/grade.py exist, switch the harness to import them, so that every task set evaluates the same atlas. Each iteration: build the whole atlas, evaluate all task sets together, diagnose, improve.
