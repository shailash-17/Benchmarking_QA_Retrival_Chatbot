# BenchQA Documentation Index

Root-level foundational documents:

- [../README.md](../README.md) — project overview, environment summary, and repo map.
- [../PROJECT_SPEC.md](../PROJECT_SPEC.md) — formal research specification, metrics, and strict rules.
- [../ARCHITECTURE.md](../ARCHITECTURE.md) — architecture diagram, component contracts, anti-leakage design, and SQLite schema.
- [../IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md) — phased delivery plan, exit criteria, and risk register.
- [../AGENTS.md](../AGENTS.md) — mandatory engineering and research integrity rules.

Planned documentation to add in later phases:

- [evaluation_protocol.md](evaluation_protocol.md) (Phases 1–6) — exact Recall@K, MRR, EM, F1 definitions, evidence mapping, windowing, multi-embedding bootstrap, generation pilot, and faithfulness judge/human-validation protocol.
- [annotation_guidelines.md](annotation_guidelines.md) (Phase 6) — blind human faithfulness rubric, label definitions, toy examples, and import/agreement commands.
- [generation_improvement_plan.md](generation_improvement_plan.md) (Phase 6) — proposed single-factor development plan to improve generation quality (no Phase 6 Gemini calls executed).
- `docs/experiment_report.md` (Phase 7/8) — methodology, measured tables, gap analysis, and limitations.
- `docs/reproducibility.md` (Phase 8) — clean-clone reproduction guide and dataset/model attribution.
