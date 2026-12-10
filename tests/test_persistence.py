from __future__ import annotations

from pathlib import Path

from src.persistence import PersistenceStore
from src.skill_engine import compute_explainable_score, extract_profiles, match_skills_with_evidence
from src.models import GapAnalysisReport
from src.roadmap_engine import generate_personalized_roadmap


def test_persistence_multi_user_isolation_and_progress(tmp_path: Path) -> None:
    db_file = tmp_path / "test_cp.db"
    store = PersistenceStore(db_path=db_file)

    res = Path("data/sample_resume.txt").read_text(encoding="utf-8")
    jd = Path("data/sample_job_description.txt").read_text(encoding="utf-8")
    res_p, jd_p, _ = extract_profiles(res, jd, use_llm=False)
    matches = match_skills_with_evidence(res_p, jd_p)
    score = compute_explainable_score(matches, res, jd)
    gap = GapAnalysisReport(readiness_level="Developing Fit", executive_summary="Test summary")

    store.save_analysis("alice", "ws_1", res_p, jd_p, matches, score, gap)
    store.save_analysis("bob", "ws_2", res_p, jd_p, matches, score, gap)

    roadmap = generate_personalized_roadmap(matches, jd_p, res_p, use_llm=False)
    saved = store.save_roadmap_items("alice", "ws_1", roadmap)
    assert len(saved) > 0

    first_id = saved[0].item_id
    updated = store.update_roadmap_progress("alice", "ws_1", first_id, "Completed", notes="Done!")
    assert updated is not None and updated.progress_status == "Completed"

    # Re-saving roadmap must preserve Completed progress
    resaved = store.save_roadmap_items("alice", "ws_1", roadmap, preserve_existing_progress=True)
    assert resaved[0].progress_status == "Completed"
    assert resaved[0].notes == "Done!"

    # Clearing alice must not affect bob
    store.clear_user_data("alice")
    assert store.load_latest_analysis("alice") is None
    assert store.load_latest_analysis("bob") is not None
