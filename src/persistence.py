from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import get_config, get_safe_logger
from src.file_utils import sanitize_user_id
from src.models import (
    GapAnalysisReport,
    InterviewMode,
    InterviewQuestion,
    InterviewReport,
    InterviewTurn,
    JDProfile,
    PipelineBenchmark,
    ProgressStatus,
    ResumeProfile,
    RoadmapItem,
    ScoreBreakdown,
    SkillMatchResult,
)

logger = get_safe_logger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PersistenceStore:
    """SQLite persistence layer isolated by user_id and workspace_hash."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        cfg = get_config()
        self.db_path = Path(db_path) if db_path else cfg.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS analyses (
                    user_id TEXT NOT NULL,
                    workspace_hash TEXT NOT NULL,
                    role_title TEXT NOT NULL,
                    overall_score REAL NOT NULL,
                    resume_profile_json TEXT NOT NULL,
                    jd_profile_json TEXT NOT NULL,
                    skill_matches_json TEXT NOT NULL,
                    score_breakdown_json TEXT NOT NULL,
                    gap_report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, workspace_hash)
                );

                CREATE TABLE IF NOT EXISTS roadmap_items (
                    user_id TEXT NOT NULL,
                    workspace_hash TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    priority_rank INTEGER NOT NULL,
                    skill TEXT NOT NULL,
                    current_status TEXT NOT NULL,
                    progress_status TEXT NOT NULL,
                    item_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, workspace_hash, item_id)
                );

                CREATE TABLE IF NOT EXISTS interview_sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    workspace_hash TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    current_difficulty TEXT NOT NULL,
                    active_question_json TEXT,
                    final_report_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS interview_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    turn_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES interview_sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    traditional_json TEXT NOT NULL,
                    upgraded_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Analyses
    # ------------------------------------------------------------------
    def save_analysis(
        self,
        user_id: str,
        workspace_hash: str,
        resume_profile: ResumeProfile,
        jd_profile: JDProfile,
        skill_matches: List[SkillMatchResult],
        score_breakdown: ScoreBreakdown,
        gap_report: GapAnalysisReport,
    ) -> None:
        uid = sanitize_user_id(user_id)
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analyses (
                    user_id, workspace_hash, role_title, overall_score,
                    resume_profile_json, jd_profile_json, skill_matches_json,
                    score_breakdown_json, gap_report_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, workspace_hash) DO UPDATE SET
                    role_title = excluded.role_title,
                    overall_score = excluded.overall_score,
                    resume_profile_json = excluded.resume_profile_json,
                    jd_profile_json = excluded.jd_profile_json,
                    skill_matches_json = excluded.skill_matches_json,
                    score_breakdown_json = excluded.score_breakdown_json,
                    gap_report_json = excluded.gap_report_json,
                    updated_at = excluded.updated_at
                """,
                (
                    uid,
                    workspace_hash,
                    jd_profile.role_title,
                    score_breakdown.overall_score,
                    resume_profile.model_dump_json(),
                    jd_profile.model_dump_json(),
                    json.dumps([m.model_dump() for m in skill_matches]),
                    score_breakdown.model_dump_json(),
                    gap_report.model_dump_json(),
                    now,
                    now,
                ),
            )
        logger.info("Saved analysis for user=%s workspace=%s", uid, workspace_hash[:8])

    def load_latest_analysis(
        self, user_id: str, workspace_hash: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            if workspace_hash:
                row = conn.execute(
                    "SELECT * FROM analyses WHERE user_id = ? AND workspace_hash = ?",
                    (uid, workspace_hash),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM analyses WHERE user_id = ? ORDER BY updated_at DESC LIMIT 1",
                    (uid,),
                ).fetchone()

        if not row:
            return None

        return {
            "user_id": row["user_id"],
            "workspace_hash": row["workspace_hash"],
            "role_title": row["role_title"],
            "overall_score": row["overall_score"],
            "resume_profile": ResumeProfile.model_validate_json(row["resume_profile_json"]),
            "jd_profile": JDProfile.model_validate_json(row["jd_profile_json"]),
            "skill_matches": [
                SkillMatchResult.model_validate(item)
                for item in json.loads(row["skill_matches_json"])
            ],
            "score_breakdown": ScoreBreakdown.model_validate_json(row["score_breakdown_json"]),
            "gap_report": GapAnalysisReport.model_validate_json(row["gap_report_json"]),
            "updated_at": row["updated_at"],
        }

    def list_user_analyses(self, user_id: str) -> List[Dict[str, Any]]:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT workspace_hash, role_title, overall_score, updated_at
                FROM analyses WHERE user_id = ?
                ORDER BY updated_at DESC
                """,
                (uid,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Roadmap
    # ------------------------------------------------------------------
    def save_roadmap_items(
        self,
        user_id: str,
        workspace_hash: str,
        items: List[RoadmapItem],
        preserve_existing_progress: bool = True,
    ) -> List[RoadmapItem]:
        uid = sanitize_user_id(user_id)
        now = _utc_now()
        existing_by_skill: Dict[str, tuple[ProgressStatus, str]] = {}

        if preserve_existing_progress:
            for existing in self.load_roadmap_items(uid, workspace_hash):
                existing_by_skill[existing.skill.lower()] = (
                    existing.progress_status,
                    existing.notes,
                )

        merged: List[RoadmapItem] = []
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM roadmap_items WHERE user_id = ? AND workspace_hash = ?",
                (uid, workspace_hash),
            )
            for item in items:
                if preserve_existing_progress and item.skill.lower() in existing_by_skill:
                    prev_status, prev_notes = existing_by_skill[item.skill.lower()]
                    item = item.model_copy(
                        update={"progress_status": prev_status, "notes": prev_notes}
                    )
                merged.append(item)
                conn.execute(
                    """
                    INSERT INTO roadmap_items (
                        user_id, workspace_hash, item_id, priority_rank,
                        skill, current_status, progress_status, item_json, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uid,
                        workspace_hash,
                        item.item_id,
                        item.priority_rank,
                        item.skill,
                        item.current_status,
                        item.progress_status,
                        item.model_dump_json(),
                        now,
                    ),
                )
        return merged

    def load_roadmap_items(self, user_id: str, workspace_hash: str) -> List[RoadmapItem]:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT item_json FROM roadmap_items
                WHERE user_id = ? AND workspace_hash = ?
                ORDER BY priority_rank ASC
                """,
                (uid, workspace_hash),
            ).fetchall()
        return [RoadmapItem.model_validate_json(r["item_json"]) for r in rows]

    def update_roadmap_progress(
        self,
        user_id: str,
        workspace_hash: str,
        item_id: str,
        progress_status: ProgressStatus,
        notes: Optional[str] = None,
    ) -> Optional[RoadmapItem]:
        uid = sanitize_user_id(user_id)
        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT item_json FROM roadmap_items
                WHERE user_id = ? AND workspace_hash = ? AND item_id = ?
                """,
                (uid, workspace_hash, item_id),
            ).fetchone()
            if not row:
                return None

            item = RoadmapItem.model_validate_json(row["item_json"])
            updates: Dict[str, Any] = {"progress_status": progress_status}
            if notes is not None:
                updates["notes"] = notes
            updated = item.model_copy(update=updates)

            conn.execute(
                """
                UPDATE roadmap_items
                SET progress_status = ?, item_json = ?, updated_at = ?
                WHERE user_id = ? AND workspace_hash = ? AND item_id = ?
                """,
                (progress_status, updated.model_dump_json(), now, uid, workspace_hash, item_id),
            )
        return updated

    # ------------------------------------------------------------------
    # Mock Interview
    # ------------------------------------------------------------------
    def create_interview_session(
        self,
        session_id: str,
        user_id: str,
        workspace_hash: str,
        mode: InterviewMode,
        difficulty: str,
        first_question: InterviewQuestion,
    ) -> None:
        uid = sanitize_user_id(user_id)
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO interview_sessions (
                    session_id, user_id, workspace_hash, mode,
                    current_difficulty, active_question_json, final_report_json,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    session_id,
                    uid,
                    workspace_hash,
                    mode,
                    difficulty,
                    first_question.model_dump_json(),
                    now,
                    now,
                ),
            )

    def save_interview_turn(
        self,
        session_id: str,
        turn: InterviewTurn,
        next_difficulty: str,
        next_question: Optional[InterviewQuestion],
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO interview_turns (session_id, turn_index, turn_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, turn.turn_index, turn.model_dump_json(), now),
            )
            conn.execute(
                """
                UPDATE interview_sessions
                SET current_difficulty = ?, active_question_json = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (
                    next_difficulty,
                    next_question.model_dump_json() if next_question else None,
                    now,
                    session_id,
                ),
            )

    def save_interview_report(self, session_id: str, report: InterviewReport) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE interview_sessions
                SET final_report_json = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (report.model_dump_json(), now, session_id),
            )

    def load_interview_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            sess = conn.execute(
                "SELECT * FROM interview_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if not sess:
                return None
            turns = conn.execute(
                "SELECT turn_json FROM interview_turns WHERE session_id = ? ORDER BY turn_index ASC",
                (session_id,),
            ).fetchall()

        return {
            "session_id": sess["session_id"],
            "user_id": sess["user_id"],
            "workspace_hash": sess["workspace_hash"],
            "mode": sess["mode"],
            "current_difficulty": sess["current_difficulty"],
            "active_question": (
                InterviewQuestion.model_validate_json(sess["active_question_json"])
                if sess["active_question_json"]
                else None
            ),
            "final_report": (
                InterviewReport.model_validate_json(sess["final_report_json"])
                if sess["final_report_json"]
                else None
            ),
            "turns": [InterviewTurn.model_validate_json(t["turn_json"]) for t in turns],
            "created_at": sess["created_at"],
            "updated_at": sess["updated_at"],
        }

    def list_interview_sessions(
        self, user_id: str, workspace_hash: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            if workspace_hash:
                rows = conn.execute(
                    """
                    SELECT s.session_id, s.mode, s.current_difficulty, s.updated_at,
                           COUNT(t.id) AS turns_count, s.final_report_json IS NOT NULL AS has_report
                    FROM interview_sessions s
                    LEFT JOIN interview_turns t ON s.session_id = t.session_id
                    WHERE s.user_id = ? AND s.workspace_hash = ?
                    GROUP BY s.session_id
                    ORDER BY s.updated_at DESC
                    """,
                    (uid, workspace_hash),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.session_id, s.mode, s.current_difficulty, s.updated_at,
                           COUNT(t.id) AS turns_count, s.final_report_json IS NOT NULL AS has_report
                    FROM interview_sessions s
                    LEFT JOIN interview_turns t ON s.session_id = t.session_id
                    WHERE s.user_id = ?
                    GROUP BY s.session_id
                    ORDER BY s.updated_at DESC
                    """,
                    (uid,),
                ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Evaluation runs
    # ------------------------------------------------------------------
    def save_eval_run(
        self,
        run_id: str,
        user_id: str,
        traditional: PipelineBenchmark,
        upgraded: PipelineBenchmark,
    ) -> None:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (run_id, user_id, traditional_json, upgraded_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    uid,
                    traditional.model_dump_json(),
                    upgraded.model_dump_json(),
                    _utc_now(),
                ),
            )

    def load_latest_eval_run(self, user_id: str) -> Optional[Dict[str, Any]]:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM eval_runs WHERE user_id = ? ORDER BY created_at DESC LIMIT 1",
                (uid,),
            ).fetchone()
        if not row:
            return None
        return {
            "run_id": row["run_id"],
            "traditional": PipelineBenchmark.model_validate_json(row["traditional_json"]),
            "upgraded": PipelineBenchmark.model_validate_json(row["upgraded_json"]),
            "created_at": row["created_at"],
        }

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def clear_user_data(self, user_id: str) -> None:
        uid = sanitize_user_id(user_id)
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM interview_turns WHERE session_id IN "
                "(SELECT session_id FROM interview_sessions WHERE user_id = ?)",
                (uid,),
            )
            conn.execute("DELETE FROM interview_sessions WHERE user_id = ?", (uid,))
            conn.execute("DELETE FROM roadmap_items WHERE user_id = ?", (uid,))
            conn.execute("DELETE FROM analyses WHERE user_id = ?", (uid,))
            conn.execute("DELETE FROM eval_runs WHERE user_id = ?", (uid,))
        logger.info("Cleared persisted records for user=%s", uid)
