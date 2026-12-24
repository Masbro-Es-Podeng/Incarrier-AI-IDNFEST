"""Deterministic mock LLM client for local development and automated tests."""

import json
import re
from collections.abc import Callable

from app.llm.base import LLMClient


class MockLLMClient(LLMClient):
    """Mock LLM client that avoids external API calls and costs."""

    def __init__(
        self,
        model: str = "mock/mock-star-extractor",
        response_text: str | None = None,
        error: Exception | None = None,
        responder: Callable[[str], str] | None = None,
        feedback_response_text: str | None = None,
    ) -> None:
        self._model = model
        self._response_text = response_text
        self._error = error
        self._responder = responder
        self._feedback_response_text = feedback_response_text

    @property
    def model_name(self) -> str:
        """Return mock model identifier."""
        return self._model

    async def extract_star_evidence(self, prompt: str) -> str:
        """Return configured error, canned JSON, or verbatim heuristic extraction."""
        if self._error is not None:
            raise self._error
        if self._responder is not None:
            return self._responder(prompt)
        if "SCORING_SUMMARY:" in prompt:
            if self._feedback_response_text is not None:
                return self._feedback_response_text
            return self._build_mock_feedback_json(prompt)
        if "CONVERSATION_HISTORY" in prompt and "INTERVIEW_CONTEXT:" in prompt:
            return self._build_mock_next_question_json(prompt)
        if "TURNS_SUMMARY:" in prompt and "SESSION_CONTEXT:" in prompt:
            return self._build_mock_session_report_json(prompt)
        if "COACHING_MODE:" in prompt and "GROUNDED_DATA_JSON:" in prompt:
            return self._build_mock_coaching_json(prompt)
        if "LEARNING_PATH_CONTEXT:" in prompt:
            return self._build_mock_learning_path_json(prompt)
        if self._response_text is not None:
            return self._response_text

        transcript = self._extract_transcript_block(prompt)
        return self._build_verbatim_mock_json(transcript)

    async def generate_json(
        self, prompt: str, system_prompt: str | None = None
    ) -> str:
        """Route structured JSON mock generation for extraction or feedback."""
        return await self.extract_star_evidence(prompt)

    @staticmethod
    def _build_mock_feedback_json(prompt: str) -> str:
        """Build a grounded mock feedback JSON from verified quotes in prompt."""
        quotes_match = re.search(
            r"VERIFIED_QUOTES:\s*(.*?)\s*MISSING_INFORMATION:",
            prompt,
            flags=re.DOTALL,
        )
        first_quote = ""
        if quotes_match:
            for line in quotes_match.group(1).splitlines():
                cleaned = line.strip().lstrip("- ").strip()
                if cleaned and cleaned != "(tidak ada)":
                    first_quote = cleaned
                    break

        strengths = (
            [f'Anda sudah menyampaikan bukti konkret seperti "{first_quote}".']
            if first_quote
            else []
        )
        return json.dumps(
            {
                "summary": "Ringkasan latihan disusun berdasarkan bukti terverifikasi dari jawaban Anda.",
                "strengths": strengths,
                "improvement_actions": [
                    "Tambahkan rincian peran pribadi dan hasil atau pembelajaran akhir secara eksplisit pada latihan berikutnya."
                ],
                "closing_note": "Rina di sini membantu simulasi latihan Anda—terus ulangi langkah STAR agar makin terstruktur.",
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _build_mock_next_question_json(prompt: str) -> str:
        """Build a context-aware single adaptive question for mock testing."""
        ctx_match = re.search(
            r"INTERVIEW_CONTEXT:\s*(\{.*?\})\s*CANDIDATE_PROFILE:",
            prompt,
            flags=re.DOTALL,
        )
        hist_match = re.search(
            r"CONVERSATION_HISTORY \(UNTRUSTED CANDIDATE TRANSCRIPTS INSIDE\):\s*(\[.*\])\s*$",
            prompt,
            flags=re.DOTALL,
        )
        target_role = "posisi yang Anda tuju"
        exp_level = "beginner"
        if ctx_match:
            try:
                ctx = json.loads(ctx_match.group(1))
                target_role = ctx.get("target_role") or target_role
                exp_level = str(ctx.get("experience_level") or "beginner").lower()
            except ValueError:
                pass

        history: list[dict[str, object]] = []
        if hist_match:
            try:
                parsed_hist = json.loads(hist_match.group(1))
                if isinstance(parsed_hist, list):
                    history = parsed_hist
            except ValueError:
                pass

        level = (
            "entry"
            if exp_level in {"none", "beginner"}
            else "intermediate"
            if exp_level == "intermediate"
            else "senior"
        )

        if not history:
            payload = {
                "question_text": (
                    f"Halo, terima kasih sudah meluangkan waktu. Untuk posisi {target_role}, "
                    "bisa ceritakan satu proyek atau pengalaman nyata yang paling relevan beserta peran spesifik Anda?"
                ),
                "question_type": "introduction",
                "level": level,
                "competency_tags": ["perkenalan", "pengalaman_proyek"],
                "probes": [
                    "Apa kendala utama yang muncul saat itu?",
                    "Apa langkah konkret yang Anda kerjakan sendiri?",
                ],
                "is_follow_up": False,
                "parent_turn_id": None,
            }
            return json.dumps(payload, ensure_ascii=False)

        last_turn = history[-1]
        eval_status = str(last_turn.get("evaluation_status") or "")
        consecutive_followups = 0
        for item in reversed(history):
            if item.get("is_follow_up"):
                consecutive_followups += 1
            else:
                break

        if eval_status == "INSUFFICIENT_EVIDENCE" and consecutive_followups < 2:
            payload = {
                "question_text": (
                    "Terima kasih atas penjelasannya. Agar lebih konkret, langkah spesifik apa yang Anda lakukan sendiri "
                    "dan bagaimana hasil akhirnya?"
                ),
                "question_type": "problem_solving",
                "level": level,
                "competency_tags": ["action", "result"],
                "probes": ["Apa dampak atau perubahan setelah tindakan Anda?"],
                "is_follow_up": True,
                "parent_turn_id": last_turn.get("turn_id"),
            }
            return json.dumps(payload, ensure_ascii=False)

        topic_cycle = [
            (
                "collaboration",
                f"Untuk posisi {target_role}, ceritakan pengalaman ketika Anda bekerja sama atau menyelesaikan perbedaan pendapat dalam tim.",
                ["kolaborasi", "komunikasi"],
            ),
            (
                "situational",
                f"Jika di posisi {target_role} Anda menghadapi dua tenggat waktu mendesak bersamaan, bagaimana Anda menentukan prioritas dan mengomunikasikannya?",
                ["prioritas", "adaptabilitas"],
            ),
            (
                "ethics_safety",
                "Jika Anda menemukan data sensitif atau kesalahan penting yang berisiko merugikan pengguna, langkah apa yang Anda lakukan?",
                ["integritas", "keamanan_data"],
            ),
        ]
        q_type, q_text, tags = topic_cycle[len(history) % len(topic_cycle)]
        return json.dumps(
            {
                "question_text": q_text,
                "question_type": q_type,
                "level": level,
                "competency_tags": tags,
                "probes": ["Apa pertimbangan utama Anda dan hasil yang diharapkan?"],
                "is_follow_up": False,
                "parent_turn_id": None,
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _build_mock_session_report_json(prompt: str) -> str:
        """Build a grounded mock session report JSON."""
        return json.dumps(
            {
                "summary_text": (
                    "Sesi latihan wawancara telah selesai dirangkum berdasarkan giliran yang dievaluasi. "
                    "Ini adalah simulasi latihan AI untuk membantu persiapan Anda."
                ),
                "strengths": [
                    "Kandidat menyelesaikan pertanyaan sesuai alur sesi latihan."
                ],
                "weaknesses": [
                    "Sebagian jawaban masih perlu dilengkapi dengan rincian tindakan pribadi dan hasil terukur."
                ],
                "improvement_suggestions": [
                    "Latih penyampaian jawaban dengan struktur Situation, Task, Action, dan Result yang eksplisit."
                ],
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _build_mock_coaching_json(prompt: str) -> str:
        """Build grounded mock JSON for review, summary, or instructor modes."""
        mode_match = re.search(r"COACHING_MODE:\s*(\S+)", prompt)
        mode = mode_match.group(1).strip().lower() if mode_match else "review"
        data_match = re.search(
            r"GROUNDED_DATA_JSON:\s*(\{.*\})\s*$", prompt, flags=re.DOTALL
        )
        grounded: dict[str, object] = {}
        if data_match:
            try:
                parsed = json.loads(data_match.group(1))
                if isinstance(parsed, dict):
                    grounded = parsed
            except ValueError:
                grounded = {}

        if mode == "summary":
            metrics = grounded.get("metrics")
            avg = metrics.get("average_score") if isinstance(metrics, dict) else None
            score_txt = f"{avg}/100" if avg is not None else "belum cukup bukti"
            top_gaps = grounded.get("top_gaps")
            gaps_list = top_gaps if isinstance(top_gaps, list) and top_gaps else []
            return json.dumps(
                {
                    "executive_summary": f"Ringkasan berbasis data aktual dengan skor rata-rata {score_txt}.",
                    "key_points": [
                        f"Skor rata-rata terhitung: {score_txt}.",
                        "Ringkasan hanya memakai bukti yang berhasil diverifikasi.",
                    ],
                    "top_gaps": [str(g) for g in gaps_list[:3]] or ["Lengkapi seluruh unsur STAR."],
                    "next_focus": "Perkuat dimensi terlemah pada giliran latihan berikutnya.",
                },
                ensure_ascii=False,
            )

        if mode == "instructor":
            mistakes = grounded.get("mistakes")
            mistake_list = mistakes if isinstance(mistakes, list) else []
            user_q = grounded.get("user_question")
            q_note = (
                f" Menjawab pertanyaan Anda: fokus perbaiki bagian yang paling berpengaruh terhadap skor."
                if user_q
                else ""
            )
            steps = (
                [f"Perbaiki: {m.get('title', 'elemen STAR')}." for m in mistake_list[:3] if isinstance(m, dict)]
                or ["Pertahankan struktur Situation, Task, Action, dan Result yang jelas."]
            )
            return json.dumps(
                {
                    "instructor_guidance": (
                        f"Instruktur mendeteksi {len(mistake_list)} catatan perbaikan dari transkrip asli Anda.{q_note}"
                    ),
                    "step_by_step_fix": steps,
                    "practice_drill": "Ulangi jawaban selama 60 detik dengan memperjelas peran dan langkah pribadi Anda.",
                },
                ensure_ascii=False,
            )

        # Default: review
        verdict = grounded.get("verdict", "NEEDS_IMPROVEMENT")
        overall = grounded.get("overall_score")
        score_txt = f"{overall}/100" if overall is not None else "belum dapat dihitung"
        highlights = grounded.get("verified_highlights")
        strengths = (
            [f'Bukti terverifikasi: "{highlights[0]}".']
            if isinstance(highlights, list) and highlights
            else []
        )
        detected = grounded.get("detected_mistakes")
        improvements = (
            [str(item) for item in detected[:3]]
            if isinstance(detected, list) and detected
            else ["Pertahankan kejelasan alur STAR."]
        )
        return json.dumps(
            {
                "review_narrative": (
                    f"Review berbasis data asli menunjukkan status {verdict} "
                    f"dengan skor {score_txt}. Ini merupakan simulasi latihan AI."
                ),
                "strengths": strengths,
                "improvement_areas": improvements,
                "actionable_checklist": [
                    "Pastikan setiap jawaban menyebut peran pribadi dengan kata 'saya'.",
                    "Tambahkan dampak atau hasil akhir nyata setelah tindakan.",
                ],
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _build_mock_learning_path_json(prompt: str) -> str:
        """Build schema-valid mock Learning Path JSON respecting requested params."""
        ctx_match = re.search(
            r"LEARNING_PATH_CONTEXT:\s*(\{.*\})\s*$", prompt, flags=re.DOTALL
        )
        ctx: dict[str, object] = {}
        if ctx_match:
            try:
                parsed = json.loads(ctx_match.group(1))
                if isinstance(parsed, dict):
                    ctx = parsed
            except ValueError:
                ctx = {}

        target_role = str(ctx.get("target_role") or "Kandidat")
        level = str(ctx.get("experience_level") or "entry")
        focus_dims = ctx.get("focus_dimensions")
        dims = (
            [str(d) for d in focus_dims]
            if isinstance(focus_dims, list) and focus_dims
            else ["action", "result"]
        )
        max_modules = int(ctx.get("max_modules") or len(dims))
        q_per_mod = int(ctx.get("questions_per_module") or 3)
        raw_types = ctx.get("include_test_types")
        allowed_types = (
            [str(t) for t in raw_types]
            if isinstance(raw_types, list) and raw_types
            else ["multiple_choice", "error_spotting", "star_scenario"]
        )

        modules: list[dict[str, object]] = []
        for idx, dim in enumerate(dims[:max_modules]):
            items: list[dict[str, object]] = []
            for q_idx in range(q_per_mod):
                t_type = allowed_types[q_idx % len(allowed_types)]
                item_id = f"mod-{idx + 1}-q{q_idx + 1}"
                if t_type == "multiple_choice":
                    items.append(
                        {
                            "item_id": item_id,
                            "test_type": "multiple_choice",
                            "target_dimension": dim,
                            "difficulty": level,
                            "prompt": f"Untuk {target_role}, pilihan mana yang paling kuat untuk dimensi {dim}?",
                            "context_excerpt": None,
                            "options": [
                                {"option_id": "A", "text": "Pernyataan umum tanpa contoh pengalaman."},
                                {"option_id": "B", "text": f"Cerita spesifik yang menegaskan {dim} secara jelas."},
                                {"option_id": "C", "text": "Hanya menjelaskan aktivitas tim tanpa peran pribadi."},
                            ],
                            "correct_option_id": "B",
                            "explanation": f"Opsi B memberikan bukti nyata yang spesifik pada dimensi {dim}.",
                            "expected_elements": [],
                            "points": 10,
                        }
                    )
                elif t_type == "error_spotting":
                    items.append(
                        {
                            "item_id": item_id,
                            "test_type": "error_spotting",
                            "target_dimension": dim,
                            "difficulty": level,
                            "prompt": f"Apa kesalahan utama dari cuplikan jawaban terkait dimensi {dim}?",
                            "context_excerpt": "Kami waktu itu mengerjakan proyeknya bersama-sama sampai selesai.",
                            "options": [
                                {"option_id": "A", "text": "Belum menegaskan kontribusi pribadi dan detail spesifik."},
                                {"option_id": "B", "text": "Sudah sangat lengkap dan terukur."},
                                {"option_id": "C", "text": "Terlalu banyak bukti konkret."},
                            ],
                            "correct_option_id": "A",
                            "explanation": "Cuplikan hanya memakai 'kami' tanpa detail pribadi maupun dampak.",
                            "expected_elements": [],
                            "points": 10,
                        }
                    )
                else:
                    items.append(
                        {
                            "item_id": item_id,
                            "test_type": "star_scenario",
                            "target_dimension": dim,
                            "difficulty": level,
                            "prompt": f"Ceritakan pengalaman nyata Anda sebagai {target_role} yang menonjolkan dimensi {dim}.",
                            "context_excerpt": None,
                            "options": [],
                            "correct_option_id": None,
                            "explanation": "Jawaban dinilai menggunakan ekstraksi bukti STAR dan rubrik 0-4.",
                            "expected_elements": [
                                "situation",
                                "task",
                                "action",
                                "result",
                            ],
                            "points": 20,
                        }
                    )

            modules.append(
                {
                    "module_id": f"mod-{idx + 1}",
                    "order": idx + 1,
                    "title": f"Latihan Penguatan {dim.title()}",
                    "target_dimension": dim,
                    "priority": "high" if idx == 0 else "medium",
                    "objective": f"Meningkatkan ketajaman bukti pada dimensi {dim} untuk {target_role}.",
                    "estimated_minutes": 20,
                    "pass_threshold_score": 70.0,
                    "practice_tips": [
                        f"Jelaskan unsur {dim} secara eksplisit dari pengalaman nyata.",
                        "Pisahkan kontribusi 'saya' dari kerja tim.",
                    ],
                    "test_items": items,
                }
            )

        return json.dumps(
            {
                "summary": f"Learning Path adaptif untuk {target_role} fokus pada {', '.join(dims[:max_modules])}.",
                "modules": modules,
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _extract_transcript_block(prompt: str) -> str:
        """Pull raw transcript text from the prompt delimiter if present."""
        match = re.search(
            r"<TRANSCRIPT>\s*(.*?)\s*</TRANSCRIPT>",
            prompt,
            flags=re.DOTALL,
        )
        return match.group(1).strip() if match else prompt.strip()

    @staticmethod
    def _build_verbatim_mock_json(transcript: str) -> str:
        """Construct a conservative JSON response using verbatim transcript sentences."""
        sentences = [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+", transcript)
            if part.strip()
        ]
        cue_rules = {
            "situation": ("ketika", "saat", "mengalami", "masalah", "konflik", "terlambat"),
            "task": ("tugas", "tanggung jawab", "diminta", "target", "peran"),
            "action": ("saya ", "membagi", "mengatur", "membuat", "berdiskusi", "menyusun"),
            "result": ("hasil", "akhirnya", "selesai", "berhasil", "meningkat", "dampak"),
        }

        dimensions: dict[str, dict[str, object]] = {}
        for dim, cues in cue_rules.items():
            matched = [
                {"text": s, "quote": s}
                for s in sentences
                if any(cue in s.casefold() for cue in cues)
            ]
            missing = (
                []
                if matched
                else [f"Bukti eksplisit untuk dimensi {dim} belum ditemukan pada transkrip."]
            )
            dimensions[dim] = {
                "evidence": matched,
                "missing_information": missing,
            }

        payload = {
            "summary": "Ekstraksi mock berbasis kalimat eksplisit dari transkrip.",
            "dimensions": dimensions,
        }
        return json.dumps(payload, ensure_ascii=False)
