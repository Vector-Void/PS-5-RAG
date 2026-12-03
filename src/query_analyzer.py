import re
from typing import Dict, Any, List, Tuple, Optional
from src.terminology_extractor import TerminologyExtractor

class QueryAnalyzer:
    """
    Lightweight, deterministic NLP analyzer for Auto retrieval mode.
    Computes a 5-factor complexity score:
        C = 0.20*N + 0.20*R + 0.25*L + 0.15*D + 0.20*E
    Decides between FAST and HEAVY retrieval without costly LLM roundtrips,
    and evaluates retrieval quality to trigger single-step escalation when needed.
    """
    def __init__(
        self,
        terminology_extractor: Optional[TerminologyExtractor] = None,
        threshold: float = 0.55,
        weights: Optional[Dict[str, float]] = None
    ):
        self.extractor = terminology_extractor or TerminologyExtractor()
        self.threshold = threshold
        self.weights = weights or {
            "N": 0.20,  # Concept count
            "R": 0.20,  # Relationships between concepts
            "L": 0.25,  # Reasoning & analytical requirements
            "D": 0.15,  # Requested depth
            "E": 0.20   # Exact information requirements
        }

        # Regex patterns for relationships
        self.relationship_patterns = [
            r"\bcompare\b", r"\bcomparison\b", r"\bdifferentiate\b", r"\bdistinguish\b",
            r"\brelationship between\b", r"\brelation between\b", r"\bdifferences? between\b",
            r"\bsimilarities\b", r"\binterconnection\b", r"\bversus\b", r"\bvs\.?\b",
            r"\bhow does .* affect\b", r"\bcauses? and effects?\b"
        ]

        # Regex patterns for reasoning
        self.reasoning_patterns = [
            r"\bderive\b", r"\bderivation\b", r"\bprove\b", r"\bproof\b", r"\bcalculate\b",
            r"\banalyse\b", r"\banalyze\b", r"\bevaluate\b", r"\bworking principles?\b",
            r"\bmechanism of\b", r"\bexplain step by step\b", r"\bhow does .* work\b",
            r"\bwhy does\b", r"\bwhy is\b"
        ]

        # Regex patterns for requested depth
        self.depth_patterns = [
            r"\bin detail\b", r"\bstep by step\b", r"\bwith examples?\b", r"\bexplain thoroughly\b",
            r"\bthoroughly\b", r"\binclude all stages\b", r"\bwith derivation\b",
            r"\bcomprehensively\b", r"\belaborate\b", r"\bin-depth\b", r"\bcomplete overview\b"
        ]

        # Regex patterns for exact textbook references, named people, and formulas
        self.exact_patterns = [
            r"\bactivity\s+\d+(?:\.\d+)?\b",
            r"\bchapter\s+\d+\b",
            r"\bexercise\s+\d+(?:\.\d+)?\b",
            r"\bfigure\s+\d+(?:\.\d+)?\b",
            r"\btable\s+\d+(?:\.\d+)?\b",
            r"\bpage\s+\d+\b",
            r'"[^"]+"',  # Quoted phrases
            r"\b(?:joseph\s+)?priestley\b",
            r"\bfleming(?:'s)?\b",
            r"\bmendel(?:'s)?\b",
            r"\bohm(?:'s)?\b",
            r"\bnewton(?:'s)?\b",
            r"\blavoisier\b",
            r"\b\d+\s*(?:volts?|amperes?|watts?|ohms?|meters?|cm|kg|g)\b"  # Specific units/numbers
        ]

    def extract_exact_references(self, query: str) -> List[str]:
        """Extracts exact references like 'Activity 6.2' or 'Joseph Priestley' from query."""
        found = []
        for pat in self.exact_patterns:
            matches = re.findall(pat, query, re.IGNORECASE)
            for m in matches:
                found.append(m.strip().replace('"', ''))
        return list(set(found))

    def analyze(self, query: str) -> Dict[str, Any]:
        """
        Analyzes the query and calculates factors N, R, L, D, E and final score C.
        Returns a detailed report with selected mode and human-readable reason.
        """
        q = query.strip()
        q_lower = q.lower()

        # 1. Concept Detection (N)
        concepts = self.extractor.match_concepts_in_query(q)
        num_concepts = len(concepts)
        if num_concepts == 0:
            N = 0.1
        elif num_concepts == 1:
            N = 0.25
        elif num_concepts == 2:
            N = 0.65
        else:
            N = 1.0

        # 2. Relationship Detection (R)
        R = 0.0
        matched_relations = []
        for pat in self.relationship_patterns:
            if re.search(pat, q_lower):
                matched_relations.append(pat.replace(r"\b", "").replace(r"\.?", ""))
                R = 1.0
                break

        # 3. Reasoning Requirements (L)
        L = 0.0
        matched_reasoning = []
        for pat in self.reasoning_patterns:
            if re.search(pat, q_lower):
                matched_reasoning.append(pat.replace(r"\b", ""))
                L = 1.0
                break

        # 4. Requested Depth (D)
        D = 0.0
        matched_depth = []
        for pat in self.depth_patterns:
            if re.search(pat, q_lower):
                matched_depth.append(pat.replace(r"\b", ""))
                D = 1.0
                break

        # 5. Exact Information Requirements (E)
        exact_refs = self.extract_exact_references(q)
        if len(exact_refs) >= 2:
            E = 1.0
        elif len(exact_refs) == 1:
            E = 0.70
        else:
            E = 0.0

        # Calculate final complexity score C
        C = (
            self.weights["N"] * N +
            self.weights["R"] * R +
            self.weights["L"] * L +
            self.weights["D"] * D +
            self.weights["E"] * E
        )
        C = round(C, 4)

        # Mode Selection
        selected_mode = "heavy" if C >= self.threshold else "fast"

        # Construct clear reasoning explanation
        reasons = []
        if selected_mode == "heavy":
            if R > 0:
                reasons.append("multiple concepts and comparison/relationship analysis required")
            elif exact_refs:
                reasons.append(f"exact textbook/entity references detected ({', '.join(exact_refs)})")
            elif L > 0 and num_concepts > 1:
                reasons.append("analytical reasoning across multiple concepts required")
            elif D > 0:
                reasons.append("high answer depth and comprehensive explanation requested")
            else:
                reasons.append(f"high composite query complexity (score: {C:.2f} >= {self.threshold})")
            decision_reason = f"Auto selected Heavy — {reasons[0]}."
        else:
            if num_concepts <= 1 and not exact_refs:
                decision_reason = "Auto selected Fast — straightforward definition or factual question."
            else:
                decision_reason = f"Auto selected Fast — query complexity within standard threshold (score: {C:.2f} < {self.threshold})."

        return {
            "query": query,
            "selected_mode": selected_mode,
            "complexity_score": C,
            "threshold": self.threshold,
            "factors": {
                "N_concepts": round(N, 2),
                "R_relationships": round(R, 2),
                "L_reasoning": round(L, 2),
                "D_depth": round(D, 2),
                "E_exact": round(E, 2)
            },
            "concepts_detected": concepts,
            "exact_references": exact_refs,
            "reason": decision_reason
        }

    def evaluate_retrieval_quality(
        self,
        query: str,
        retrieved_chunks: List[Dict[str, Any]],
        exact_references: List[str]
    ) -> Tuple[bool, str]:
        """
        Evaluates the quality and completeness of an initial Fast retrieval.
        Returns:
            (is_sufficient: bool, explanation: str)
        Triggers escalation to Heavy if:
            1. Zero chunks were retrieved.
            2. Top similarity score is too weak (< 0.45).
            3. Exact textbook references (e.g., 'Activity 6.2') are absent from retrieved context.
        """
        if not retrieved_chunks:
            return False, "Initial Fast retrieval returned 0 matching chunks."

        # Check top similarity score
        top_sim = retrieved_chunks[0].get("similarity", 1.0)
        if top_sim is not None and top_sim < 0.40:
            return False, f"Initial Fast retrieval relevance is low (similarity {top_sim:.2f} < 0.40)."

        # Check if query required exact references that are missing from retrieved passages
        if exact_references:
            combined_text = " ".join([c.get("text", "") for c in retrieved_chunks]).lower()
            missing_refs = []
            for ref in exact_references:
                if ref.lower() not in combined_text:
                    missing_refs.append(ref)

            if missing_refs:
                return False, f"Initial retrieval lacked required exact reference: '{missing_refs[0]}'."

        return True, "Initial Fast retrieval provided adequate supporting context."

