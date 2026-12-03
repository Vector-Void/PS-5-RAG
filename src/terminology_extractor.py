import re
import os
import json
from pathlib import Path
from typing import List, Set, Dict, Any, Optional

class TerminologyExtractor:
    """
    Extracts key scientific concepts, textbook activity references, and named entities
    from ingested documents and queries.
    Utilizes KeyBERT (via SentenceTransformers) and spaCy/regex entity patterns.
    Caches extracted terminology to avoid redundant processing on server startup.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", cache_path: Optional[str] = None):
        self.model_name = model_name
        self.cache_path = Path(cache_path) if cache_path else Path("data/terminology_cache.json")
        self._keybert_model = None
        self._nlp = None
        self.known_terms: Set[str] = set()
        self.known_entities: Set[str] = set()
        self.known_activities: Set[str] = set()

        self._load_cache()

    def _load_cache(self):
        """Loads cached extracted terminology if available."""
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.known_terms = set(data.get("terms", []))
                    self.known_entities = set(data.get("entities", []))
                    self.known_activities = set(data.get("activities", []))
                print(f"[TerminologyExtractor] Loaded {len(self.known_terms)} terms from cache.")
            except Exception as e:
                print(f"[TerminologyExtractor] Notice loading cache: {e}")

    def _save_cache(self):
        """Saves extracted terms to disk cache."""
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump({
                    "terms": sorted(list(self.known_terms)),
                    "entities": sorted(list(self.known_entities)),
                    "activities": sorted(list(self.known_activities))
                }, f, indent=2)
        except Exception:
            pass

    @property
    def keybert(self):
        """Lazy load KeyBERT model."""
        if self._keybert_model is None:
            try:
                from keybert import KeyBERT
                print(f"[TerminologyExtractor] Initializing KeyBERT with '{self.model_name}'...")
                self._keybert_model = KeyBERT(model=self.model_name)
            except Exception as err:
                print(f"[TerminologyExtractor] KeyBERT initialization notice: {err}")
                self._keybert_model = None
        return self._keybert_model

    @property
    def nlp(self):
        """Lazy load spaCy if available."""
        if self._nlp is None:
            try:
                import spacy
                self._nlp = spacy.load("en_core_web_sm")
            except Exception:
                self._nlp = None
        return self._nlp

    def extract_from_chunks(self, chunks: List[Any], top_n_per_chunk: int = 3) -> Dict[str, Any]:
        """
        Extracts terminology and entities during document ingestion.
        Runs KeyBERT on chunks and accumulates vocabulary.
        """
        extracted_terms = set()
        extracted_entities = set()
        extracted_activities = set()

        # Regex for activities (e.g. Activity 6.2, Activity 1.1)
        activity_pattern = re.compile(r"\bactivity\s+\d+(?:\.\d+)?\b", re.IGNORECASE)

        # Regex for textbook chapters and exercises
        chapter_pattern = re.compile(r"\bchapter\s+\d+\b", re.IGNORECASE)

        # Regex for capitalized scientific concepts or compounds (e.g., Photosynthesis, Hydrochloric Acid)
        concept_pattern = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")

        for chunk in chunks:
            text = chunk.page_content if hasattr(chunk, "page_content") else chunk.get("text", "")
            if not text:
                continue

            # 1. Activity & Chapter references
            for act in activity_pattern.findall(text):
                cleaned_act = act.title()
                extracted_activities.add(cleaned_act)
                self.known_activities.add(cleaned_act)

            for ch in chapter_pattern.findall(text):
                extracted_activities.add(ch.title())

            # 2. KeyBERT keyphrase extraction
            if self.keybert:
                try:
                    # Extract 1-word and 2-word keyphrases
                    kw = self.keybert.extract_keywords(
                        text,
                        keyphrase_ngram_range=(1, 2),
                        stop_words="english",
                        top_n=top_n_per_chunk
                    )
                    for phrase, score in kw:
                        if score > 0.35 and len(phrase) > 3:
                            extracted_terms.add(phrase.lower())
                            self.known_terms.add(phrase.lower())
                except Exception:
                    pass

            # 3. spaCy or regex entity detection
            if self.nlp:
                try:
                    doc = self.nlp(text[:1000])
                    for ent in doc.ents:
                        if ent.label_ in ["PERSON", "ORG", "GPE", "PRODUCT", "LAW"]:
                            extracted_entities.add(ent.text)
                            self.known_entities.add(ent.text)
                except Exception:
                    pass
            else:
                # Fallback to regex capitalized terms
                matches = concept_pattern.findall(text)
                for m in matches:
                    if len(m) > 4 and m.lower() not in ["the", "this", "that", "these", "those", "document"]:
                        extracted_entities.add(m)
                        self.known_entities.add(m)

        print(f"[TerminologyExtractor] Extracted {len(extracted_terms)} keyphrases, {len(extracted_entities)} entities, {len(extracted_activities)} activities.")
        self._save_cache()
        return {
            "keyphrases": sorted(list(extracted_terms)),
            "entities": sorted(list(extracted_entities)),
            "activities": sorted(list(extracted_activities))
        }

    def match_concepts_in_query(self, query: str) -> List[str]:
        """Identifies known concepts and technical terms in a user query."""
        q_lower = query.lower()
        matched = []

        # Check in stored vocabulary (allow optional plural 's')
        for term in self.known_terms:
            pattern = rf"\b{re.escape(term)}(?:s|es)?\b"
            if re.search(pattern, q_lower):
                matched.append(term)

        # Standard domain concepts for Class 10 Science
        standard_concepts = [
            "photosynthesis", "electromagnetic induction", "magnetic field", "oxidation",
            "displacement reaction", "reduction", "heredity", "electric current",
            "voltage", "resistance", "electric motor", "electric generator", "respiration",
            "refraction", "reflection", "neutralisation", "chlorophyll", "stomata",
            "ohm's law", "fleming's left hand rule", "right hand thumb rule", "solenoid"
        ]
        for term in standard_concepts:
            pattern = rf"\b{re.escape(term)}(?:s|es)?\b"
            if re.search(pattern, q_lower) and term not in matched:
                matched.append(term)

        return matched

