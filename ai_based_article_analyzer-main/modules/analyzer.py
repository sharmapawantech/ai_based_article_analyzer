"""
AI Article Analyzer - Core NLP Analysis Module

This module provides comprehensive article analysis including:
- Topic classification (zero-shot with BART-MNLI)
- Sentiment analysis (DistilBERT)
- Article quality scoring (multi-dimensional)
- Readability analysis (Flesch-Kincaid)
- Keyword extraction
- Article summarization
- Topic consistency measurement
"""

import re
import logging
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter

import nltk
from transformers import pipeline

# Download required NLTK data
for resource in ["punkt", "stopwords", "averaged_perceptron_tagger"]:
    try:
        if resource == "punkt":
            nltk.data.find("tokenizers/punkt")
        elif resource == "stopwords":
            nltk.data.find("corpora/stopwords")
        else:
            nltk.data.find("taggers/averaged_perceptron_tagger")
    except LookupError:
        nltk.download(resource, quiet=True)

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.tag import pos_tag

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Topic labels for zero-shot classification
TOPIC_LABELS = {
    "Artificial Intelligence": "This article is about artificial intelligence and machine learning technology.",
    "Healthcare": "This article discusses healthcare and medical systems.",
    "Finance": "This article focuses on financial markets and economic activity.",
    "Politics": "This article discusses government policy and political issues.",
    "Education": "This article is about education systems and learning institutions.",
    "Sports": "This article is about sports, athletics, and competitions.",
    "Environment": "This article is about climate change, environment, and sustainability.",
    "Technology": "This article is about consumer technology, software, and digital innovation.",
    "Science": "This article is about scientific research and discoveries.",
    "Entertainment": "This article covers entertainment, media, film, and pop culture.",
}

# English stopwords for keyword extraction
STOP_WORDS = set(stopwords.words("english"))


class ArticleAnalyzer:
    """
    Comprehensive article analyzer using multiple NLP models.
    
    Models used:
    - facebook/bart-large-mnli: Zero-shot topic classification
    - distilbert-base-uncased-finetuned-sst-2-english: Sentiment analysis
    """
    
    # Maximum text length for different operations
    MAX_TOPIC_TEXT = 3000
    MAX_SENTIMENT_TEXT = 2000
    MAX_SUMMARY_TEXT = 3000
    MAX_PARAGRAPHS = 8
    
    def __init__(self):
        """Initialize the analyzer with required NLP models."""
        logger.info("Loading topic classification model (BART-MNLI)...")
        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=-1,  # CPU
        )
        logger.info("Loading sentiment analysis model (DistilBERT)...")
        self.sentiment_analyzer = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=-1,  # CPU
        )
        logger.info("Models loaded successfully.")
    
    def analyze(self, text: str) -> Dict[str, Any]:
        """
        Perform comprehensive article analysis.
        
        Args:
            text: Article text to analyze
            
        Returns:
            Dictionary containing all analysis results
        """
        if not text or not text.strip():
            raise ValueError("No text provided for analysis")
        
        # Clean and prepare text
        text = self._clean_text(text)
        
        # Basic text statistics
        sentences = sent_tokenize(text)
        words = word_tokenize(text)
        sentence_count = len(sentences)
        word_count = len(words)
        
        # Paragraphs for topic consistency
        paragraphs = self._extract_paragraphs(text)
        
        # --- Topic Classification ---
        topic_result = self._classify_topics(text)
        
        # --- Sentiment Analysis ---
        sentiment_result = self._analyze_sentiment(text)
        
        # --- Topic Consistency ---
        topic_consistency = self._measure_topic_consistency(paragraphs, topic_result["primary_topic"])
        
        # --- Readability Analysis ---
        readability = self._analyze_readability(text, sentences, words)
        
        # --- Keyword Extraction ---
        keywords = self._extract_keywords(text, words)
        
        # --- Article Summarization ---
        summary = self._generate_summary(text, sentences)
        
        # --- Article Quality Scoring ---
        quality_score, quality_breakdown, quality_explanation = self._calculate_quality_score(
            topic_result=topic_result,
            sentiment_result=sentiment_result,
            readability=readability,
            topic_consistency=topic_consistency,
            sentence_count=sentence_count,
            word_count=word_count,
            paragraphs=paragraphs,
        )
        
        # Build comprehensive result
        return {
            "title": None,  # Set by caller if from URL
            "word_count": word_count,
            "sentence_count": sentence_count,
            "paragraph_count": len(paragraphs),
            
            # Topic Classification
            "topic": topic_result["primary_topic"],
            "topic_confidence": topic_result["primary_confidence"],
            "top_3_topics": topic_result["top_3_topics"],
            
            # Sentiment Analysis
            "sentiment": sentiment_result["label"],
            "sentiment_confidence": sentiment_result["confidence"],
            "sentiment_scores": sentiment_result.get("all_scores", {}),
            
            # Readability
            "readability": readability,
            
            # Keywords
            "keywords": keywords,
            
            # Summary
            "summary": summary,
            
            # Quality Assessment
            "quality_score": quality_score,
            "quality_breakdown": quality_breakdown,
            "quality_explanation": quality_explanation,
            
            # Topic Consistency
            "topic_consistency": topic_consistency,
            
            # Legacy fields for backward compatibility
            "overall_rating": quality_score,
            "score_breakdown": quality_breakdown,
            "explanation": quality_explanation,
            "structure_score": quality_breakdown.get("structural_organization", 0) / 25 * 1.0,
            "structure_label": self._get_structure_label(sentence_count),
        }
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove zero-width characters
        text = text.replace('\u200b', '').replace('\ufeff', '')
        return text.strip()
    
    def _extract_paragraphs(self, text: str) -> List[str]:
        """Extract meaningful paragraphs from text."""
        # Split by double newlines first
        raw_paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        # If not enough paragraphs, split by single newlines
        if len(raw_paragraphs) < 2:
            raw_paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
        
        # Filter paragraphs that are too short (likely headers, captions, etc.)
        meaningful_paragraphs = [p for p in raw_paragraphs if len(p) > 50]
        
        # If still not enough, fall back to sentence groups
        if len(meaningful_paragraphs) < 2:
            sentences = sent_tokenize(text)
            # Group sentences into pseudo-paragraphs of ~3-5 sentences
            meaningful_paragraphs = []
            for i in range(0, len(sentences), 4):
                group = ' '.join(sentences[i:i+4])
                if len(group) > 50:
                    meaningful_paragraphs.append(group)
        
        return meaningful_paragraphs[:self.MAX_PARAGRAPHS]
    
    def _classify_topics(self, text: str) -> Dict[str, Any]:
        """
        Perform zero-shot topic classification.
        
        Returns:
            Dict with primary_topic, primary_confidence, top_3_topics
        """
        label_list = list(TOPIC_LABELS.values())
        label_names = list(TOPIC_LABELS.keys())
        
        # Truncate text for performance
        analysis_text = text[:self.MAX_TOPIC_TEXT]
        
        # Run classification
        result = self.classifier(analysis_text, candidate_labels=label_list, multi_label=False)
        
        # Map results back to topic names
        topic_scores = {}
        for label, score in zip(result["labels"], result["scores"]):
            idx = label_list.index(label)
            topic_scores[label_names[idx]] = score
        
        # Sort by confidence
        sorted_topics = sorted(topic_scores.items(), key=lambda x: x[1], reverse=True)
        
        primary_topic, primary_confidence = sorted_topics[0]
        top_3_topics = [
            {"topic": t, "confidence": round(c, 3)} 
            for t, c in sorted_topics[:3]
        ]
        
        return {
            "primary_topic": primary_topic,
            "primary_confidence": round(primary_confidence, 3),
            "top_3_topics": top_3_topics,
            "all_scores": topic_scores,
        }
    
    def _analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment of the article.
        
        Uses a representative sample of the text (not just the beginning).
        """
        # For long texts, sample from beginning, middle, and end
        if len(text) > self.MAX_SENTIMENT_TEXT:
            third = self.MAX_SENTIMENT_TEXT // 3
            sample = (
                text[:third] + " " + 
                text[len(text)//2 - third//2:len(text)//2 + third//2] + " " + 
                text[-third:]
            )
        else:
            sample = text
        
        # Truncate to model max length (512 tokens ~ ~300-400 words)
        sample = sample[:1500]  # Conservative character limit
        
        result = self.sentiment_analyzer(sample)[0]
        
        label = result["label"]
        confidence = round(result["score"], 3)
        
        # Also get scores for both classes if possible
        all_scores = {label: confidence}
        if label == "POSITIVE":
            all_scores["NEGATIVE"] = round(1 - confidence, 3)
        else:
            all_scores["POSITIVE"] = round(1 - confidence, 3)
        
        return {
            "label": label,
            "confidence": confidence,
            "all_scores": all_scores,
        }
    
    def _measure_topic_consistency(self, paragraphs: List[str], primary_topic: str) -> Dict[str, Any]:
        """
        Measure topic consistency across paragraphs.
        
        Classifies each paragraph and measures how aligned they are with the primary topic.
        """
        if len(paragraphs) < 2:
            return {
                "score": 1.0,
                "label": "Single paragraph",
                "paragraph_topics": [],
                "details": "Article has only one paragraph; consistency not measurable.",
            }
        
        label_list = list(TOPIC_LABELS.values())
        label_names = list(TOPIC_LABELS.keys())
        primary_label = TOPIC_LABELS[primary_topic]
        
        paragraph_results = []
        primary_scores = []
        
        for i, para in enumerate(paragraphs):
            if len(para) < 30:
                continue
            try:
                result = self.classifier(para, candidate_labels=label_list, multi_label=False)
                para_topics = list(zip(result["labels"], result["scores"]))
                paragraph_results.append({
                    "paragraph_index": i,
                    "top_topic": label_names[label_list.index(para_topics[0][0])],
                    "top_confidence": round(para_topics[0][1], 3),
                    "all_scores": {label_names[label_list.index(l)]: s for l, s in para_topics},
                })
                # Get score for primary topic
                for label, score in para_topics:
                    if label == primary_label:
                        primary_scores.append(score)
                        break
            except Exception as e:
                logger.warning(f"Failed to classify paragraph {i}: {e}")
                continue
        
        if not primary_scores:
            return {
                "score": 0.5,
                "label": "Unable to measure",
                "paragraph_topics": paragraph_results,
                "details": "Could not classify paragraphs for consistency.",
            }
        
        # Consistency = average primary topic score across paragraphs
        consistency_score = sum(primary_scores) / len(primary_scores)
        
        # Label based on score
        if consistency_score >= 0.7:
            label = "High consistency"
        elif consistency_score >= 0.45:
            label = "Moderate consistency"
        else:
            label = "Low consistency"
        
        return {
            "score": round(consistency_score, 3),
            "label": label,
            "paragraph_topics": paragraph_results,
            "details": f"Average primary topic confidence across {len(primary_scores)} paragraphs: {consistency_score:.1%}",
        }
    
    def _analyze_readability(self, text: str, sentences: List[str], words: List[str]) -> Dict[str, Any]:
        """
        Calculate readability metrics:
        - Flesch Reading Ease
        - Flesch-Kincaid Grade Level
        - Average sentence length
        - Average word length (syllables)
        """
        if not sentences or not words:
            return self._empty_readability()
        
        # Count syllables (approximate)
        def count_syllables(word: str) -> int:
            word = word.lower()
            if len(word) <= 3:
                return 1
            # Count vowel groups
            vowels = 'aeiouy'
            count = 0
            prev_was_vowel = False
            for char in word:
                is_vowel = char in vowels
                if is_vowel and not prev_was_vowel:
                    count += 1
                prev_was_vowel = is_vowel
            # Adjust for silent e
            if word.endswith('e') and count > 1:
                count -= 1
            return max(1, count)
        
        total_syllables = sum(count_syllables(w) for w in words)
        total_words = len(words)
        total_sentences = len(sentences)
        
        # Avoid division by zero
        if total_sentences == 0 or total_words == 0:
            return self._empty_readability()
        
        avg_sentence_length = total_words / total_sentences
        avg_syllables_per_word = total_syllables / total_words
        
        # Flesch Reading Ease: 206.835 - 1.015*(words/sentences) - 84.6*(syllables/words)
        flesch_reading_ease = 206.835 - 1.015 * avg_sentence_length - 84.6 * avg_syllables_per_word
        flesch_reading_ease = max(0, min(100, flesch_reading_ease))
        
        # Flesch-Kincaid Grade Level: 0.39*(words/sentences) + 11.8*(syllables/words) - 15.59
        fk_grade = 0.39 * avg_sentence_length + 11.8 * avg_syllables_per_word - 15.59
        fk_grade = max(0, fk_grade)
        
        # Interpret readability
        if flesch_reading_ease >= 90:
            ease_label = "Very Easy"
        elif flesch_reading_ease >= 80:
            ease_label = "Easy"
        elif flesch_reading_ease >= 70:
            ease_label = "Fairly Easy"
        elif flesch_reading_ease >= 60:
            ease_label = "Standard"
        elif flesch_reading_ease >= 50:
            ease_label = "Fairly Difficult"
        elif flesch_reading_ease >= 30:
            ease_label = "Difficult"
        else:
            ease_label = "Very Difficult"
        
        return {
            "flesch_reading_ease": round(flesch_reading_ease, 1),
            "flesch_reading_ease_label": ease_label,
            "flesch_kincaid_grade": round(fk_grade, 1),
            "avg_sentence_length": round(avg_sentence_length, 1),
            "avg_word_length": round(sum(len(w) for w in words) / total_words, 1),
            "avg_syllables_per_word": round(avg_syllables_per_word, 2),
            "total_syllables": total_syllables,
        }
    
    def _empty_readability(self) -> Dict[str, Any]:
        """Return empty readability metrics."""
        return {
            "flesch_reading_ease": 0,
            "flesch_reading_ease_label": "N/A",
            "flesch_kincaid_grade": 0,
            "avg_sentence_length": 0,
            "avg_word_length": 0,
            "avg_syllables_per_word": 0,
            "total_syllables": 0,
        }
    
    def _extract_keywords(self, text: str, words: List[str], top_n: int = 10) -> List[Dict[str, Any]]:
        """
        Extract keywords using TF-IDF-like approach with POS tagging.
        
        Focuses on nouns, proper nouns, and adjectives.
        """
        # Tag parts of speech
        tagged = pos_tag(words)
        
        # Keep only meaningful POS tags: nouns, proper nouns, adjectives
        meaningful_tags = {'NN', 'NNS', 'NNP', 'NNPS', 'JJ', 'JJR', 'JJS'}
        candidates = [
            word.lower() for word, tag in tagged
            if tag in meaningful_tags
            and word.lower() not in STOP_WORDS
            and len(word) > 2
            and word.isalpha()
        ]
        
        # Count frequencies
        freq = Counter(candidates)
        
        # Get top keywords
        top_keywords = freq.most_common(top_n)
        
        # Calculate simple relevance score (normalized frequency)
        max_freq = top_keywords[0][1] if top_keywords else 1
        
        return [
            {
                "keyword": kw,
                "frequency": count,
                "relevance": round(count / max_freq, 2),
            }
            for kw, count in top_keywords
        ]
    
    def _generate_summary(self, text: str, sentences: List[str], num_sentences: int = 4) -> Dict[str, Any]:
        """
        Generate extractive summary using a simple frequency-based approach.
        
        This is a lightweight extractive summarizer that selects the most
        representative sentences based on word frequency.
        """
        if len(sentences) <= num_sentences:
            return {
                "text": text,
                "sentence_count": len(sentences),
                "method": "full_text",
                "note": "Article is shorter than summary length; full text returned.",
            }
        
        # Calculate word frequencies (excluding stopwords)
        words = word_tokenize(text.lower())
        meaningful_words = [w for w in words if w.isalpha() and w not in STOP_WORDS and len(w) > 2]
        word_freq = Counter(meaningful_words)
        max_freq = max(word_freq.values()) if word_freq else 1
        
        # Score sentences by word frequency
        sentence_scores = []
        for i, sent in enumerate(sentences):
            sent_words = word_tokenize(sent.lower())
            score = sum(word_freq.get(w, 0) for w in sent_words if w in word_freq)
            # Normalize by sentence length
            score = score / max(1, len(sent_words))
            sentence_scores.append((i, score, sent))
        
        # Select top sentences, but maintain original order
        top_sentences = sorted(sentence_scores, key=lambda x: x[1], reverse=True)[:num_sentences]
        top_sentences.sort(key=lambda x: x[0])  # Restore original order
        
        summary_text = ' '.join(s[2] for s in top_sentences)
        
        return {
            "text": summary_text,
            "sentence_count": len(top_sentences),
            "method": "extractive_frequency",
            "note": "AI-generated extractive summary; may not capture all nuances.",
        }
    
    def _calculate_quality_score(
        self,
        topic_result: Dict,
        sentiment_result: Dict,
        readability: Dict,
        topic_consistency: Dict,
        sentence_count: int,
        word_count: int,
        paragraphs: List[str],
    ) -> Tuple[int, Dict[str, float], List[str]]:
        """
        Calculate comprehensive article quality score (0-100).
        
        Dimensions (weights sum to 100):
        - Content Completeness (20%): Word count, paragraph structure
        - Structural Organization (20%): Sentence count, paragraph count
        - Readability (20%): Flesch Reading Ease
        - Topic Consistency (20%): Paragraph-level topic alignment
        - Content Clarity (20%): Sentence length, word complexity balance
        
        Sentiment is reported separately, NOT factored into quality.
        Topic classification confidence is reported separately, NOT factored into quality.
        """
        breakdown = {}
        explanation = []
        
        # 1. CONTENT COMPLETENESS (20 points)
        # Based on word count and paragraph structure
        if word_count >= 800:
            completeness_score = 20
            completeness_label = "comprehensive"
        elif word_count >= 500:
            completeness_score = 17
            completeness_label = "substantial"
        elif word_count >= 300:
            completeness_score = 14
            completeness_label = "adequate"
        elif word_count >= 150:
            completeness_score = 10
            completeness_label = "brief"
        else:
            completeness_score = 5
            completeness_label = "very brief"
        
        breakdown["content_completeness"] = round(completeness_score, 1)
        explanation.append(
            f"Content completeness: {completeness_label.capitalize()} article ({word_count} words) — "
            f"+{completeness_score:.1f}/20 points."
        )
        
        # 2. STRUCTURAL ORGANIZATION (20 points)
        # Based on sentence count and paragraph structure
        para_count = len(paragraphs)
        
        if sentence_count >= 15 and para_count >= 4:
            structure_score = 20
            structure_label = "well-structured"
        elif sentence_count >= 10 and para_count >= 3:
            structure_score = 17
            structure_label = "good structure"
        elif sentence_count >= 7 and para_count >= 2:
            structure_score = 14
            structure_label = "moderate structure"
        elif sentence_count >= 4:
            structure_score = 10
            structure_label = "basic structure"
        else:
            structure_score = 5
            structure_label = "minimal structure"
        
        breakdown["structural_organization"] = round(structure_score, 1)
        explanation.append(
            f"Structural organization: {structure_label.capitalize()} ({sentence_count} sentences, "
            f"{para_count} paragraphs) — +{structure_score:.1f}/20 points."
        )
        
        # 3. READABILITY (20 points)
        # Based on Flesch Reading Ease
        fre = readability.get("flesch_reading_ease", 0)
        
        if fre >= 70:
            readability_score = 20
            readability_label = "very readable"
        elif fre >= 60:
            readability_score = 17
            readability_label = "readable"
        elif fre >= 50:
            readability_score = 14
            readability_label = "moderately readable"
        elif fre >= 30:
            readability_score = 10
            readability_label = "challenging"
        else:
            readability_score = 7
            readability_label = "difficult"
        
        breakdown["readability"] = round(readability_score, 1)
        explanation.append(
            f"Readability: {readability_label.capitalize()} (Flesch Reading Ease: {fre:.0f}) — "
            f"+{readability_score:.1f}/20 points."
        )
        
        # 4. TOPIC CONSISTENCY (20 points)
        consistency_score_raw = topic_consistency.get("score", 0.5)
        consistency_score = round(consistency_score_raw * 20, 1)
        
        if consistency_score_raw >= 0.7:
            consistency_label = "highly consistent"
        elif consistency_score_raw >= 0.45:
            consistency_label = "moderately consistent"
        else:
            consistency_label = "inconsistent"
        
        breakdown["topic_consistency"] = consistency_score
        explanation.append(
            f"Topic consistency: {consistency_label.capitalize()} "
            f"(avg. primary topic confidence: {consistency_score_raw:.0%}) — "
            f"+{consistency_score:.1f}/20 points."
        )
        
        # 5. CONTENT CLARITY (20 points)
        # Based on average sentence length and word complexity balance
        avg_sent_len = readability.get("avg_sentence_length", 0)
        avg_word_len = readability.get("avg_word_length", 0)
        
        # Ideal: 15-20 words/sentence, 4-5 chars/word
        sent_len_score = 10
        if 15 <= avg_sent_len <= 22:
            sent_len_score = 10
        elif 12 <= avg_sent_len < 15 or 22 < avg_sent_len <= 28:
            sent_len_score = 8
        elif 8 <= avg_sent_len < 12 or 28 < avg_sent_len <= 35:
            sent_len_score = 6
        else:
            sent_len_score = 4
        
        word_len_score = 10
        if 4.0 <= avg_word_len <= 5.5:
            word_len_score = 10
        elif 3.5 <= avg_word_len < 4.0 or 5.5 < avg_word_len <= 6.5:
            word_len_score = 8
        elif 3.0 <= avg_word_len < 3.5 or 6.5 < avg_word_len <= 7.5:
            word_len_score = 6
        else:
            word_len_score = 4
        
        clarity_score = round(sent_len_score + word_len_score, 1)
        
        if clarity_score >= 17:
            clarity_label = "clear and balanced"
        elif clarity_score >= 13:
            clarity_label = "reasonably clear"
        elif clarity_score >= 9:
            clarity_label = "somewhat unclear"
        else:
            clarity_label = "unclear or overly complex"
        
        breakdown["content_clarity"] = clarity_score
        explanation.append(
            f"Content clarity: {clarity_label.capitalize()} "
            f"(avg. sentence: {avg_sent_len:.0f} words, avg. word: {avg_word_len:.1f} chars) — "
            f"+{clarity_score:.1f}/20 points."
        )
        
        # Total score
        total_score = round(sum(breakdown.values()))
        total_score = max(0, min(100, total_score))
        
        # Final verdict
        if total_score >= 85:
            verdict = "Excellent — well-written, focused, and clear article."
        elif total_score >= 70:
            verdict = "Good — solid article with minor areas for improvement."
        elif total_score >= 55:
            verdict = "Average — decent content but notable weaknesses in structure or clarity."
        elif total_score >= 40:
            verdict = "Below average — significant issues with focus, structure, or readability."
        else:
            verdict = "Poor — major deficiencies across multiple quality dimensions."
        
        explanation.append(f"\n**Overall Quality Score: {total_score}/100** — {verdict}")
        
        # Add note about what's NOT in the score
        explanation.append(
            "\n*Note: Sentiment and topic classification confidence are reported separately "
            "and do not affect the quality score. This score evaluates writing quality, "
            "not factual accuracy or ideological alignment.*"
        )
        
        return total_score, breakdown, explanation
    
    def _get_structure_label(self, sentence_count: int) -> str:
        """Legacy structure label for backward compatibility."""
        if sentence_count >= 8:
            return "strong"
        elif sentence_count >= 4:
            return "moderate"
        return "weak"


# Convenience function for direct use
def analyze_article(text: str) -> Dict[str, Any]:
    """Analyze an article and return comprehensive results."""
    analyzer = ArticleAnalyzer()
    return analyzer.analyze(text)


if __name__ == "__main__":
    # Quick test
    test_text = """
    Artificial intelligence is transforming the healthcare industry at an unprecedented pace. 
    Machine learning algorithms can now detect diseases from medical images with accuracy 
    rivaling human experts. Deep learning models analyze vast amounts of patient data to 
    identify patterns that would be impossible for humans to discern. This technological 
    revolution promises to improve patient outcomes while reducing costs.
    
    However, significant challenges remain. Data privacy concerns are paramount when 
    dealing with sensitive medical information. Algorithmic bias can lead to disparities 
    in care across different demographic groups. Regulatory frameworks struggle to keep 
    pace with rapid technological advancement. The medical community must ensure that 
    AI systems are transparent, accountable, and validated through rigorous clinical trials.
    
    Despite these challenges, the potential benefits are enormous. Early disease detection, 
    personalized treatment plans, and accelerated drug discovery are just the beginning. 
    As AI continues to evolve, it will become an indispensable tool in modern medicine, 
    augmenting rather than replacing human expertise.
    """
    
    analyzer = ArticleAnalyzer()
    result = analyzer.analyze(test_text)
    
    import json
    print(json.dumps(result, indent=2))