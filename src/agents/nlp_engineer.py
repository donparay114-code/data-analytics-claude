"""
NLP Engineer Agent

Specialized agent for natural language processing tasks including
sentiment analysis for music and movie reviews.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .base import AnalysisResult, AnalysisStatus, BaseAnalyticsAgent


@dataclass
class SentimentResult:
    """Container for sentiment analysis results."""
    text: str
    sentiment: str  # 'positive', 'negative', 'neutral'
    confidence: float
    scores: Dict[str, float]

    def to_dict(self) -> dict:
        return {
            "text": self.text[:100] + "..." if len(self.text) > 100 else self.text,
            "sentiment": self.sentiment,
            "confidence": round(self.confidence, 4),
            "scores": {k: round(v, 4) for k, v in self.scores.items()}
        }


@dataclass
class TextAnalysis:
    """Container for text analysis results."""
    word_count: int
    char_count: int
    avg_word_length: float
    vocabulary_size: int
    top_words: List[Tuple[str, int]]
    top_bigrams: List[Tuple[str, int]]

    def to_dict(self) -> dict:
        return {
            "word_count": self.word_count,
            "char_count": self.char_count,
            "avg_word_length": round(self.avg_word_length, 2),
            "vocabulary_size": self.vocabulary_size,
            "top_words": self.top_words,
            "top_bigrams": self.top_bigrams
        }


class NLPEngineerAgent(BaseAnalyticsAgent):
    """
    NLP Engineer agent for text analysis and sentiment analysis.

    Music Streaming Capabilities:
    - Sentiment analysis of music reviews
    - Lyric analysis and topic modeling
    - Artist/track name entity extraction
    - Review summarization

    Film/TV Streaming Capabilities:
    - Movie review sentiment analysis
    - Content description analysis
    - Review aspect extraction
    - Sentiment trends over time
    """

    # Sentiment lexicons
    POSITIVE_WORDS = {
        "good", "great", "excellent", "amazing", "wonderful", "fantastic", "awesome",
        "love", "loved", "loving", "beautiful", "perfect", "best", "favorite",
        "incredible", "outstanding", "superb", "brilliant", "masterpiece", "enjoy",
        "enjoyed", "fun", "entertaining", "recommend", "recommended", "must-see",
        "must-watch", "must-listen", "catchy", "addictive", "fresh", "innovative"
    }

    NEGATIVE_WORDS = {
        "bad", "terrible", "awful", "horrible", "worst", "hate", "hated", "boring",
        "disappointed", "disappointing", "waste", "poor", "mediocre", "bland",
        "forgettable", "annoying", "overrated", "skip", "avoid", "garbage", "trash",
        "painful", "unbearable", "cringe", "cringy", "dull", "predictable"
    }

    INTENSIFIERS = {
        "very", "really", "extremely", "absolutely", "completely", "totally",
        "incredibly", "highly", "so", "too", "quite", "rather"
    }

    NEGATORS = {
        "not", "no", "never", "none", "nobody", "nothing", "neither", "nowhere",
        "hardly", "barely", "scarcely", "don't", "doesn't", "didn't", "won't",
        "wouldn't", "couldn't", "shouldn't", "can't", "cannot", "isn't", "aren't"
    }

    def __init__(self):
        super().__init__(
            name="NLP Engineer Agent",
            description="Performs NLP and sentiment analysis"
        )
        self._sentiment_cache: Dict[str, SentimentResult] = {}

    def analyze(self, **kwargs) -> AnalysisResult:
        """Analyze text data."""
        validation = self.validate_data()
        if validation.status == AnalysisStatus.ERROR:
            return validation

        try:
            text_col = kwargs.get("text_column")

            if text_col and text_col in self._data.columns:
                sentiment_results = self.analyze_sentiment_column(text_col)
                text_stats = self.analyze_text_statistics(text_col)

                return AnalysisResult(
                    status=AnalysisStatus.SUCCESS,
                    message="NLP analysis complete",
                    data={
                        "sentiment_summary": sentiment_results,
                        "text_statistics": text_stats,
                    },
                    metadata=self._metadata
                )
            else:
                # Find text columns
                text_cols = self._find_text_columns()
                return AnalysisResult(
                    status=AnalysisStatus.SUCCESS,
                    message="Text columns identified",
                    data={"text_columns": text_cols},
                    metadata=self._metadata
                )

        except Exception as e:
            return AnalysisResult(
                status=AnalysisStatus.ERROR,
                message=f"Analysis failed: {str(e)}",
                errors=[str(e)]
            )

    def _find_text_columns(self) -> List[str]:
        """Find columns likely containing text data."""
        text_cols = []
        for col in self._data.columns:
            if self._data[col].dtype == "object":
                # Check average string length
                avg_len = self._data[col].astype(str).str.len().mean()
                if avg_len > 50:  # Likely text content
                    text_cols.append(col)
        return text_cols

    # ==================== SENTIMENT ANALYSIS ====================

    def analyze_sentiment(
        self,
        text: str,
        method: str = "lexicon"
    ) -> SentimentResult:
        """
        Analyze sentiment of a single text.

        Args:
            text: Text to analyze
            method: Analysis method ('lexicon', 'ml')

        Returns:
            SentimentResult object
        """
        # Check cache
        cache_key = f"{method}:{text[:100]}"
        if cache_key in self._sentiment_cache:
            return self._sentiment_cache[cache_key]

        if method == "lexicon":
            result = self._lexicon_sentiment(text)
        else:
            # Default to lexicon
            result = self._lexicon_sentiment(text)

        self._sentiment_cache[cache_key] = result
        return result

    def _lexicon_sentiment(self, text: str) -> SentimentResult:
        """Lexicon-based sentiment analysis."""
        # Preprocess
        text_lower = text.lower()
        words = re.findall(r'\b[a-z]+\b', text_lower)

        positive_score = 0
        negative_score = 0
        negation_window = 0

        for i, word in enumerate(words):
            # Check for negation
            if word in self.NEGATORS:
                negation_window = 3
                continue

            # Apply negation
            is_negated = negation_window > 0

            # Check for intensifiers
            intensity = 1.0
            if i > 0 and words[i - 1] in self.INTENSIFIERS:
                intensity = 1.5

            # Score word
            if word in self.POSITIVE_WORDS:
                if is_negated:
                    negative_score += intensity
                else:
                    positive_score += intensity
            elif word in self.NEGATIVE_WORDS:
                if is_negated:
                    positive_score += intensity
                else:
                    negative_score += intensity

            # Decrease negation window
            if negation_window > 0:
                negation_window -= 1

        # Calculate final scores
        total = positive_score + negative_score
        if total == 0:
            scores = {"positive": 0.33, "negative": 0.33, "neutral": 0.34}
            sentiment = "neutral"
            confidence = 0.34
        else:
            pos_ratio = positive_score / total
            neg_ratio = negative_score / total

            scores = {
                "positive": pos_ratio,
                "negative": neg_ratio,
                "neutral": 1 - max(pos_ratio, neg_ratio)
            }

            if pos_ratio > 0.6:
                sentiment = "positive"
                confidence = pos_ratio
            elif neg_ratio > 0.6:
                sentiment = "negative"
                confidence = neg_ratio
            else:
                sentiment = "neutral"
                confidence = scores["neutral"]

        return SentimentResult(
            text=text,
            sentiment=sentiment,
            confidence=confidence,
            scores=scores
        )

    def analyze_sentiment_column(
        self,
        column: str,
        sample_size: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Analyze sentiment of an entire text column.

        Args:
            column: Column name containing text
            sample_size: Number of rows to sample (None for all)

        Returns:
            Summary of sentiment analysis
        """
        if column not in self._data.columns:
            raise ValueError(f"Column '{column}' not found")

        data = self._data[column].dropna()
        if sample_size and len(data) > sample_size:
            data = data.sample(sample_size, random_state=42)

        results = []
        for text in data:
            result = self.analyze_sentiment(str(text))
            results.append(result)

        # Aggregate results
        sentiments = [r.sentiment for r in results]
        sentiment_counts = Counter(sentiments)

        return {
            "total_analyzed": len(results),
            "sentiment_distribution": dict(sentiment_counts),
            "sentiment_percentages": {
                k: round(v / len(results) * 100, 2)
                for k, v in sentiment_counts.items()
            },
            "average_confidence": round(np.mean([r.confidence for r in results]), 4),
            "sample_results": [r.to_dict() for r in results[:5]]
        }

    def analyze_review_sentiment_trends(
        self,
        text_col: str,
        date_col: str,
        freq: str = "M"
    ) -> Dict[str, Any]:
        """
        Analyze sentiment trends over time.

        Args:
            text_col: Text column
            date_col: Date column
            freq: Frequency for aggregation ('D', 'W', 'M')

        Returns:
            Sentiment trends over time
        """
        if text_col not in self._data.columns or date_col not in self._data.columns:
            raise ValueError("Required columns not found")

        df = self._data[[date_col, text_col]].dropna()
        df[date_col] = pd.to_datetime(df[date_col])

        # Analyze sentiment for each row
        df["sentiment"] = df[text_col].apply(
            lambda x: self.analyze_sentiment(str(x)).sentiment
        )
        df["sentiment_score"] = df[text_col].apply(
            lambda x: self.analyze_sentiment(str(x)).scores["positive"] -
                     self.analyze_sentiment(str(x)).scores["negative"]
        )

        # Aggregate by time period
        df.set_index(date_col, inplace=True)

        trends = df.resample(freq).agg({
            "sentiment_score": "mean",
            "sentiment": lambda x: x.value_counts().to_dict()
        }).reset_index()

        return {
            "frequency": freq,
            "trends": [
                {
                    "period": str(row[date_col]),
                    "avg_sentiment_score": round(float(row["sentiment_score"]), 4) if pd.notna(row["sentiment_score"]) else None,
                    "sentiment_distribution": row["sentiment"] if isinstance(row["sentiment"], dict) else {}
                }
                for _, row in trends.iterrows()
            ]
        }

    # ==================== TEXT ANALYSIS ====================

    def analyze_text_statistics(
        self,
        column: str
    ) -> Dict[str, Any]:
        """
        Analyze text statistics for a column.

        Args:
            column: Text column to analyze

        Returns:
            Text statistics
        """
        if column not in self._data.columns:
            raise ValueError(f"Column '{column}' not found")

        texts = self._data[column].dropna().astype(str)

        # Basic statistics
        word_counts = texts.str.split().str.len()
        char_counts = texts.str.len()

        # Word frequency
        all_words = []
        for text in texts:
            words = re.findall(r'\b[a-z]+\b', text.lower())
            all_words.extend(words)

        word_freq = Counter(all_words)

        # Bigrams
        bigrams = []
        for text in texts:
            words = re.findall(r'\b[a-z]+\b', text.lower())
            bigrams.extend(zip(words[:-1], words[1:]))

        bigram_freq = Counter(bigrams)

        return {
            "row_count": len(texts),
            "total_words": len(all_words),
            "vocabulary_size": len(word_freq),
            "word_count_stats": {
                "mean": round(float(word_counts.mean()), 2),
                "median": round(float(word_counts.median()), 2),
                "min": int(word_counts.min()),
                "max": int(word_counts.max())
            },
            "char_count_stats": {
                "mean": round(float(char_counts.mean()), 2),
                "median": round(float(char_counts.median()), 2),
                "min": int(char_counts.min()),
                "max": int(char_counts.max())
            },
            "top_words": word_freq.most_common(20),
            "top_bigrams": [(" ".join(bg), count) for bg, count in bigram_freq.most_common(20)]
        }

    def extract_keywords(
        self,
        text: str,
        n_keywords: int = 10
    ) -> List[Tuple[str, float]]:
        """
        Extract keywords from text using TF-IDF-like scoring.

        Args:
            text: Text to extract keywords from
            n_keywords: Number of keywords to extract

        Returns:
            List of (keyword, score) tuples
        """
        # Tokenize
        words = re.findall(r'\b[a-z]+\b', text.lower())

        # Remove stopwords
        stopwords = {
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
            "of", "with", "by", "from", "as", "is", "was", "are", "were", "been",
            "be", "have", "has", "had", "do", "does", "did", "will", "would",
            "could", "should", "may", "might", "must", "shall", "can", "this",
            "that", "these", "those", "i", "you", "he", "she", "it", "we", "they",
            "what", "which", "who", "when", "where", "why", "how", "all", "each",
            "every", "both", "few", "more", "most", "other", "some", "such", "no",
            "not", "only", "same", "so", "than", "too", "very", "just", "also"
        }

        words = [w for w in words if w not in stopwords and len(w) > 2]

        # Calculate word frequency
        word_freq = Counter(words)
        total_words = len(words)

        # Score based on frequency and position
        scores = {}
        for i, word in enumerate(words):
            if word not in scores:
                # TF score
                tf = word_freq[word] / total_words

                # Position boost (earlier words get higher score)
                position_score = 1 - (i / len(words)) * 0.3

                scores[word] = tf * position_score

        # Sort by score
        sorted_keywords = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return sorted_keywords[:n_keywords]

    def analyze_aspect_sentiment(
        self,
        text: str,
        aspects: List[str]
    ) -> Dict[str, Any]:
        """
        Analyze sentiment for specific aspects in text.

        Args:
            text: Text to analyze
            aspects: List of aspects to look for (e.g., ['acting', 'plot', 'music'])

        Returns:
            Sentiment for each aspect found
        """
        text_lower = text.lower()
        sentences = re.split(r'[.!?]+', text)

        aspect_sentiments = {}

        for aspect in aspects:
            # Find sentences mentioning the aspect
            aspect_sentences = [s for s in sentences if aspect.lower() in s.lower()]

            if aspect_sentences:
                # Analyze sentiment of these sentences
                combined_text = " ".join(aspect_sentences)
                sentiment = self.analyze_sentiment(combined_text)

                aspect_sentiments[aspect] = {
                    "mentioned": True,
                    "mention_count": len(aspect_sentences),
                    "sentiment": sentiment.sentiment,
                    "confidence": sentiment.confidence
                }
            else:
                aspect_sentiments[aspect] = {
                    "mentioned": False
                }

        return {
            "aspects_analyzed": aspects,
            "aspect_sentiments": aspect_sentiments
        }

    # ==================== MUSIC-SPECIFIC NLP ====================

    def analyze_music_reviews(
        self,
        review_col: str,
        aspects: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Specialized analysis for music reviews.

        Args:
            review_col: Review text column
            aspects: Aspects to analyze (default: music-specific)

        Returns:
            Music review analysis
        """
        if aspects is None:
            aspects = [
                "melody", "lyrics", "beat", "vocals", "production",
                "chorus", "verse", "instrumental", "rhythm", "flow"
            ]

        if review_col not in self._data.columns:
            raise ValueError(f"Column '{review_col}' not found")

        reviews = self._data[review_col].dropna().astype(str)

        # Overall sentiment
        sentiment_results = self.analyze_sentiment_column(review_col, sample_size=1000)

        # Aspect sentiment
        aspect_sentiments = {aspect: {"positive": 0, "negative": 0, "neutral": 0, "mentions": 0}
                           for aspect in aspects}

        for review in reviews.sample(min(500, len(reviews)), random_state=42):
            aspect_analysis = self.analyze_aspect_sentiment(review, aspects)
            for aspect, data in aspect_analysis["aspect_sentiments"].items():
                if data.get("mentioned"):
                    aspect_sentiments[aspect]["mentions"] += 1
                    sentiment = data.get("sentiment", "neutral")
                    aspect_sentiments[aspect][sentiment] += 1

        return {
            "overall_sentiment": sentiment_results,
            "aspect_sentiment": aspect_sentiments,
            "most_discussed_aspects": sorted(
                [(a, d["mentions"]) for a, d in aspect_sentiments.items()],
                key=lambda x: x[1],
                reverse=True
            )[:5]
        }

    def analyze_movie_reviews(
        self,
        review_col: str,
        aspects: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Specialized analysis for movie/TV reviews.

        Args:
            review_col: Review text column
            aspects: Aspects to analyze (default: movie-specific)

        Returns:
            Movie review analysis
        """
        if aspects is None:
            aspects = [
                "acting", "plot", "story", "characters", "cinematography",
                "direction", "script", "ending", "soundtrack", "effects"
            ]

        if review_col not in self._data.columns:
            raise ValueError(f"Column '{review_col}' not found")

        reviews = self._data[review_col].dropna().astype(str)

        # Overall sentiment
        sentiment_results = self.analyze_sentiment_column(review_col, sample_size=1000)

        # Aspect sentiment
        aspect_sentiments = {aspect: {"positive": 0, "negative": 0, "neutral": 0, "mentions": 0}
                           for aspect in aspects}

        for review in reviews.sample(min(500, len(reviews)), random_state=42):
            aspect_analysis = self.analyze_aspect_sentiment(review, aspects)
            for aspect, data in aspect_analysis["aspect_sentiments"].items():
                if data.get("mentioned"):
                    aspect_sentiments[aspect]["mentions"] += 1
                    sentiment = data.get("sentiment", "neutral")
                    aspect_sentiments[aspect][sentiment] += 1

        return {
            "overall_sentiment": sentiment_results,
            "aspect_sentiment": aspect_sentiments,
            "most_discussed_aspects": sorted(
                [(a, d["mentions"]) for a, d in aspect_sentiments.items()],
                key=lambda x: x[1],
                reverse=True
            )[:5]
        }

    def generate_review_summary(
        self,
        review_col: str,
        n_sentences: int = 3
    ) -> str:
        """
        Generate a summary from multiple reviews.

        Args:
            review_col: Review column
            n_sentences: Number of sentences in summary

        Returns:
            Summary text
        """
        if review_col not in self._data.columns:
            raise ValueError(f"Column '{review_col}' not found")

        reviews = self._data[review_col].dropna().astype(str)

        # Get sentiment distribution
        sentiment_dist = self.analyze_sentiment_column(review_col, sample_size=100)

        # Build summary
        total = sentiment_dist["total_analyzed"]
        pos_pct = sentiment_dist["sentiment_percentages"].get("positive", 0)
        neg_pct = sentiment_dist["sentiment_percentages"].get("negative", 0)

        if pos_pct > 60:
            overall = "overwhelmingly positive"
        elif pos_pct > neg_pct:
            overall = "generally positive"
        elif neg_pct > 60:
            overall = "overwhelmingly negative"
        elif neg_pct > pos_pct:
            overall = "generally negative"
        else:
            overall = "mixed"

        summary = f"Based on analysis of {total} reviews, reception is {overall}. "
        summary += f"{pos_pct:.0f}% of reviews are positive, {neg_pct:.0f}% are negative."

        return summary
