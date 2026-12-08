# AI Article Analyzer

An AI-powered article analysis system that provides comprehensive content analysis using state-of-the-art NLP models. Designed as a university mini-project demonstrating practical applications of zero-shot classification, sentiment analysis, readability metrics, and extractive summarization.

## Features

- **Topic Classification** — Zero-shot classification with BART-MNLI (10 topic categories)
- **Sentiment Analysis** — DistilBERT fine-tuned on SST-2 (Positive/Negative)
- **Article Quality Scoring** — Multi-dimensional assessment (0–100) across 5 dimensions
- **Readability Analysis** — Flesch Reading Ease, Flesch-Kincaid Grade Level, sentence/word statistics
- **Keyword Extraction** — Frequency-based extraction of key terms (nouns/adjectives)
- **Article Summarization** — Extractive summary (3–5 sentences) using frequency analysis
- **Topic Consistency** — Paragraph-level topic alignment measurement
- **Web UI** — Modern, responsive dashboard with visualizations
- **CLI** — Terminal interface for quick testing
- **URL Analysis** — Extract and analyze articles from URLs with SSRF protection

## Technology Stack

| Component | Technology |
|-----------|------------|
| Backend | FastAPI 0.111 |
| NLP Models | Hugging Face Transformers 4.41 |
| Topic Classification | facebook/bart-large-mnli (Zero-shot) |
| Sentiment Analysis | distilbert-base-uncased-finetuned-sst-2-english |
| Text Processing | NLTK 3.8 |
| Article Extraction | newspaper3k |
| Frontend | Vanilla HTML/CSS/JS (no framework) |
| Styling | Custom CSS with CSS Variables (light/dark mode) |
| Server | Uvicorn |

## Project Structure

```
ai_based_article_analyzer-main/
├── main.py                 # CLI interface
├── web_app.py              # FastAPI server with API endpoints
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── modules/
│   ├── __init__.py
│   └── analyzer.py         # Core NLP analysis logic
└── templates/
    └── index.html          # Web UI (single-file dashboard)
```

## Installation

### Prerequisites
- Python 3.10 or 3.11 (3.12 may have compatibility issues with some dependencies)
- 4GB+ RAM (models require ~1.5GB)
- Internet connection for initial model download

### Setup

```bash
# 1. Clone or navigate to the project
cd ai_based_article_analyzer-main

# 2. Create virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the web application
uvicorn web_app:app --reload --host 0.0.0.0 --port 8000
```

Then open: **http://localhost:8000**

### CLI Usage

```bash
python main.py
```

## API Endpoints

### `GET /`
Serves the web dashboard.

### `GET /health`
Health check endpoint.
```json
{
  "status": "healthy",
  "models_loaded": true
}
```

### `POST /analyze_text`
Analyze article text directly.

**Request:**
```json
{
  "text": "Article text to analyze (10-50,000 characters)"
}
```

**Response:**
```json
{
  "success": true,
  "data": {
    "title": null,
    "word_count": 173,
    "sentence_count": 12,
    "paragraph_count": 3,
    "topic": "Healthcare",
    "topic_confidence": 0.509,
    "top_3_topics": [
      {"topic": "Healthcare", "confidence": 0.509},
      {"topic": "Artificial Intelligence", "confidence": 0.353},
      {"topic": "Science", "confidence": 0.035}
    ],
    "sentiment": "POSITIVE",
    "sentiment_confidence": 0.998,
    "sentiment_scores": {"POSITIVE": 0.998, "NEGATIVE": 0.002},
    "readability": {
      "flesch_reading_ease": 22.5,
      "flesch_reading_ease_label": "Very Difficult",
      "flesch_kincaid_grade": 13.7,
      "avg_sentence_length": 14.4,
      "avg_word_length": 5.7,
      "avg_syllables_per_word": 2.01
    },
    "keywords": [
      {"keyword": "medical", "frequency": 3, "relevance": 1.0},
      {"keyword": "patient", "frequency": 2, "relevance": 0.67}
    ],
    "summary": {
      "text": "Machine learning algorithms can now detect diseases...",
      "sentence_count": 4,
      "method": "extractive_frequency",
      "note": "AI-generated extractive summary; may not capture all nuances."
    },
    "quality_score": 62,
    "quality_breakdown": {
      "content_completeness": 10,
      "structural_organization": 17,
      "readability": 7,
      "topic_consistency": 12.5,
      "content_clarity": 16
    },
    "topic_consistency": {
      "score": 0.623,
      "label": "Moderate consistency",
      "details": "Average primary topic confidence across 3 paragraphs: 62.3%"
    },
    "quality_explanation": [
      "Content completeness: Brief article (173 words) — +10.0/20 points.",
      "Structural organization: Good structure (12 sentences, 3 paragraphs) — +17.0/20 points.",
      ...
    ]
  }
}
```

### `POST /analyze_url`
Analyze article from a URL. Includes SSRF protection.

**Request:**
```json
{
  "url": "https://example.com/article"
}
```

**Response:** Same as `/analyze_text` with `"title"` populated.

**Security Features:**
- Only HTTP/HTTPS URLs allowed
- Blocks localhost, 127.0.0.1, ::1, 0.0.0.0
- Blocks private IP ranges (10.x, 172.16-31.x, 192.168.x, 169.254.x)
- Blocks .local, .internal domains
- Blocks cloud metadata endpoints (169.254.169.254)
- 15-second timeout, 5MB max download, 5 redirect limit

## Quality Scoring Methodology

The quality score (0–100) evaluates **writing quality**, not factual accuracy or ideological alignment. Sentiment and topic confidence are reported separately and do not affect the score.

| Dimension | Weight | Description |
|-----------|--------|-------------|
| Content Completeness | 20% | Word count and depth of coverage |
| Structural Organization | 20% | Sentence count, paragraph structure |
| Readability | 20% | Flesch Reading Ease score |
| Topic Consistency | 20% | Paragraph-level alignment with primary topic |
| Content Clarity | 20% | Sentence length and word complexity balance |

### Score Interpretation

| Score | Rating |
|-------|--------|
| 85–100 | Excellent — Well-written, focused, and clear |
| 70–84 | Good — Solid article with minor areas for improvement |
| 55–69 | Average — Decent content but notable weaknesses |
| 40–54 | Below Average — Significant issues with focus/structure |
| 0–39 | Poor — Major deficiencies across multiple dimensions |

## Topic Categories

1. Artificial Intelligence
2. Healthcare
3. Finance
4. Politics
5. Education
6. Sports
7. Environment
8. Technology
9. Science
10. Entertainment

## Readability Metrics

- **Flesch Reading Ease** (0–100): Higher = easier to read
  - 90–100: Very Easy
  - 80–89: Easy
  - 70–79: Fairly Easy
  - 60–69: Standard
  - 50–59: Fairly Difficult
  - 30–49: Difficult
  - 0–29: Very Difficult

- **Flesch-Kincaid Grade Level**: US school grade level required

## Known Limitations

1. **Model Download**: First run downloads ~1.5GB models from Hugging Face
2. **CPU Inference**: 20–40 seconds per article on CPU; GPU recommended for production
3. **Text Truncation**: Topic classification uses first 3,000 chars; sentiment uses sampled text
4. **Language Support**: Optimized for English only
5. **Extractive Summary**: May not capture nuanced meaning; not abstractive
6. **Keyword Extraction**: Frequency-based; no semantic understanding
7. **Zero-Shot Classification**: Confidence ≠ factual correctness; treats model output as probabilistic
8. **Newspaper3k**: May fail on JavaScript-heavy sites or paywalled content

## Example Usage

### Web Interface
1. Open http://localhost:8000
2. Paste text or enter a URL
3. Click "Analyze Article"
4. View results across 6 tabs: Quality Score, Topics, Sentiment, Readability, Keywords, Summary

### CLI
```bash
python main.py
# Select option 1 or 2
# Paste text or enter URL
# View formatted results in terminal
```

### Python API
```python
from modules.analyzer import ArticleAnalyzer

analyzer = ArticleAnalyzer()
result = analyzer.analyze("Your article text here...")
print(f"Topic: {result['topic']} ({result['topic_confidence']:.1%})")
print(f"Quality: {result['quality_score']}/100")
print(f"Summary: {result['summary']['text']}")
```

## Development

### Running Tests
```bash
# Quick API test
python -c "
from web_app import app
from fastapi.testclient import TestClient
client = TestClient(app)
r = client.post('/analyze_text', json={'text': 'Your test article text here...'})
print(r.json())
"
```

### Adding New Topic Categories
Edit `TOPIC_LABELS` in `modules/analyzer.py`:
```python
TOPIC_LABELS = {
    "New Category": "This article is about [description for zero-shot classification].",
    ...
}
```

## License

MIT License — Educational mini-project for academic purposes.

## Acknowledgments

- Hugging Face for transformers and model hosting
- Facebook AI for BART-MNLI
- Google Research for DistilBERT
- NLTK Project for text processing tools
- Newspaper3k for article extraction