"""
AI Article Analyzer — CLI interface for quick testing.

Usage:
    python main.py
"""
import json
import textwrap
from modules.analyzer import ArticleAnalyzer
import newspaper


def format_explanation(lines):
    """Format explanation lines for terminal output."""
    formatted = []
    for line in lines:
        # Remove markdown formatting
        line = line.replace('**', '').replace('*', '')
        # Wrap long lines
        wrapped = textwrap.fill(line, width=80, subsequent_indent='   ')
        formatted.append(wrapped)
    return '\n'.join(formatted)


def print_section(title, icon=''):
    """Print a section header."""
    print(f"\n{'='*60}")
    print(f"  {icon} {title}")
    print(f"{'='*60}")


def print_metric(label, value, unit=''):
    """Print a metric line."""
    print(f"  {label:<30} {value}{unit}")


def print_kv(label, value):
    """Print key-value pair."""
    print(f"  {label:<25} {value}")


def main():
    analyzer = ArticleAnalyzer()

    print("\n" + "="*60)
    print("     AI ARTICLE ANALYZER — CLI")
    print("="*60)
    print("  1. Analyze pasted text")
    print("  2. Analyze from URL")
    choice = input("\nSelect option (1 or 2): ").strip()

    if choice == "1":
        print("\nPaste your article text below. Press Enter twice when done:\n")
        lines = []
        while True:
            line = input()
            if line == "" and lines and lines[-1] == "":
                break
            lines.append(line)
        text = "\n".join(lines).strip()

    elif choice == "2":
        url = input("\nEnter article URL: ").strip()
        print("\nDownloading article...")
        try:
            article = newspaper.Article(url)
            article.download()
            article.parse()
            text = article.text
            if not text.strip():
                print("Error: Could not extract article content from URL.")
                return
            print(f"\nExtracted: {article.title}")
            print(f"Length: {len(text)} characters")
        except Exception as e:
            print(f"Error downloading article: {e}")
            return
    else:
        print("Invalid choice.")
        return

    if not text:
        print("No text to analyze.")
        return

    print("\nAnalyzing... (this may take 20-40 seconds on CPU)")
    result = analyzer.analyze(text)

    # ── BASIC INFO ──
    print_section("ARTICLE INFO", "📄")
    if result.get('title'):
        print_metric("Title:", f'"{result["title"]}"')
    print_metric("Word Count:", f"{result['word_count']:,}")
    print_metric("Sentence Count:", f"{result['sentence_count']:,}")
    print_metric("Paragraph Count:", f"{result['paragraph_count']:,}")

    # ── TOPIC CLASSIFICATION ──
    print_section("TOPIC CLASSIFICATION", "🎯")
    print_metric("Primary Topic:", result['topic'])
    print_metric("Confidence:", f"{result['topic_confidence']:.1%}")
    print("\n  Top 3 Topics:")
    for i, t in enumerate(result['top_3_topics'], 1):
        print(f"    {i}. {t['topic']:<25} {t['confidence']:.1%}")

    # ── SENTIMENT ──
    print_section("SENTIMENT ANALYSIS", "💭")
    sent = result['sentiment']
    icon = '😊' if sent == 'POSITIVE' else '😟' if sent == 'NEGATIVE' else '😐'
    print_metric("Sentiment:", f"{icon} {sent}")
    print_metric("Confidence:", f"{result['sentiment_confidence']:.1%}")
    if result.get('sentiment_scores'):
        print_metric("  Positive:", f"{result['sentiment_scores'].get('POSITIVE', 0):.1%}")
        print_metric("  Negative:", f"{result['sentiment_scores'].get('NEGATIVE', 0):.1%}")
    print("\n  Note: Sentiment reflects emotional tone, not article quality.")

    # ── READABILITY ──
    if result.get('readability'):
        rd = result['readability']
        print_section("READABILITY", "📖")
        print_metric("Flesch Reading Ease:", f"{rd['flesch_reading_ease']:.1f} ({rd['flesch_reading_ease_label']})")
        print_metric("Flesch-Kincaid Grade:", f"{rd['flesch_kincaid_grade']:.1f}")
        print_metric("Avg Sentence Length:", f"{rd['avg_sentence_length']:.1f} words")
        print_metric("Avg Word Length:", f"{rd['avg_word_length']:.1f} chars")
        print_metric("Avg Syllables/Word:", f"{rd['avg_syllables_per_word']:.2f}")

    # ── KEYWORDS ──
    if result.get('keywords'):
        print_section("KEY TERMS", "🔑")
        for kw in result['keywords'][:10]:
            print(f"  • {kw['keyword']:<20} (freq: {kw['frequency']}, relevance: {kw['relevance']:.0%})")

    # ── SUMMARY ──
    if result.get('summary'):
        s = result['summary']
        print_section("AI-GENERATED SUMMARY", "📝")
        print(f"  {s['text']}")
        print(f"\n  ({s['sentence_count']} sentences, {s['method']})")
        if s.get('note'):
            print(f"  Note: {s['note']}")

    # ── TOPIC CONSISTENCY ──
    if result.get('topic_consistency'):
        tc = result['topic_consistency']
        print_section("TOPIC CONSISTENCY", "🔗")
        print_metric("Score:", f"{tc['score']:.1%}")
        print_metric("Label:", tc['label'])
        print_metric("Details:", tc['details'])
        if tc.get('paragraph_topics'):
            print("\n  Paragraph-level topics:")
            for pt in tc['paragraph_topics'][:5]:
                print(f"    Para {pt['paragraph_index']+1}: {pt['top_topic']} ({pt['top_confidence']:.1%})")

    # ── QUALITY SCORE ──
    print_section("QUALITY ASSESSMENT", "📊")
    score = result['quality_score']
    print_metric("Overall Quality Score:", f"{score}/100")
    
    bd = result.get('quality_breakdown', {})
    if bd:
        print("\n  Breakdown:")
        for k, v in bd.items():
            label = k.replace('_', ' ').title()
            max_val = 20  # All dimensions are out of 20 now
            bar_len = int((v / max_val) * 20)
            bar = '█' * bar_len + '░' * (20 - bar_len)
            print(f"    {label:<25} {v:>5.1f}/20  [{bar}]")
    
    print(f"\n  {get_verdict(score)}")

    # ── EXPLANATION ──
    if result.get('quality_explanation'):
        print_section("DETAILED EXPLANATION", "💡")
        print(format_explanation(result['quality_explanation']))


def get_verdict(score):
    if score >= 85:
        return "🏆 Excellent — Well-written, focused, and clear article."
    elif score >= 70:
        return "✅ Good — Solid article with minor areas for improvement."
    elif score >= 55:
        return "📝 Average — Decent content but notable weaknesses in structure or clarity."
    elif score >= 40:
        return "⚠️ Below Average — Significant issues with focus, structure, or readability."
    else:
        return "❌ Poor — Major deficiencies across multiple quality dimensions."


if __name__ == "__main__":
    main()