"""
AI Article Analyzer - FastAPI Web Application

Provides REST API endpoints for article analysis with proper validation,
security measures, and error handling.
"""

import re
import logging
from typing import Optional
from urllib.parse import urlparse

import newspaper
from fastapi import FastAPI, Request, HTTPException, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, validator

from modules.analyzer import ArticleAnalyzer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Article Analyzer",
    description="AI-powered article analysis with topic classification, sentiment analysis, readability scoring, and quality assessment.",
    version="2.0.0",
)

templates = Jinja2Templates(directory="templates")

# Initialize analyzer on startup
logger.info("Initializing ArticleAnalyzer (loading models)...")
analyzer = ArticleAnalyzer()
logger.info("Models loaded. Server ready.")


# ─── Request Models ────────────────────────────────────────────────

class TextInput(BaseModel):
    """Request model for text analysis."""
    text: str = Field(..., min_length=10, max_length=50000, description="Article text to analyze")
    
    @validator("text")
    def text_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("Text cannot be empty")
        return v.strip()


class UrlInput(BaseModel):
    """Request model for URL analysis."""
    url: str = Field(..., min_length=10, max_length=2048, description="Article URL to analyze")
    
    @validator("url")
    def validate_url(cls, v):
        v = v.strip()
        # Basic URL format validation
        if not re.match(r'^https?://', v, re.IGNORECASE):
            raise ValueError("URL must start with http:// or https://")
        
        parsed = urlparse(v)
        if not parsed.netloc:
            raise ValueError("Invalid URL format")
        
        # Security: Block dangerous destinations
        hostname = parsed.hostname or ""
        if not cls._is_safe_hostname(hostname):
            raise ValueError("URL points to a restricted or unsafe destination")
        
        return v
    
    @staticmethod
    def _is_safe_hostname(hostname: str) -> bool:
        """Check if hostname is safe (not localhost, private IP, etc.)."""
        hostname_lower = hostname.lower()
        
        # Block localhost and loopback
        if hostname_lower in ("localhost", "localhost.localdomain", "127.0.0.1", "::1", "0.0.0.0"):
            return False
        
        # Block local/link-local hostnames
        if hostname_lower.endswith(".local") or hostname_lower.endswith(".internal"):
            return False
        
        # Block private IP ranges
        # 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16
        try:
            parts = hostname.split('.')
            if len(parts) == 4 and all(p.isdigit() for p in parts):
                octets = [int(p) for p in parts]
                # 10.x.x.x
                if octets[0] == 10:
                    return False
                # 172.16.x.x - 172.31.x.x
                if octets[0] == 172 and 16 <= octets[1] <= 31:
                    return False
                # 192.168.x.x
                if octets[0] == 192 and octets[1] == 168:
                    return False
                # 169.254.x.x (link-local)
                if octets[0] == 169 and octets[1] == 254:
                    return False
                # 127.x.x.x (loopback)
                if octets[0] == 127:
                    return False
                # 0.x.x.x
                if octets[0] == 0:
                    return False
        except (ValueError, IndexError):
            pass
        
        # Block metadata service IPs (cloud providers)
        if hostname in ("169.254.169.254", "metadata.google.internal", "metadata.azure.com"):
            return False
        
        return True


class AnalysisResponse(BaseModel):
    """Response model for analysis results."""
    success: bool = True
    data: Optional[dict] = None
    error: Optional[str] = None


# ─── Helper Functions ──────────────────────────────────────────────

# Configuration for URL extraction
URL_EXTRACTION_CONFIG = {
    "timeout": 15,  # seconds
    "max_size": 5 * 1024 * 1024,  # 5 MB
    "max_redirects": 5,
}

# User-Agent for requests
USER_AGENT = "Mozilla/5.0 (compatible; AIArticleAnalyzer/2.0; +https://github.com/ai-article-analyzer)"


def extract_article_from_url(url: str) -> tuple[str, str]:
    """
    Extract article text and title from URL with security measures.
    
    Returns:
        Tuple of (text, title)
        
    Raises:
        HTTPException: For various error conditions
    """
    try:
        # Configure newspaper with safety settings
        article = newspaper.Article(
            url,
            language="en",
            request_timeout=URL_EXTRACTION_CONFIG["timeout"],
            max_bytes=URL_EXTRACTION_CONFIG["max_size"],
        )
        
        # Set custom headers
        article.config.http_user_agent = USER_AGENT
        article.config.max_redirects = URL_EXTRACTION_CONFIG["max_redirects"]
        
        # Download and parse
        article.download()
        
        # Check if download was successful
        if article.download_state != 2:  # 2 = SUCCESS
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to download article. The URL may be inaccessible or blocked."
            )
        
        article.parse()
        
        text = article.text
        title = article.title
        
        if not text or not text.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not extract article content from the URL. The page may not contain an article or may use JavaScript rendering."
            )
        
        if len(text) < 100:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Extracted content is too short to analyze. Please provide a longer article."
            )
        
        logger.info(f"Successfully extracted article from {url}: {len(text)} chars, title: {title[:50]}")
        return text.strip(), title.strip() if title else "Untitled Article"
        
    except newspaper.ArticleException as e:
        logger.warning(f"Newspaper extraction failed for {url}: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to extract article. The URL may not contain a valid article or may be blocked."
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error extracting article from {url}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing the URL. Please try again later."
        )


# ─── API Endpoints ────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the main web interface."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "models_loaded": True}


@app.post("/analyze_text", response_model=AnalysisResponse)
async def analyze_text(data: TextInput):
    """
    Analyze article text directly.
    
    Returns comprehensive analysis including:
    - Topic classification
    - Sentiment analysis
    - Readability metrics
    - Keyword extraction
    - Article summary
    - Quality scoring
    """
    try:
        logger.info(f"Analyzing text input: {len(data.text)} characters")
        result = analyzer.analyze(data.text)
        return AnalysisResponse(data=result)
    except ValueError as e:
        logger.warning(f"Invalid text input: {e}")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Analysis failed. Please try again."
        )


@app.post("/analyze_url", response_model=AnalysisResponse)
async def analyze_url(data: UrlInput):
    """
    Analyze article from URL.
    
    Downloads and extracts article content, then performs full analysis.
    Includes SSRF protection and safe URL validation.
    """
    try:
        logger.info(f"Analyzing URL: {data.url}")
        text, title = extract_article_from_url(data.url)
        
        result = analyzer.analyze(text)
        result["title"] = title
        
        return AnalysisResponse(data=result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"URL analysis failed for {data.url}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to analyze article from URL. Please check the URL and try again."
        )


# ─── Error Handlers ────────────────────────────────────────────────

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions with consistent JSON response."""
    return JSONResponse(
        status_code=exc.status_code,
        content=AnalysisResponse(success=False, error=exc.detail).dict(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=AnalysisResponse(
            success=False, 
            error="An unexpected error occurred. Please try again later."
        ).dict(),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_app:app", host="0.0.0.0", port=8000, reload=True)