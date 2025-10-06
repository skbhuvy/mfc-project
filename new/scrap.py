# scraper.py
import requests
from bs4 import BeautifulSoup
import re

def scrape_wikipedia_article(url: str) -> str:
    """
    Scrapes the main text content (headings and paragraphs) from a Wikipedia URL.
    """
    try:
        response = requests.get(url, headers={'User-Agent': 'MyCoolScraper/1.0'})
        response.raise_for_status() # Raises an exception for bad status codes (4xx or 5xx)
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Could not fetch URL: {e}")
        return ""

    soup = BeautifulSoup(response.content, 'html.parser')
    
    # Find the main content area of the article
    content_div = soup.find(id='mw-content-text')
    if not content_div:
        return ""
        
    # Extract text from all headings (h2, h3) and paragraphs (p)
    content_elements = content_div.find_all(['h2', 'h3', 'p'])
    
    texts = []
    for element in content_elements:
        # Ignore certain sections like 'See also', 'References', etc.
        parent_span = element.find_parent('h2')
        if parent_span and parent_span.get_text(strip=True) in ["References", "See also", "External links", "Notes"]:
            continue
        texts.append(element.get_text(strip=True))

    full_text = "\n".join(texts)
    
    # Basic cleanup
    full_text = re.sub(r'\[\d+\]|\[edit\]', '', full_text) # Remove citations [1] and [edit]
    full_text = re.sub(r'\n{3,}', '\n\n', full_text)      # Normalize newlines
    
    print(f"[INFO] Scraped {len(full_text)} characters from {url}")
    return full_text

# Example usage:
# if __name__ == "__main__":
#     text = scrape_wikipedia_article("https://en.wikipedia.org/wiki/Binary_search_tree")
#     with open("data/raw/bst_wiki.txt", "w", encoding="utf-8") as f:
#         f.write(text)