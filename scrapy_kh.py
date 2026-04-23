"""
scrapy_kh.py — KidsHealth.org crawler for medical imaging articles.

Uses Scrapy's CrawlSpider with trafilatura for clean text extraction.
Filters pages by medical imaging keywords (CT, MRI, X-ray, ultrasound…)
and detects the primary modality from the article body.

Run standalone:
    scrapy runspider scrapy_kh.py

Or via collector.py:
    python collector.py --source scrapy
"""

import scrapy
from scrapy.spiders import CrawlSpider, Rule
from scrapy.linkextractors import LinkExtractor
import trafilatura
import pandas as pd

# ── Imaging keywords ─────────────────────────────────────────────────────
KEYWORDS = [
    # CT / computed tomography
    'computed tomography', 'ct scan', 'cat scan', 'ct scanner',
    # MRI / magnetic resonance
    'mri', 'magnetic resonance', 'mri scan',
    # X-ray / radiography
    'x-ray', 'x ray', 'radiograph', 'chest x-ray',
    # Ultrasound / sonography
    'ultrasound', 'sonogram', 'sonography', 'echocardiogram', 'echo',
    # Nuclear / PET / SPECT
    'nuclear medicine', 'pet scan', 'spect', 'scintigraphy',
    # General imaging / radiation
    'imaging', 'radiology', 'radiation', 'contrast dye', 'contrast agent',
    'fluoroscopy', 'mammography', 'absorptiometry',
]

# Modality keyword groups for auto-detection
MODALITY_KEYWORDS = {
    'ct':         ['computed tomography', 'ct scan', 'cat scan', 'ct scanner'],
    'mri':        ['mri', 'magnetic resonance', 'mri scan'],
    'xray':       ['x-ray', 'x ray', 'radiograph', 'mammography', 'fluoroscopy'],
    'ultrasound': ['ultrasound', 'sonogram', 'sonography', 'echocardiogram'],
    'nuclear':    ['nuclear medicine', 'pet scan', 'spect', 'scintigraphy'],
}

MAX_ARTICLES        = 200
DEPTH_LIMIT         = 3
CONCURRENT_REQUESTS = 8
OUTPUT_FILE         = 'kidshealth_articles.parquet'

collected_items: list[dict] = []


def detect_modality(text: str) -> str:
    """Return the imaging modality with the most keyword hits."""
    text_lower = text.lower()
    counts = {
        modality: sum(1 for kw in kws if kw in text_lower)
        for modality, kws in MODALITY_KEYWORDS.items()
    }
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else 'general'


class KidsHealthSpider(CrawlSpider):
    name = 'kidshealth'
    allowed_domains = ['kidshealth.org']
    start_urls = ['https://kidshealth.org/']

    rules = (
        Rule(
            LinkExtractor(
                allow_domains=['kidshealth.org'],
                allow=[r'/en/'],
                deny=[r'/es/', r'/search'],
            ),
            callback='parse_article',
            follow=True,
        ),
    )

    custom_settings = {
        'DEPTH_LIMIT':          DEPTH_LIMIT,
        'DEPTH_PRIORITY':       1,
        'CONCURRENT_REQUESTS':  CONCURRENT_REQUESTS,
        'CLOSESPIDER_ITEMCOUNT': MAX_ARTICLES,
        'ROBOTSTXT_OBEY':       False,
        'USER_AGENT': (
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
            'AppleWebKit/537.36 (KHTML, like Gecko) '
            'Chrome/120.0 Safari/537.36'
        ),
        'LOG_LEVEL': 'WARNING',
    }

    @classmethod
    def from_crawler(cls, crawler):
        spider = super().from_crawler(crawler)
        crawler.signals.connect(
            spider.spider_closed, signal=scrapy.signals.spider_closed
        )
        return spider

    def spider_closed(self, spider):
        df = pd.DataFrame(collected_items)
        if df.empty:
            print('\nNo articles collected.\n')
            return
        print(f'\nScraping finished! {len(df)} articles collected.\n')
        print(df[['title', 'url', 'modality', 'matched_keywords']].to_string())
        df.to_parquet(OUTPUT_FILE, index=False)
        print(f'Saved to {OUTPUT_FILE}')

    def parse_article(self, response):
        # Only process HTML article pages
        if not response.url.endswith('.html'):
            return

        text = trafilatura.extract(
            response.body,
            favor_precision=True,
            include_comments=False,
            include_tables=False,
            deduplicate=True,
        )
        if not text:
            return

        # Keep only pages that mention at least one imaging keyword
        text_lower = text.lower()
        matched = [kw for kw in KEYWORDS if kw in text_lower]
        if not matched:
            return

        item = {
            'url':              response.url,
            'title':            response.css('title::text').get('').strip(),
            'modality':         detect_modality(text),
            'matched_keywords': matched,
            'text':             text,
            'source':           'kidshealth',
        }
        collected_items.append(item)
        yield item
