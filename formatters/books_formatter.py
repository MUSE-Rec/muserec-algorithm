"""Define the Amazon Books raw-data adapter.

Reuse shared positive-review processing and the Books file naming convention.
"""

from formatters.base_amazon_formatter import AmazonFormatter


class BooksFormatter(AmazonFormatter):
    def __init__(self, **kwargs):
        super().__init__(subset='Books', **kwargs)
