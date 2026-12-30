"""Define the Amazon CDs and Vinyl raw-data adapter.

Reuse shared positive-review processing and the CDs and Vinyl file naming convention.
"""

from formatters.base_amazon_formatter import AmazonFormatter


class CDsFormatter(AmazonFormatter):
    def __init__(self, **kwargs):
        super().__init__(subset='CDs_and_Vinyl', **kwargs)
