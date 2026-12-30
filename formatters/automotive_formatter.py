"""Define the Amazon Automotive raw-data adapter.

Reuse the Amazon review and title normalization contract with Automotive filenames.
"""

from formatters.base_amazon_formatter import AmazonFormatter


class AutomotiveFormatter(AmazonFormatter):
    def __init__(self, **kwargs):
        super().__init__(subset='Automotive', **kwargs)
