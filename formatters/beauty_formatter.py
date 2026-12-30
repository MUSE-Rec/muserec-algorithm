"""Select the original All Beauty review and metadata files.

Preserve the legacy 2018 dataset preprocessing used by the beauty selector.
"""

from formatters.base_amazon_formatter import AmazonFormatter


class BeautyFormatter(AmazonFormatter):
    def __init__(self, **kwargs):
        super().__init__(subset='All_Beauty', **kwargs)
